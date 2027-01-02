"""serve/server.py - plan v0.3 P8: OpenAI and Anthropic endpoints over any engine that maps token ids to tokens.

    python -m serve.server --engine mock --port 8095            (a scripted engine, for clients and tests)
    python -m serve.server --engine mntq --config mntq.json --port 7711   (the real engine, resident)

Endpoints: POST /v1/chat/completions and /v1/responses (OpenAI, stream and non-stream), POST /v1/messages (Anthropic, stream and
non-stream), POST /tokenize and /detokenize, GET /v1/models, GET /models, GET /props, GET /slots, GET /health, GET /mcp. One sequence at a time behind a FIFO (plan: one resident sequence).
Tools from MCP servers (serve/mcp.py, `"mcp_servers"` in the config or --mcp-config) are offered only to requests that
ask for them with `"strata_mcp": true` - the web app does; other clients see exactly the API they always saw.
Images (optional, when the config has a "vision" entry): OpenAI image_url parts and Anthropic image blocks (base64
data, http(s) URLs or local file paths) go through `mntq-vision` (the model's mmproj file) and reach the engine as
embeddings (`GENI`).  JPEG/PNG/BMP/GIF go straight in; WebP, TIFF, AVIF, ... (agents like omp send WebP) are
converted to PNG first with Pillow.  DeepSeek-V4.1 (mntq-ds4, `INFO vision=ds4`) runs its vision tower in the engine:
the server only resizes the pictures (serve/ds4_vision.py) and sends their pixels with `GENI`; so does
MiniMax-M3.1-Flash (mntq-mm3 with --vision on, `INFO vision=mm3`, serve/mm3_vision.py).
Requests whose prompt plus max tokens exceed the engine's context are REJECTED with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `strata --serve` process resident (weights, expert arena and VRAM tier load once) and
talks to it over stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import base64
import gc
import hashlib
import hmac
import codecs
import itertools
import json
import math
import os
import queue
import socket
import shutil
import re
import subprocess
import struct
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, parse_qsl, urlencode, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve import ds4_vision, gpu_map, loop_guard, memory_tiers, mm3_vision, model_add, model_api, model_pull, models, savings, sessioncache, tier_alloc, web_search  # noqa: E402

ENGINE_VISION = (ds4_vision.Vision, mm3_vision.Vision)   # the engines that run their vision tower themselves
from serve.frontend import (CALL_END, CALL_START, MINIMAX_NS, ChatTemplate, Event, OutputParser,  # noqa: E402
                            EFFORT_WORDS, QWEN_EFFORT, anthropic_to_messages, config_budget, deepseek_effort_kwargs,
                            deepseek_images,
                            effort_kwargs,
                            effort_level, effort_name, literal_tags, mark_literals, media_of, openai_to_messages,
                            unmark_literals)
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve.responses import (ResponseStore, input_items, input_page, normalize_request,  # noqa: E402
                             new_response, response_collect, response_events)
from serve.response_config import ENV_KEYS as RESPONSE_ENV_KEYS, limits_from_env  # noqa: E402
from serve.response_jobs import BackgroundJobs, JobError  # noqa: E402
from serve.response_store import StoreBusy  # noqa: E402
from serve.update import RESTART_EXIT, Updater  # noqa: E402
from serve import stt as whisper_stt  # noqa: E402  (serve/stt.py: whisper.cpp CPU-only speech-to-text)
import mntq_names  # noqa: E402  (tools/) the settings' names users see (MNTQ_*) and the older ones the code reads
import mntq_quants  # noqa: E402  (tools/) the quants' names users see (the model first: "GLM-5.3 · Mantiq-S")
from mantiq_core.connect import (CheckResult, SUPPORTED_HARNESSES, audit_config, config_path_for,  # noqa: E402
                                 probe_server, probe_tool_call, provider_config, resolve_target,
                                 write_connect_config)
from mantiq_core.constants import VEXE  # noqa: E402  (the image encoder build-vision/bin/mntq-vision)
from mantiq_core.utils import gguf_has_mtp, gguf_metadata, validate_external_mtp, validate_vision_mmproj, validate_mmproj_compat, write_mtp_marker  # noqa: E402

try:                        # Mantiq's release (the dashboard's About; the engine's INFO carries none)
    MNTQ_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
except OSError:
    MNTQ_VERSION = None
SYSTEM_FINGERPRINT = "b" + (MNTQ_VERSION or "0")   # llama.cpp sends its build info; clients only read that it is set
MAC_FREE_SETTLE_BYTES = 1 << 30    # macOS: the old engine's memory is back once free memory rises by less than this ...
MAC_FREE_POLL_S = 0.5              # ... between two reads this far apart


def mac_free_bytes() -> int | None:
    """What macOS could give a process now (vm_stat: free, inactive, purgeable and speculative pages), as mntq-metal's
    free_memory() counts it; None when vm_stat can't say."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    counts = [re.search(rf"^Pages {k}:\s+(\d+)", out, re.M) for k in ("free", "inactive", "purgeable", "speculative")]
    if not size or not all(counts):
        return None
    return sum(int(c.group(1)) for c in counts) * int(size.group(1))


def wait_gpu_release(pid: int, timeout: float = 60.0):
    """An engine that has ended still holds its GPU memory for a few seconds - the driver frees tens of GB of VRAM and
    its pinned RAM tier after the process is gone - and an engine started at once finds the cards full (the split
    search measures them before anything loads: the context reload's new engine got 0.09 GB and failed).  Waits until
    no GPU lists the process any more (NVML), or a few seconds where NVML can't say (AMD).  On a Mac no GPU lists it,
    but its unified memory comes back over seconds too, and mntq-metal sizes its expert pool from what is free when it
    starts (a restart after a crash came back with a smaller pool, partly streaming from the SSD and MTP off): waits
    until free memory stops rising."""
    if sys.platform == "darwin":
        t0, prev = time.time(), mac_free_bytes()
        while prev is not None and time.time() - t0 < timeout:
            time.sleep(MAC_FREE_POLL_S)
            cur = mac_free_bytes()
            if cur is None or cur - prev < MAC_FREE_SETTLE_BYTES:
                break
            prev = cur
        return
    try:
        from serve.telemetry import gpu_pids
    except ImportError:
        gpu_pids = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        pids = gpu_pids() if gpu_pids else None
        if pids is None:
            time.sleep(max(0.0, 5.0 - (time.time() - t0)))
            return
        if pid not in pids:
            if time.time() - t0 > 1:
                print(f"[mntq] the GPUs freed the engine's memory in {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(0.5)
    print(f"[mntq] the GPUs still list the old engine after {timeout:.0f} s; starting anyway", flush=True)


def nvml_pids(pid: int | None, listed: set) -> set:
    """The pids NVML may list a process the server started under (the GPU map): its own - or, when NVML lists
    processes but not that one, also those of every process it started in turn: an engine run through a launcher (a
    script that does not exec it, `nsys launch`, a debugger) holds its GPU memory in a child of the process the server
    started.  psutil finds them (setup installs it); without it, the pid alone."""
    if pid is None:
        return set()
    if pid in listed or not listed:
        return {pid}
    try:
        import psutil
        return {pid} | {c.pid for c in psutil.Process(pid).children(recursive=True)}
    except Exception:  # noqa: BLE001 - no psutil, or the process has just ended: the pid alone
        return {pid}


# the dashboard's Context size range (serve/models.py: the Models page's Engine settings offer the same one)
CONTEXT_MIN, CONTEXT_FALLBACK_MAX = models.CONTEXT_MIN, models.CONTEXT_FALLBACK_MAX
CONTEXT_TESTED, CONTEXT_TESTED_DEFAULT = models.CONTEXT_TESTED, models.CONTEXT_TESTED_DEFAULT
# the engine log's lines a report carries (mntq.py's --report reads the same ones)
REPORT_LINES = re.compile(r"glm fast:|glm prefill: (?:CUDA|HIP)|glm split|glm stat|glm slots|glm vram|ds4 serve: prompt read|glm prefill: \d|ERR|error|"
                          r"failed|out of memory|WARNING", re.I)
IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8               # `strata --serve` rejects prompt + max_new + 8 > context: keep the same margin here
TEXT_FILE_MIN, TEXT_FILE_MAX = 512 * 1024, 16 * 1024 * 1024


def text_file_limit(context: int) -> int:
    """The largest text file the chat page attaches (#635): the context holds at most this many bytes of text (about 4
    bytes a token), at least the 512 KB the page always took and at most 16 MB.  The page sends the file as text, so
    the real limit is the model's context; the page says so when a file is over it."""
    return max(TEXT_FILE_MIN, min(TEXT_FILE_MAX, int(context or 0) * 4))
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.  5 s: drafted
# tokens come in bursts of 1-4 a step, and over 2 s the rate swung +-25% around the engine's steady one
RATE_WINDOW_S = 5.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# A request that waited this long in the FIFO gets a line in the server window when its turn comes: with nothing else
# logged, a queue that had stopped moving (and requests piling up behind it) was indistinguishable from a busy server.
QUEUE_LOG_S = 5.0
# A queued request's keep-alive while it waits for its first turn (#483): often enough for any stream-idle timeout,
# seldom enough to cost nothing (queue_ping_seconds: MNTQ_QUEUE_PING_S sets another).
QUEUE_PING_S = 2.0
# The queue watchdog (Service.start_queue_watch): how often it looks, the age at which the first waiter means the
# queue has stopped moving, and how often it says so again while it stays that way.
QUEUE_TICK_S = 15.0
QUEUE_WEDGED_S = 120.0
QUEUE_WARN_S = 60.0
# TTFT histogram buckets (seconds) for /metrics/prometheus, mntq:ttft_seconds: fine at the low end,
# where a mounted checkpoint answers in well under a second, coarse above it.
TTFT_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


PEAK_MIN_TOKENS = 32   # the Monitor's peak decode speed: answers this long or longer (a few tokens' speed says little)


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 tok_s: float | None = None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # tok_s: it writes at about that speed and reports its clock as the engine's DONE does (the Monitor's speeds;
        # `--engine mock` takes MNTQ_MOCK_TOK_S)
        self.tok_s = tok_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns, self._runs = self.scripts[0], 0, 0
        self.last_prompt: list[int] = []
        # it samples nothing, so every request's bias is as good as applied; and a scripted token is certain: logprob 0,
        # the only token its row has (logprobs)
        self.info = {"logit_bias": 1, "logprobs": TOP_LOGPROBS_MAX}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        n_top = logprobs_asked(sampling)
        t0, steps = time.time(), self.script[:max_new]
        self._runs += 1
        for i, t in enumerate(steps):
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if self.tok_s:
                time.sleep((0.8 + 0.4 * ((t * 7919 + self._runs * 104729) % 101) / 100) / self.tok_s)   # (uneven)
                if i == len(steps) - 1:                 # (its DONE, before the last token: the server stops there)
                    self.last = {"generated": i + 1, "decode_ms": (time.time() - t0) * 1000,
                                 "prompt_ms": len(ids) * 0.5, "reused": 0}
            if n_top is not None:
                t = LpToken(t)
                t.lp = (0.0, [(int(t), 0.0)] if n_top > 0 else [])
            yield t


class FairLock:
    """The service's FIFO: waiters get the engine in the order they asked (threading.Lock promises no order), and the
    holder can see that someone is waiting (`waiting()`, the fair slices).  acquire/release/with as threading.Lock.

    With an engine that runs several conversations at once (READY ... multi=<n>) it has n places: a request takes
    one (`units=1`), and what needs the engine to itself - an image encode, a context reload, an update - takes them
    all (the default, and `with`).  Places go in arrival order: a waiter for all of them holds back the ones behind
    it, so it is not starved.

    Priority (llm-d's priority bands, one-machine sized): a waiter may carry a priority (a Responses
    service_tier, stamped server-side as sessioncache.tier_priority - priority work above neutral above
    flex). With ONE place, the highest effective priority goes next, earliest asked first on a tie, and
    waiting ages a waiter up one tier per aging_s seconds (MNTQ_PRIORITY_AGING_S, default 60; 0 = strict)
    so flex work cannot starve behind a stream of priority work. With several places the FIFO above is
    unchanged: places are usually free, and an all-places waiter must not be leapfrogged by fitting
    waiters indefinitely (its aging would only help once it fits). Same-priority waiters are always FIFO."""

    def __init__(self, capacity: int = 1, aging_s: float | None = None):
        self._cv = threading.Condition(threading.Lock())
        self._queue: collections.deque = collections.deque()   # [token, units, asked at, priority]
        self.capacity = max(1, int(capacity))
        self._used = 0
        self.aging_s = priority_aging_seconds() if aging_s is None else max(0.0, float(aging_s))

    def _effective(self, me, now: float) -> float:
        base = float(me[3]) if len(me) > 3 and isinstance(me[3], (int, float)) else 0.0
        if self.aging_s > 0 and len(me) > 2 and isinstance(me[2], float):
            base += (now - me[2]) / self.aging_s * 10.0   # one tier (10 points) per aging interval
        return base

    def _pick(self):
        """The waiter that may take a place now (the lock held): the priority pick with one place, else
        the FIFO head if it fits; None when nothing fits."""
        if not self._queue:
            return None
        if self.capacity > 1:
            head = self._queue[0]
            return head if self._used + min(head[1], self.capacity) <= self.capacity else None
        now = time.monotonic()
        best = None
        for w in self._queue:
            if self._used + min(w[1], self.capacity) > self.capacity:
                continue
            if best is None or (-self._effective(w, now), w[2]) < (-self._effective(best, now), best[2]):
                best = w
        return best

    def set_capacity(self, n: int):
        with self._cv:
            n = max(1, int(n))
            if n != self.capacity:
                print(f"[mntq] the engine's places: {self.capacity} -> {n} ({self._used} in use)", flush=True)
            self.capacity = n
            # A place held for "all of them" was sized by the old capacity: a smaller engine cannot hold more than it
            # has, or the FIFO would stay jammed (waiting for a place that is never free) - the releases that follow
            # give their places back and are clamped in release().
            self._used = min(self._used, self.capacity)
            self._cv.notify_all()

    def _units(self, units):
        return self.capacity if units is None else max(1, min(int(units), self.capacity))

    def acquire(self, blocking: bool = True, timeout: float = -1, units: int | None = None, priority: int = 0) -> bool:
        k = self._units(units)
        with self._cv:
            if not self._queue and self._used + k <= self.capacity:
                self._used += k
                return True
            if not blocking:
                return False
        me = self.enqueue(units, priority=priority)
        if self.wait_turn(me, timeout):
            return True
        self.leave(me)
        return False

    def enqueue(self, units: int | None = None, priority: int = 0) -> object:
        """A place in line (wait_turn waits for it, leave gives it up): a waiter that wakes up now and then (to send
        a heartbeat) keeps its place."""
        prio = int(priority) if isinstance(priority, int) and not isinstance(priority, bool) else 0
        me = [object(), self._units(units), time.monotonic(), prio]   # (token, units, asked at, priority)
        with self._cv:
            self._queue.append(me)
        return me

    def wait_turn(self, me, timeout: float = -1) -> bool:
        """Wait until `me` is the pick (_pick: first in line, or the priority pick with one place) and its
        places are free, then hold them (True); False after `timeout`, still in line - and False at once
        when `me` was given up (leave) or is no longer in the line: a wedged FIFO (waiting for a place that
        never comes free) is what a queue that stops moving was."""
        with self._cv:
            end = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while True:
                if me not in self._queue:
                    return False
                if self._pick() is me:
                    self._queue.remove(me)
                    me[1] = min(me[1], self.capacity)
                    self._used += me[1]
                    self._cv.notify_all()                   # the next in line may fit in what is left
                    return True
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left)

    def leave(self, me):
        with self._cv:
            if me in self._queue:
                self._queue.remove(me)
                self._cv.notify_all()                   # the next one may now be first in line

    def release(self, units: int | None = None):
        k = self._units(units)
        with self._cv:
            if self._used < k:
                # A capacity that shrank under a "all places" holder (the engine restarted with fewer conversations)
                # gives back what it has: raising here would leave the place held for ever - and the next release
                # would too, with every request behind it waiting for a place that never comes.
                print(f"[mntq] a place was given back that is not held ({k} of {self._used} in use, capacity "
                      f"{self.capacity}): the engine's conversations changed while it ran", flush=True)
                k = self._used
            self._used -= k
            self._cv.notify_all()

    def locked(self) -> bool:
        return self._used > 0

    def waiting(self) -> int:
        return len(self._queue)

    def oldest_wait(self) -> float:
        """Seconds the request first in line has been waiting (0 when nobody waits): 0 while it is being served."""
        with self._cv:
            if not self._queue:
                return 0.0
            asked = self._queue[0][2] if len(self._queue[0]) > 2 else None
            return time.monotonic() - asked if isinstance(asked, float) else 0.0

    def held_by(self) -> str:
        """What has the engine (for a line when the queue stops moving): the places in use of its capacity."""
        with self._cv:
            return f"{self._used} of {self.capacity} place(s) in use"

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def priority_aging_seconds() -> float:
    """MNTQ_PRIORITY_AGING_S: seconds of waiting per +10 priority points in the one-place pick (one
    service_tier step, see FairLock._effective); 0 = strict priority, no aging. Default 60."""
    try:
        return max(0.0, float(os.environ.get("MNTQ_PRIORITY_AGING_S", "") or 60))
    except ValueError:
        return 60.0


def queue_ping_seconds() -> float:
    """MNTQ_QUEUE_PING_S: how often a request waiting for its first turn sends a keep-alive (QUEUE_PING_S)."""
    try:
        return max(0.01, float(os.environ.get("MNTQ_QUEUE_PING_S", "") or QUEUE_PING_S))
    except ValueError:
        return QUEUE_PING_S


def fair_slice_seconds() -> float:
    """STRATA_FAIR_SLICE_S: a request that has been answering this long while others wait gives the engine to the next
    one and queues again behind them (0, the default: it keeps the engine to the end, as before)."""
    try:
        return max(0.0, float(os.environ.get("STRATA_FAIR_SLICE_S", "0") or 0))
    except ValueError:
        return 0.0


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class ContextOverflow(ValueError):
    """A request too long for the context (rejected, never truncated): a 400 with OpenAI's error code and wording -
    "maximum context length is N tokens" - which OpenAI-compatible clients (opencode, pi-ai, OpenClaw) recognise as a
    context overflow and answer by compacting the conversation (#432)."""
    code = "context_length_exceeded"


def error_body(e: Exception, kind: str = "invalid_request_error") -> dict:
    """An error response's body: OpenAI's shape, with the exception's `code` when it has one (ContextOverflow)."""
    err = {"type": kind, "message": str(e)}
    if getattr(e, "code", None):
        err["code"] = e.code
    return {"error": err}


# the engine's ERR when a route met a NaN or an infinity (Glm5Model::route_ok): it has dropped that conversation's state
NONFINITE = "non-finite"

# what Service._sliced yields when the loop guard ends an answer (a loop that came back): run() ends it, "stop"
LOOP_STOP = object()
# ... and the answer it gets when that happens before any answer text (never a silent end after the thinking)
LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"
# a request's max_tokens lowers the thinking budget only at or below this (Service.run)
THINK_TINY_LIMIT = 1024
# A reasoning block that reaches the thinking budget is closed at the end of its sentence or line, not mid-sentence
# (#613: an agent's turn closed in the middle of a formula, and the answer after it was garbled): Service._sliced
# closes it at the first boundary past the budget, and the engine's own close (its think_budget) only comes this many
# tokens later, for reasoning with no boundary at all - at most half the room the request's max_tokens leaves after
# the budget, so the answer keeps the rest.
THINK_GRACE = 512
# The dashboard's "Skip thinking" button (POST /v1/strata/escape-thinking): the thinking is closed at its next
# sentence or line end, like the budget's soft close - but no longer than this many tokens past the click, so a
# boundary-free run (a long formula, a URL) cannot keep the user waiting: then it closes mid-sentence, a token
# boundary all the same (Service._sliced).
ESCAPE_THINK_GRACE = 64
# A model that writes the server's own markers inside its thinking (it quotes them while it works on them) ends the
# engine there: the engine stops at its end-of-sequence token, the server at its stop markers - and the agent dies
# mid-thinking.  Inside the thinking such a marker is the model's text, not the turn's end: the server skips it, and
# at the engine's own EOS token it goes on from the quote with this note as the server's (Service.run), at most
# THINK_RESTARTS times.  The answer's own markers still end the turn, in the answer.
THINK_RESTARTS = 2
THINK_NOTE = ("[The server's note, not the user: your thinking was cut off there - an end-of-turn marker written "
              "inside the thinking is a quote, not the turn's end. Do not stop: go on with the thinking, right where "
              "it stopped.]")
_THINK_BOUNDARY = re.compile(r"(?:\n|(?<![\d.])[.!?][\"')\]]*|[。！？])[ \t]*$")


_WEAK_BOUNDARY = re.compile(r"[.!?][\"')\]]*[ \t]*")

# A harness request - a code agent (Pi, OpenCode, Claude Code, ...) rather than a chat client - may not think for six
# thousand tokens: past that its turn must be the answer (a file written or edited, a tool call, the final words), not
# more reasoning.  The cap overrides both the run config's thinking_budget and a client's own thinking.budget_tokens;
# MNTQ_HARNESS_THINK_CAP (STRATA_ likewise) lowers it, 0 turns it off.  Service.run applies it, via
# think_budget_plan, only to tool-bearing API requests that are not the web chat.
HARNESS_THINK_MAX = 6000
HARNESS_ACT_NOTE = ("[The server's note, not the user: your thinking budget is spent and you stopped without an answer. "
                    "Do not reason further - act now: call the tool you need (write, edit, run) or write the final "
                    "answer.]")


def harness_think_cap(env=None) -> int | None:
    """The thinking budget ceiling for a harness request: strictly under HARNESS_THINK_MAX tokens, or None when
    MNTQ_HARNESS_THINK_CAP=0 says no cap.  The environment may lower the ceiling, never raise it."""
    env = os.environ if env is None else env
    v = env.get("STRATA_HARNESS_THINK_CAP", env.get("MNTQ_HARNESS_THINK_CAP"))
    ceiling = HARNESS_THINK_MAX - 1
    if v is None or not str(v).strip():
        return ceiling
    try:
        n = int(str(v).strip())
    except ValueError:
        return ceiling
    return None if n <= 0 else max(1, min(n, ceiling))


def harness_request(tools, sampling) -> bool:
    """Whether this request is a code agent / harness (Pi, OpenCode, Claude Code, ...): it carries tools and is not
    Mantiq's own web chat (`_api` "web"; its MCP round carries tools too)."""
    return bool(tools) and (sampling or {}).get("_api") != "web"


def tool_continuation(messages) -> bool:
    """Whether a request's last turn is a tool result: the harness is mid-task, asking the model what to do after a
    tool ran.  The normalised forms are role "tool" (OpenAI, Responses; Anthropic's tool_result blocks become one),
    or a user message right after tool results (Anthropic's tool_result + text in the same user turn) or right after
    an assistant call (a harness that reports a failed call as a user message)."""
    messages = [m for m in messages or [] if isinstance(m, dict)]
    if not messages:
        return False
    last = messages[-1]
    role = last.get("role")
    if role == "tool":
        return True
    if role != "user":
        return False
    prev = next((m for m in reversed(messages[:-1]) if m.get("role") != "system"), None)
    return bool(prev) and (prev.get("role") == "tool" or
                           (prev.get("role") == "assistant" and prev.get("tool_calls")))


HARNESS_STEP_DEFAULT = 1024          # a tool-step follow-up's thinking budget when MNTQ_HARNESS_STEP_THINK is unset


def harness_step_think(env=None) -> int | None:
    """Thinking budget for a harness request that continues after a tool result, in tokens.  None: no step policy (the
    harness cap is switched off and MNTQ_HARNESS_STEP_THINK / STRATA_ did not ask for one).  Unset (with the cap on):
    HARNESS_STEP_DEFAULT.  The follow-ups still think, briefly and in the thinking channel: with thinking switched
    off outright the model reasons in its answer text instead, unbounded, and never calls the tool (seen live on
    qwen35moe: 10K+ tokens of "answering" monologue cut at length, retried by the harness).  0: no thinking on
    follow-ups (the old behaviour).  N > 0: at most N tokens, never more than the harness cap."""
    env = os.environ if env is None else env
    v = env.get("STRATA_HARNESS_STEP_THINK", env.get("MNTQ_HARNESS_STEP_THINK"))
    cap = harness_think_cap(env)
    if v is None or not str(v).strip():
        return None if cap is None else HARNESS_STEP_DEFAULT
    try:
        n = int(str(v).strip())
    except ValueError:
        n = 0
    if n <= 0:
        return 0
    return min(n, cap) if cap is not None else n


# The head-stabiliser (Service.prepare).  A harness turns thinking off on some of its requests (a title, a
# quick question, an auxiliary call) and the template writes that flag's word into the FIRST line of the system
# prompt - "Reasoning effort is set to <effort>." - so one flip rewrote the cacheable prefix.  The engine's
# checkpoint restore then stayed pinned at the system prompt (the root checkpoint) and the whole growing
# conversation was read again, every turn.  On a harness request the "no thinking" is carried by the engine's
# decode-time thinking budget instead (this many tokens, then the reasoning closes), which is not part of the
# prompt: the head never changes and the running prefix stays reusable.  Small on purpose - the point is only
# to close the reasoning promptly, not to reason.
HARNESS_OFF_THINK = 256

# The effort LEVEL normalized out of the head (below) still has to mean something: it is carried strictly
# through the decode-time budget instead of the prompt text - low thinks briefly, max thinks to the
# configured/harness caps.  Canonical levels are serve/frontend.py's EFFORT values (low / high / max);
# the client's own word (effort_name) is accepted too.  An explicit numeric client budget
# (budget_tokens -> _think_req) is more specific and is never overridden by this mapping.
EFFORT_BUDGET_TOKENS = {"low": 1024, "medium": 2048, "high": 4096, "xhigh": 8192, "max": 8192}


class _RepeatGuard:
    """Suppress a first content block that verbatim repeats the reasoning just sent.  After a budget
    close (soft or hard) the resumed model not infrequently restates its just-sent thinking as the
    answer's opening (seen live 2026-12-22 on IQ2_S: the whole plan repeated as content, then the tool
    call).  feed() holds the first content while it is still a prefix of the reasoning text; on a full
    match it drops it (keeping any excess past the match), on divergence it flushes it unchanged, and a
    tool call after a held prefix drops the prefix.  Disarmed by the first real content."""

    def __init__(self):
        self.parts = []          # reasoning fragments (joined once, on first content: linear overall)
        self.reason = None
        self.hold = []
        self.text = ""
        self.armed = True

    def _reason(self) -> str:
        if self.reason is None:
            self.reason = "".join(self.parts)
        return self.reason

    def feed(self, evs):
        if not self.armed:
            return evs
        out = []
        for ev in evs:
            if ev.kind == "reasoning":
                if ev.text:
                    self.parts.append(ev.text)
                out.append(ev)
            elif ev.kind == "content":
                self.hold.append(ev)
                self.text += ev.text or ""
                reason = self._reason()
                if len(self.text) < len(reason) and reason.startswith(self.text):
                    continue                    # still possibly a verbatim repeat: hold
                self.armed = False
                if reason and self.text.startswith(reason):
                    excess = self.text[len(reason):]
                    self.hold, self.text = [], ""
                    if excess:
                        out.append(Event("content", excess))
                else:
                    out.extend(self.hold)
                    self.hold, self.text = [], ""
            elif ev.kind.startswith("tool"):
                self.armed = False
                reason = self._reason()
                if self.hold and not (reason and reason.startswith(self.text)):
                    out.extend(self.hold)
                self.hold, self.text = [], ""
                out.append(ev)
            else:
                out.append(ev)
        return out

    def flush(self):
        held, self.hold = self.hold, []
        text, self.text = self.text, ""
        reason = self._reason()
        if held and not (reason and reason.startswith(text)):
            return held
        return []


def effort_budget(value) -> int | None:
    """A client reasoning-effort level -> its decode-time thinking budget in tokens (None: no mapping -
    auto/none/off/odd spellings keep the configured budget and caps as before)."""
    if value is None or isinstance(value, bool):
        return None
    return EFFORT_BUDGET_TOKENS.get(str(value).strip().lower())


def harness_stable_head(env=None) -> bool:
    """Whether a request's thinking settings are expressed through the engine's decode-time budget rather
    than the template, keeping the prompt's first line (the effort directive) the same every turn: no
    thinking at all, and likewise the effort LEVEL (low vs high flipped the head at token ~9 and pinned the
    restore at the root checkpoint).  Applies to harness and web requests alike - interleaving the two
    sessions flipped the head between their levels.  On by default; MNTQ_HARNESS_STABLE_HEAD=0 (STRATA_
    likewise) restores the plain behaviour (the client's settings reach the template)."""
    env = os.environ if env is None else env
    return str(env.get("STRATA_HARNESS_STABLE_HEAD", env.get("MNTQ_HARNESS_STABLE_HEAD", "1"))).strip() not in ("", "0")


# The harness anti-loop guard: a weak quant in a coding harness often spends turn after turn on read/execute
# probes (re-deriving a rotation table, re-running near-identical scripts) and never touches edit/write - seen
# live for hours on qwen35moe/IQ1_S, across both Pi and OpenCode, surviving compactions.  Service.prepare counts
# consecutive probe-only assistant turns in the incoming history (anti_loop_plan) and, past the threshold,
# either appends a steering user note at the tail (the cached prefix is untouched: only the tail grows) or -
# one probe later - opens the turn with a declared edit/write call through the existing forced-prefill path.
# Prefill rather than filtering probe tools out of the schema: filtering rewrites the tools block at the head
# of the prompt and forfeits the whole prefix cache for that turn.
PROBE_TOOLS = {"bash", "execute", "exec", "shell", "run", "read", "grep", "glob", "find", "ls", "list",
               "search", "cat", "view", "websearch", "webfetch"}
MUTATION_TOOLS = {"edit", "write", "patch", "apply_diff", "apply_patch", "multi_edit", "multiedit",
                  "create", "insert", "replace", "notebook_edit", "notebookedit"}
STEER_NOTE = ("[Mantiq Harness Guard]: You have run multiple consecutive read/execute probes without modifying "
              "any files. Stop running execute/bash probes immediately. Apply your solution now using the 'edit' "
              "or 'write' tool, or provide your final answer.")
COMPACT_ANCHOR_NOTE = ("[Mantiq Harness Guard]: The context above is a compacted summary of earlier work - trust "
                       "it instead of re-deriving or re-verifying it with probes. Proceed directly to "
                       "implementation: use 'edit'/'write' to apply the fix, or give your final answer.")
_COMPACT_MARKERS = ("## work state", "## next steps", "consolidated summary", "summary of the conversation",
                    "context checkpoint", "## completed")


def _call_name(call) -> str:
    """A tool call's bare tool name, lowercased and un-namespaced (bash, edit, mcp__x__bash -> bash)."""
    if not isinstance(call, dict):
        return ""
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    return str(fn.get("name") or "").strip().lower().split("::")[-1].split(".")[-1]


def _probe_streak(messages):
    """-> (streak, repeated): consecutive assistant turns from the tail that called only probe tools (tool
    results and user/system turns between them do not break the streak; a mutation call, a told final answer
    or an unknown tool does).  `repeated`: the same probe (name + arguments) ran twice within the streak."""
    streak, seen, repeated = 0, set(), False
    for m in reversed([m for m in messages or [] if isinstance(m, dict)]):
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        if not calls:
            break
        names = [_call_name(c) for c in calls]
        if any(n in MUTATION_TOOLS for n in names) or not all(n in PROBE_TOOLS for n in names):
            break
        streak += 1
        for c, n in zip(calls, names):
            fn = c.get("function") if isinstance(c.get("function"), dict) else c
            try:
                key = (n, loop_guard.args_key(fn.get("arguments")))
            except Exception:
                key = (n, str(fn.get("arguments")))
            if key in seen:
                repeated = True
            seen.add(key)
    return streak, repeated


def _compaction_anchor_pending(messages) -> bool:
    """Whether the history carries a compaction summary with no file mutation after it: the model is working
    from a summarized history and has not yet applied anything from it."""
    msgs = [m for m in messages or [] if isinstance(m, dict)]
    anchor = None
    for i, m in enumerate(msgs):
        if m.get("role") == "assistant":
            continue
        c = m.get("content")
        text = c if isinstance(c, str) else \
            " ".join(p.get("text", "") if isinstance(p, dict) else "" for p in c) if isinstance(c, list) else ""
        if any(mark in text.lower() for mark in _COMPACT_MARKERS):
            anchor = i
    if anchor is None:
        return False
    return not any(m.get("role") == "assistant" and
                   any(_call_name(c) in MUTATION_TOOLS for c in m.get("tool_calls") or [])
                   for m in msgs[anchor + 1:])


def anti_loop_plan(messages, tools, max_probes=3):
    """-> ("force", tool_name, streak) | ("nudge", note, streak) | None: what prepare() should steer with.
    Force (open the turn with a declared mutation tool) past max_probes + 1 consecutive probes when the
    request declares one; nudge at max_probes (or one earlier when the same probe repeated verbatim);
    the compaction-anchor note when a summarized history is being re-probed instead of trusted."""
    if not tools:
        return None
    try:
        max_probes = max(1, int(max_probes))
    except (TypeError, ValueError):
        max_probes = 3
    streak, repeated = _probe_streak(messages)
    if streak == 0:
        return None
    declared = [_call_name(t) for t in tools if isinstance(t, dict)]
    mutation = next((n for n in ("edit", "write") if n in declared), None) or \
        next((n for n in declared if n in MUTATION_TOOLS), None)
    mutation_name = None
    if mutation:
        for t in tools:                     # the declared spelling, for the prefill
            if isinstance(t, dict) and _call_name(t) == mutation:
                fn = t.get("function") if isinstance(t.get("function"), dict) else t
                mutation_name = fn.get("name")
                break
    if mutation_name and streak >= max_probes + 1:
        return ("force", mutation_name, streak)
    if streak >= max_probes or (repeated and streak >= max(1, max_probes - 1)):
        return ("nudge", STEER_NOTE, streak)
    if _compaction_anchor_pending(messages):
        return ("nudge", COMPACT_ANCHOR_NOTE, streak)
    return None


def harness_anti_loop_setting(cfg=None, env=None) -> bool:
    """Whether the harness anti-loop guard steers probe loops: env MNTQ_HARNESS_ANTI_LOOP (STRATA_ likewise)
    wins, then the config's "harness_anti_loop"; default on (prepare applies it only when the request declares
    a mutation tool, so plain probe-only workflows are untouched)."""
    env = os.environ if env is None else env
    v = env.get("STRATA_HARNESS_ANTI_LOOP", env.get("MNTQ_HARNESS_ANTI_LOOP"))
    if v is not None and str(v).strip():
        return str(v).strip().lower() in ("1", "true", "yes", "on")
    v = (cfg or {}).get("harness_anti_loop")
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return v is not False


def max_probe_loops_setting(cfg=None, env=None) -> int:
    """Consecutive probe calls before the anti-loop guard steers: env MNTQ_MAX_PROBE_LOOPS (STRATA_ likewise),
    then the config's "max_probe_loops"; default 3, clamped to 1..20."""
    env = os.environ if env is None else env
    v = env.get("STRATA_MAX_PROBE_LOOPS", env.get("MNTQ_MAX_PROBE_LOOPS"))
    if v is None or not str(v).strip():
        v = (cfg or {}).get("max_probe_loops")
    try:
        return max(1, min(20, int(str(v).strip())))
    except (TypeError, ValueError):
        return 3


def ram_reserve_mb_setting(cfg=None, env=None) -> int:
    """Free physical RAM (MB) the Windows memory guard keeps in reserve: env MNTQ_RAM_RESERVE_MB (STRATA_
    likewise), then the config's "ram_reserve_mb"; default 4096 on Windows, 0 (off) elsewhere."""
    env = os.environ if env is None else env
    v = env.get("STRATA_RAM_RESERVE_MB", env.get("MNTQ_RAM_RESERVE_MB"))
    if v is None or not str(v).strip():
        v = (cfg or {}).get("ram_reserve_mb")
    if v is None or (isinstance(v, str) and not v.strip()):
        return 4096 if os.name == "nt" else 0
    try:
        return max(0, int(str(v).strip()))
    except (TypeError, ValueError):
        return 4096 if os.name == "nt" else 0


def max_cache_ram_mb_setting(cfg=None, env=None) -> int | None:
    """Cap (MB) on the session ledger's checkpoint-metadata footprint: env MNTQ_MAX_CACHE_RAM_MB, then the
    config's "max_cache_ram_mb"; None when unset (main resolves the auto value, 25% of free RAM).  0 = no cap."""
    env = os.environ if env is None else env
    v = env.get("STRATA_MAX_CACHE_RAM_MB", env.get("MNTQ_MAX_CACHE_RAM_MB"))
    if v is None or not str(v).strip():
        v = (cfg or {}).get("max_cache_ram_mb")
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    try:
        return max(0, int(str(v).strip()))
    except (TypeError, ValueError):
        return None


def think_budget_plan(configured, max_new, tools, sampling, in_think):
    """-> (budget, soft, harness): the thinking budget this engine call gets (0 = none), the token count at which the
    reasoning is closed at its next sentence or line end (None: the engine's own close alone), and whether this is a
    harness request.  The smallest of the run config's `configured`, a client's numeric thinking budget
    (`_think_req`: Anthropic's thinking.budget_tokens) and, for a harness, the cap applies; max_new then lowers it
    when that output limit is tiny, and always leaves room for the answer or tool call after the close."""
    harness = harness_request(tools, sampling)
    if not in_think:
        return 0, None, harness
    cap = harness_think_cap() if harness else None
    budget = int(configured or 0)
    req = (sampling or {}).get("_think_req")
    if isinstance(req, int) and not isinstance(req, bool) and req > 0:
        budget = min(budget, req) if budget > 0 else req
    if cap is not None and (budget <= 0 or budget > cap):
        budget = cap
    if budget <= 0:
        return 0, None, harness
    soft = None
    if max_new and (int(max_new) <= THINK_TINY_LIMIT or budget >= int(max_new)):
        # a side request such as a title, which must still get an answer: a reserve is kept for it (a quarter, with a
        # preferred floor of MNTQ_GLM_THINK_RESERVE, 1024, capped at half the limit); the forced </think> also consumes
        # one token of max_new, so account for it
        reserve_floor = max(0, int(os.environ.get("STRATA_GLM_THINK_RESERVE", "1024") or 1024))
        reserve = max(int(max_new) // 4, min(reserve_floor, max(1, int(max_new) // 2)))
        budget = max(1, min(budget, int(max_new) - reserve - 1))
    else:
        # the engine's own close THINK_GRACE tokens later (at most half the room max_tokens leaves after the budget);
        # the reasoning ends at its first sentence or line end past the budget (#613)
        room = (int(max_new) - budget - 1) // 2 if max_new else THINK_GRACE
        grace = max(0, min(THINK_GRACE, room))
        if cap is not None:
            grace = min(grace, max(0, cap - budget))    # the hard close stays strictly under the cap too
        if grace > 0:
            soft, budget = budget, budget + grace
    return budget, soft, harness


def _prompt_reading(pr) -> bool:
    """True while the engine is still reading a prompt, from its PP progress tuple (read, total, reuse, ms):
    read < total.  A resumed engine call (the answer after a thinking-budget close, a retried segment) re-reads
    its prompt while the request already has generated tokens, so "has generated anything" is not the phase -
    the PP position is: below the total the engine is prefilling, at the total it is decoding."""
    return bool(pr and len(pr) >= 2 and pr[1] and pr[0] < pr[1])


def _progress_text(phase, generated, max_tokens, think_budget, max_context, rate, elapsed) -> str:
    """One progress line's text (without the [mntq] prefix).  While thinking, the figure that matters is
    the active thinking cap/budget (the harness cap, else the config's budget) against the model's
    context - not the request's max_tokens, which is the whole output's limit and reads as a thinking
    limit.  With no cap active the request's max_tokens is the honest denominator, named as such."""
    if phase == "thinking":
        limit = f"{think_budget} cap" if think_budget else f"{max_tokens} max"
        ctx = f" (ctx {max_context})" if max_context else ""
        return f"thinking: {generated} / {limit}{ctx}, {rate:.1f} tok/s, {elapsed:.0f} s"
    # a generation whose tokens are still held by the tool-call parser (a forced call's parameters) never
    # produced a classified event, so the status phase is still the request-start "reading the prompt" -
    # the prompt read is over by the time this branch runs; call it what it is
    label = "generating" if phase == "reading the prompt" else phase
    return f"{label}: {generated} of max {max_tokens} tokens, {rate:.1f} tok/s, {elapsed:.0f} s"


def think_stop_tables(tok) -> str:
    """The engine's soft close (#746): the ids that end a sentence or line, as GEN keys - `think_stop` (the token's own
    text ends one), `think_weak` (a bare . ! ? : one only when the token before does not end in a digit or a dot) and
    `think_dig` (the tokens that end in a digit or a dot).  "" for a tokenizer with no token list."""
    n = len(getattr(tok, "tokens", None) or ())
    if not n:
        return ""
    stop, weak, dig = [], [], []
    for t in range(n):
        try:
            text = tok.decode([t])
        except Exception:
            continue
        if not text:
            continue
        if text[-1].isdigit() or text[-1] == ".":
            dig.append(t)
        if _WEAK_BOUNDARY.fullmatch(text):
            weak.append(t)
        elif think_boundary(text):
            stop.append(t)
    j = lambda v: ",".join(map(str, v))
    return f" think_stop={j(stop)} think_weak={j(weak)} think_dig={j(dig)}" if stop or weak else ""


def think_boundary(text: str) -> bool:
    """The reasoning so far (its last characters will do) ends a line or a sentence: a newline, or . ! ? after
    something other than a digit or another dot (not "3." of "3.0", not "..."), closing quotes or brackets allowed
    after it."""
    return bool(_THINK_BOUNDARY.search(text))

# ---- log-probabilities (OpenAI's `logprobs` / `top_logprobs`; the DeepSeek engine's GEN logprobs=<n> and LP lines).
# The engine reports, for each token it writes, the token's logprob and its row's n most likely, from the model's
# softmax after the request's penalties, at temperature 1 and before top_k / top_p / min_p (OpenAI's convention: the
# same numbers whatever the request's temperature).  Only a request that asks gets them; an engine that does not say
# INFO logprobs=<n> is refused with a 400.
TOP_LOGPROBS_MAX = 20
LOGPROB_FLOOR = -9999.0           # OpenAI's logprob for a token the model gives no chance (-inf is no JSON number)


def logprobs_of(req: dict | None) -> int | None:
    """The engine's logprobs=<n> for a request (n alternatives a token, 0..20), None when it does not ask.
    OpenAI's chat completions: "logprobs": true asks, "top_logprobs" (0..20, 0 when absent) says how many alternatives;
    top_logprobs without logprobs true, or a value of the wrong type, is a 400 (ValueError) naming the field.  (The
    Responses API's include / top_logprobs arrive here in this form: serve/responses.py's normalize_request.)"""
    lp, top = (req or {}).get("logprobs"), (req or {}).get("top_logprobs")
    if lp is not None and not isinstance(lp, bool):
        raise ValueError("logprobs: true or false")
    if isinstance(top, str) and re.fullmatch(r"\s*\d+\s*", top):
        top = int(top)
    if top is not None:
        if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= TOP_LOGPROBS_MAX:
            raise ValueError(f"top_logprobs: an integer from 0 to {TOP_LOGPROBS_MAX}")
        if lp is not True:
            raise ValueError("top_logprobs: it needs \"logprobs\": true")
    return (top or 0) if lp is True else None


def logprobs_asked(req: dict | None) -> int | None:
    """logprobs_of() for a request already checked (Service.check_request): None for one it would refuse."""
    try:
        return logprobs_of(req)
    except ValueError:
        return None


class LpToken(int):
    """A token id from an engine asked for logprobs: the id itself, as every token goes through the server (the stop
    ids, the loop guard, fair slices), with its LP line's figures in `lp` - (its logprob, [(id, logprob), ...] its
    row's most likely, most likely first) - or None when the engine wrote none for it."""
    lp = None


def parse_lp(fields: list[str]):
    """An LP line's fields after its tag (`LP [<rid>]`): `<id> <logprob> <id>:<logprob> ...` -> (id, logprob,
    [(id, logprob), ...]); None for a line that does not read (cut short)."""
    try:
        top = []
        for f in fields[2:]:
            i, _, v = f.partition(":")
            top.append((int(i), float(v)))
        return int(fields[0]), float(fields[1]), top
    except (IndexError, ValueError):
        return None


def lp_attach(tok: LpToken, fields: list[str]) -> LpToken:
    """The token's LP line (its fields after the tag) into tok.lp, when the line is that token's."""
    got = parse_lp(fields)
    if got is not None and got[0] == int(tok):
        tok.lp = (got[1], got[2])
    return tok


def token_piece(tok, t: int) -> bytes:
    """One token's bytes (a logprobs entry's `bytes`): the tokenizer's own, else its decode; b"" for an id it lacks."""
    try:
        if hasattr(tok, "token_bytes"):
            return tok.token_bytes(int(t))
        return tok.decode([int(t)]).encode("utf-8")
    except (IndexError, KeyError, ValueError):
        return b""


def logprob_entry(tok, t, n_top: int) -> dict | None:
    """OpenAI's logprobs entry for token t - {token, logprob, bytes, top_logprobs: [{token, logprob, bytes}, ...]} -
    from its LP line (LpToken.lp; at most n_top alternatives); None for a token without one (the loop guard's own
    end of thinking).  A token split inside a UTF-8 character has the replacement character in `token` and its own
    bytes in `bytes`, as OpenAI's do."""
    lp = getattr(t, "lp", None)
    if lp is None:
        return None

    def piece(i, v):
        b = token_piece(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": v if math.isfinite(v) else LOGPROB_FLOOR,
                "bytes": list(b)}
    e = piece(int(t), lp[0])
    e["top_logprobs"] = [piece(i, v) for i, v in lp[1][:n_top]]
    return e


def model_management_setting(cfg: dict | None, env=None) -> bool:
    """llama.cpp's model management (/models/load, /models/unload, /models/sse: load the model, free its GPU memory,
    watch its state from an API client or a command): on unless the run config has "model_management": false or
    MNTQ_MODEL_MANAGEMENT says 0 / off / false / no; the environment, when set, wins over the config."""
    on = ("1", "on", "true", "yes")
    env = os.environ if env is None else env
    v = env.get("STRATA_MODEL_MANAGEMENT", env.get("MNTQ_MODEL_MANAGEMENT"))
    if v is not None and str(v).strip():
        return str(v).strip().lower() in on
    v = (cfg or {}).get("model_management")
    return bool(v) if v is not None else True


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard (serve/loop_guard.py), on unless MNTQ_LOOP_GUARD (STRATA_LOOP_GUARD) says 0 / off / false / no
    or the run config has "loop_guard": false; the environment, when set, wins over the config."""
    off = ("0", "off", "false", "no", "none")
    env = os.environ if env is None else env
    v = env.get("STRATA_LOOP_GUARD", env.get("MNTQ_LOOP_GUARD"))   # (main: MNTQ_* aliased, the config's env applied)
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in off
    v = (cfg or {}).get("loop_guard")
    return str(v).strip().lower() not in off if isinstance(v, str) else v is not False and v != 0


def force_tool_choice_setting(cfg: dict | None, env=None):
    """An operator-side forced tool choice for every harness (OpenAI Chat, Anthropic Messages and the
    Responses API alike): the run config's "force_tool_choice" ("required"/"any", or one declared tool's
    name), with MNTQ_FORCE_TOOL_CHOICE (STRATA_FORCE_TOOL_CHOICE) winning over the config. None (the
    default, and what "auto"/"none"/"off" say) leaves each client's own tool_choice alone - llama.cpp's
    behaviour. Applied in Service.prepare, the one funnel all three APIs pass through; a client's
    explicit choice (including "none", which strips the tools) always wins over this default."""
    off = ("", "0", "off", "false", "no", "none", "auto")
    env = os.environ if env is None else env
    v = env.get("STRATA_FORCE_TOOL_CHOICE", env.get("MNTQ_FORCE_TOOL_CHOICE"))
    if v is None or not str(v).strip():
        v = (cfg or {}).get("force_tool_choice")
    if v is None or v is False or v == 0:
        return None
    v = str(v).strip()
    if v.lower() in off:
        return None
    return "required" if v.lower() in ("required", "any", "tool") else v


def loop_guard_api_setting(cfg: dict | None, env=None) -> bool:
    """Whether the loop guard also applies to tool-bearing API requests (harnesses): off by default.
    llama.cpp has no loop guard - it never rewrites the prompt or slices, penalises and resumes a
    generation - and those interventions derail tool use in weak models (prompt fields scrubbed,
    repeats dropped mid-thought with a repetition penalty, thinking force-closed, tool calls blocked
    silently, turn ends suppressed by keep-going notes the client never sent). The guard stays on for
    the web chat; agent/API traffic gets a faithful pipe like llama.cpp's. Opt back in with
    "loop_guard_api": true in the run config or MNTQ_LOOP_GUARD_API=1 (STRATA_ likewise); a request's
    own "loop_guard": true/false still wins either way (Service._loop_guard_on)."""
    env = os.environ if env is None else env
    v = env.get("STRATA_LOOP_GUARD_API", env.get("MNTQ_LOOP_GUARD_API"))
    if v is not None and str(v).strip():
        return str(v).strip().lower() in ("1", "true", "yes", "on")
    v = (cfg or {}).get("loop_guard_api")
    return v is True or (isinstance(v, str) and v.strip().lower() in ("1", "true", "yes", "on"))


def client_stop_strings(req: dict | None) -> list[str]:
    """A request's own stop strings: OpenAI's "stop" (a string or a list) or Anthropic's "stop_sequences" (from
    Strata #454 - they were ignored, so a client that relied on them got text past its marker)."""
    s = (req or {}).get("stop")
    if s is None:
        s = (req or {}).get("stop_sequences")
    if isinstance(s, str):
        s = [s]
    return [x for x in s if isinstance(x, str) and x][:16] if isinstance(s, list) else []


# the penalties' window at most: what the engines count (GLM's and DeepSeek's samplers keep the last 4096 tokens) -
# a request's penalty_last_n / repeat_last_n of -1 (llama.cpp's "the whole context") asks for this
PENALTY_WINDOW_MAX = 4096

# a request's sampling fields and their JSON type (True: an integer); llama.cpp's names for two of them
SAMPLING_TYPES = (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                  ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                  ("penalty_last_n", True), ("seed", True))


def check_request_sampling(req: dict) -> None:
    """A request's sampling fields, read the way the run config's are, or a 400 (ValueError) that names the field.
    Some clients send numbers as strings ("temperature": "0.7"): read and used.  A value that cannot be read as its
    type ("temperature": "warm", "top_k": 40.5, "seed": true) is refused - before, it replaced the configured default
    and the engine line left it out, so the answer was silently greedy.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 or above 64 the widest list, a seed <= 0 none) and an absent or null field is not checked.
    llama.cpp's repeat_penalty / repeat_last_n are taken as repetition_penalty / penalty_last_n (those win); the window
    means what it means there (penalty_keys): 0 = no penalties, -1 = the whole context, below -1 refused."""
    if not isinstance(req, dict):
        return
    if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
        req["repetition_penalty"] = req["repeat_penalty"]
    window_key = "penalty_last_n"
    if req.get("penalty_last_n") is None and req.get("repeat_last_n") is not None:
        req["penalty_last_n"] = req["repeat_last_n"]
        window_key = "repeat_last_n"
    for key, integer in SAMPLING_TYPES:
        value = req.get(key)
        if value is None:
            continue
        what = f"{window_key if key == 'penalty_last_n' else key}: {'an integer' if integer else 'a number'}"
        if isinstance(value, str) and value.strip():
            try:
                num = float(value)
            except ValueError:
                raise ValueError(what) from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(what)
            if integer:
                if num != int(num):
                    raise ValueError(what)
                num = int(num)
            elif re.fullmatch(r"\s*[+-]?\d+\s*", value):
                num = int(value)
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(what)
    if isinstance(req.get("penalty_last_n"), int) and req["penalty_last_n"] < -1:
        raise ValueError(f"{window_key}: -1 (the whole context), 0 (no penalties) or a positive number of tokens")
    guard = req.get("loop_guard")                   # the loop guard for this request only (serve/loop_guard.py)
    if guard is not None and not isinstance(guard, bool):
        if isinstance(guard, str) and guard.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            req["loop_guard"] = guard.strip().lower() in ("true", "on", "1")
        elif isinstance(guard, int) and guard in (0, 1):
            req["loop_guard"] = bool(guard)
        else:
            raise ValueError("loop_guard: true or false")


def logit_bias_of(value, vocab_size: int | None = None) -> dict[int, float]:
    """OpenAI's logit_bias - {"<token id>": bias, ...}, bias -100..100 - as {id: bias}; {} for none.  A bias of -100
    bans the token.  Anything else is a 400 (ValueError) naming the field, before anything is sent."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('logit_bias: an object of {"<token id>": bias}')
    out = {}
    for token, bias in value.items():
        if isinstance(token, bool) or not re.fullmatch(r"[0-9]+", str(token)):
            raise ValueError("logit_bias: token ids are non-negative integers")
        tid = int(token)
        if tid > 2 ** 31 - 1 or (vocab_size and tid >= vocab_size):
            raise ValueError(f"logit_bias: token {tid} is outside the model's vocabulary")
        if isinstance(bias, str):
            try:
                bias = float(bias)
            except ValueError:
                raise ValueError("logit_bias: biases are numbers from -100 to 100") from None
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not -100 <= bias <= 100:
            raise ValueError("logit_bias: biases are numbers from -100 to 100")
        out[tid] = float(bias)
    if vocab_size and sum(b <= -100 for b in out.values()) >= vocab_size:
        raise ValueError("logit_bias: it cannot ban the whole vocabulary")
    return out


# A FROZEN engine (Strata #1317).  Silence alone proves nothing: on a slow PC the engine reads a long prompt chunk for
# minutes without a line.  But one that prints nothing for ENGINE_STALL_S and in that time uses no CPU, reads or writes
# no disk and leaves its GPUs idle is not slow, it is stuck (a deadlock, a driver stall), and waiting cannot help: it is
# ended, the request gets an error, and the next request starts it again.  One that is silent but working is never
# ended.  STRATA_ENGINE_STALL_S sets it (0 = off); it needs psutil (setup installs it), without it nothing is ended.
def _stall_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("STRATA_ENGINE_STALL_S", "90")))
    except ValueError:
        return 90.0


ENGINE_STALL_S = _stall_seconds()
# A request whose OWN lines stop (T / PP / DONE / ERR for its rid) is not slow, it is lost: the engine is working on
# other requests, so the engine-wide stall check above never fires, and this one waited for a line that no longer came
# while it held its place in the FIFO - four of those under --parallel and every request behind them waited for ever
# (nothing was logged, nothing expired).  After REQUEST_QUIET_S with no line of its own the request ends with an error
# (its place is given back) and the timeout is logged.  A prompt read reports PP lines as it goes, so quiet means lost,
# not busy; the waiting requests an engine admits later print "waits for a context" ... and 900 s is far past any read.
def _quiet_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("STRATA_REQUEST_QUIET_S", "900")))
    except ValueError:
        return 900.0


REQUEST_QUIET_S = _quiet_seconds()


# The longest a stopped request's own lines (T / PP / DONE) are waited for when it is drained after a cancel with
# --parallel: a STOP an engine does not honour (or a rid it has already let go) would otherwise hold the FIFO place for
# ever.  With one conversation the drain waits for the DONE (its lines share one queue with the next request's) and
# this is only when it says it is still waiting; a stuck engine there is ended by the stall watchdog (ENGINE_STALL_S).
def _drain_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("STRATA_DRAIN_S", "60")))
    except ValueError:
        return 60.0


DRAIN_S = _drain_seconds()
STALL_CPU_SHARE = 0.02      # the engine may use 2% of one core over the window and still count as stuck: its idle
                            # threads' polls (the GLM service threads sleep 2 ms at a time when quiet); work is cores
STALL_IO_EPS_B = 1 << 20    # bytes it may read or write in that window
STALL_GPU_BUSY = 5.0        # a GPU busier than this (%, NVML) is work


def engine_frozen(base: tuple[float, int], now: tuple[float, int], window_s: float) -> bool:
    """True when two (CPU seconds, disk bytes) samples of the engine process, window_s apart, show no work between."""
    return (now[0] - base[0]) <= max(0.5, STALL_CPU_SHARE * window_s) and (now[1] - base[1]) <= STALL_IO_EPS_B


# MNTQ_DS4_RESTORE_POINTS (4): the DeepSeek engine keeps restore points where a later prompt is likely to leave this
# one - its GEN line carries marks=<pos>,..., tail=<pos> and shared=<pos> - besides the end of the last prompt, the
# position before it and the anchor it keeps anyway.  N (1-16) turns them on, and is also the engine's cap a
# conversation (it reads the same setting); 0: no keys, every GEN line as before.  MNTQ_DS4_RESTORE_TAIL (512): how far
# before the prompt's end the tail point sits (0: none); it goes as tail=, not in marks=, because the engine leaves it
# out where its read stop costs more than reading those tokens again (most experts outside VRAM, #668).
RESTORE_LEAST = 1024        # no point before this many tokens: such a start is read again in about the time a point costs


def restore_point_settings(env=None) -> tuple[bool, int]:
    """(on, tail) from MNTQ_DS4_RESTORE_POINTS and MNTQ_DS4_RESTORE_TAIL (as the code reads them: mntq_names)."""
    env = os.environ if env is None else env

    def whole(name, default):
        try:
            return max(0, int(str(env.get(mntq_names.read_as(name), default)).strip()))
        except ValueError:
            return default
    return whole("MNTQ_DS4_RESTORE_POINTS", 4) > 0, whole("MNTQ_DS4_RESTORE_TAIL", 512)


def deepseek_restore_points(ids, user_id, system_id=None, tail=512, least=RESTORE_LEAST) -> dict:
    """Where the DeepSeek engine keeps restore points for this prompt -> {"marks": [pos, ...], "tail": pos, "shared":
    pos} (any may be missing; {}: none).  From the prompt's ids as the template wrote them: a turn opens with its role's special
    token (<｜User｜>, a tool result's turn too; <｜System｜> for a system message after the first user turn), and text
    inside a message never encodes to one (render_ids), so the positions are the template's own.

    - the start of the last user turn: its last message edited, or sent again after another answer, goes back there;
    - "tail": `tail` tokens before the end, when the last turn is longer than that: a new question after the same long
      document in the same message (the engine keeps it where its read stop costs less than reading those tokens);
    - "shared": the end of the system prompt and its tools (the first user turn): another conversation behind the same
      start goes back there, and the engine gives that point up last.
    Positions under `least` are left out: a start that short is read again in about the time a point costs."""
    if user_id is None or len(ids) < 2:
        return {}
    first = last = None
    for i, t in enumerate(ids):
        if t == user_id:
            first = i if first is None else first
            last = i
        elif t == system_id and first is not None:
            last = i
    marks, out = [], {}
    if first is not None and first >= least:
        out["shared"] = first
    if last is not None and last >= least and last != first:
        marks.append(last)
    t = len(ids) - tail
    if tail > 0 and t >= least and (last is None or t > last):
        out["tail"] = t
    if marks:
        out["marks"] = sorted(marks)
    return out


# The load's progress, for the dashboard's bar while a model (re)loads: narrate_start reads the engine's own
# lines as it starts and keeps this {state, stage, label, done, total, unit, detail, started} on the engine
# (engine.load_progress); Service.load_info adds the computed pct.  The stages follow the engine's own order
# (the weights, the experts into RAM, filling the GPU's expert cache, almost ready).  done/total are set only
# where the engine itself reports counts (the expert cache's slots, the profile's pre-fill) - where it does
# not, the bar sits at the stage's base percent and the elapsed seconds carry the "still going" signal.
LOAD_STAGE_PCT = {"starting": (2, 2), "weights": (8, 28), "experts": (30, 58), "cache": (62, 88),
                  "up": (92, 98), "done": (100, 100), "reload": (10, 90), "switch": (2, 90)}


def new_load_progress(label: str = "Starting the engine…") -> dict:
    return {"state": "loading", "stage": "starting", "label": label, "done": None, "total": None,
            "unit": None, "detail": None, "mb_done": None, "mb_total": None, "started": time.time()}


def load_total_bytes(args) -> int | None:
    """Bytes the load reads into RAM, from the config's own files - a pack's experts.bin (the arena) or
    the GGUF its experts come from: the denominator of the bar's megabytes.  None when neither is named
    (the bar then falls back to its stage shares)."""
    args = [str(a) for a in args or []]
    vals = []
    if "--pack" in args[:-1]:
        try:
            vals.append(os.path.getsize(Path(args[args.index("--pack") + 1]) / "experts.bin"))
        except (OSError, IndexError):
            pass
    for name in ("--native", "--gguf", "-m", "--model"):
        if name in args[:-1]:
            try:
                vals.append(_gguf_group_bytes(Path(args[args.index(name) + 1])))
            except (OSError, IndexError):
                pass
    vals = [v for v in vals if v]
    return max(vals) if vals else None


def _gguf_group_bytes(p: Path) -> int:
    """A split GGUF's total bytes (every present `<stem>-0000N-of-0000M.gguf` shard): the arena reads
    experts from all of them, so shard 1 alone understated the load (the bar sat at 45% with the
    experts already in)."""
    m = re.match(r"^(.*-)(\d+)-of-(\d+)(\..*)$", p.name)
    if not m:
        return os.path.getsize(p)
    sibs = list(p.parent.glob(f"{m.group(1)}*-of-{m.group(3)}{m.group(4)}"))
    sizes = []
    for s in sibs:
        try:
            sizes.append(s.stat().st_size)
        except OSError:
            pass
    return sum(sizes) if sizes else os.path.getsize(p)


def _model_file_bytes(p: Path) -> int:
    """One model file's bytes, every shard of it: a split GGUF's group (_gguf_group_bytes), a split
    safetensors-style set (`model-00001-of-00002.safetensors`) summed the same way, else the file itself."""
    if p.suffix.lower() == ".gguf":
        return _gguf_group_bytes(p)
    m = re.match(r"^(.*-)(\d+)-of-(\d+)(\..*)$", p.name)
    if m:
        sibs = list(p.parent.glob(f"{m.group(1)}*-of-{m.group(3)}{m.group(4)}"))
        total = 0
        for s in sibs:
            try:
                total += s.stat().st_size
            except OSError:
                pass
        if total:
            return total
    return os.path.getsize(p)


def _dir_total_bytes(d: Path) -> int | None:
    """Every file under a model/pack folder (EXL3/safetensors shards, experts.bin, dense weights; the
    tokenizer and configs beside them are negligible): the folder's total, or None when it holds nothing."""
    total = 0
    for root, _dirs, files in os.walk(d):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total or None


def _mb_delta(rss_delta: int, read_delta: int | None, private_delta: int | None = None) -> int:
    """Megabytes the load has read in, from the engine process's own counters: its memory growth (the
    arena path), its disk reads (reads through the staging ring), or its private working set growth
    (the from-GGUF RAM-tier copy: pinned pages accumulate while the mapped source pages are trimmed,
    so total memory - RSS - sits still while gigabytes are copied into pinned RAM)."""
    return max(rss_delta or 0, read_delta or 0, private_delta or 0) // (1024 * 1024)


def _proc_priv(psutil_mod, proc) -> int | None:
    """The process's private working set bytes (Windows: memory_full_info().private), or None."""
    try:
        return int(proc.memory_full_info().private)
    except Exception:  # noqa: BLE001 - not offered here: the other counters carry the bar
        return None


def _mb_set(p: dict, mib: int) -> None:
    """Loaded megabytes, monotonic and capped at the total (the engine's own reported anchors)."""
    total = p.get("mb_total")
    mib = max(0, int(mib))
    if total:
        mib = min(mib, total)
    if p.get("mb_done") is None or mib > p["mb_done"]:
        p["mb_done"] = mib


def load_progress_apply(p: dict | None, line: str) -> None:
    """One engine log line -> the load's progress (mutates p; a finished load is left alone)."""
    if not p or p.get("state") != "loading":
        return
    m = re.search(r"pre-filled (\d+) of (\d+) slots", line)
    if m:
        if p.get("done") != int(m.group(2)):
            # (the fill just completed: the RAM-tier copy that follows has no log lines and no counter
            # that moves - pinned allocations land upfront - so the snapshot eases from here to the
            # resident anchor by elapsed time instead of freezing, then jumping at the line)
            p["_seg_from_mb"] = p.get("mb_done") or 0
            p["_seg_t0"] = time.time()
        p.update(stage="cache", done=int(m.group(1)), total=int(m.group(2)), unit="experts",
                 label="Filling the GPU's expert cache"); return
    m = re.search(r"expert cache (\d+) slots", line)
    if m and "auto" not in line:
        p.update(stage="cache", done=None, total=int(m.group(1)), unit="experts",
                 label="Filling the GPU's expert cache"); return
    if "PLE on" in line or "expert arena:" in line or "experts read from the model file" in line \
            or "PLE off" in line:
        if p.get("stage") != "experts":
            p.update(stage="experts", label="Loading the experts into RAM", done=None, total=None,
                     unit=None, detail=None)
        return
    if " loaded " in line and "GiB at" in line:
        p["detail"] = f"{line.split(' loaded ', 1)[1].split(' at ')[0].strip()} of experts loaded into RAM"
        try:
            gib = float(line.split(" loaded ", 1)[1].split(" GiB")[0]) * 1024
            if gib > (p.get("mb_total") or 0):
                p["mb_total"] = int(gib)          # (the arena's own total: the authoritative denominator)
            p["_anchored"] = True
            _mb_set(p, gib)
        except (ValueError, IndexError):
            pass
        return
    m = re.search(r"experts: (\d+) experts \(([\d.]+) GiB of ([\d.]+)\) resident in RAM", line)
    if m:
        p["_seg_from_mb"] = None                     # (the copy is done: the anchor below carries it)
        p["_anchored"] = True
        p["detail"] = f"{int(m.group(1)):,} experts resident in RAM"
        # (by this line every expert byte has been read in: the sampled megabytes - which undercount
        # mmap-backed pages - catch up to the arena's total here)
        try:
            total_mb = float(m.group(3)) * 1024
            if total_mb > (p.get("mb_total") or 0):
                p["mb_total"] = int(total_mb)
            _mb_set(p, total_mb)
        except ValueError:
            pass
        return
    if "session is up" in line:
        p["_seg_from_mb"] = None
        p.update(stage="up", label="Almost ready", done=None, total=None, unit=None, detail=None); return
    m = re.search(r"(\d+) MiB of weights loaded", line)
    if m:
        p["detail"] = f"{m.group(1)} MiB of weights read"
        _mb_set(p, int(m.group(1)))
        return
    m = re.search(r"(\d+) native projection matrices", line)
    if m:
        p["detail"] = f"{m.group(1)} native projection matrices read"; return
    if p.get("stage") == "starting" and ("weights" in line or "native pack" in line
                                         or "loading" in line.lower()):
        p.update(stage="weights", label="Reading the model's weights")


def load_snapshot(p: dict | None, now: float | None = None) -> dict | None:
    """p as the dashboard reads it: a copy with its computed pct (the stage's share, interpolated by
    done/total where the engine gave both) and the seconds the load has taken so far."""
    if not p:
        return None
    out = dict(p)
    lo, hi = LOAD_STAGE_PCT.get(out.get("stage") or "starting", (2, 90))
    done, total = out.get("done"), out.get("total")
    out["pct"] = round(lo + (hi - lo) * done / total) if done is not None and total else lo
    if out.get("state") == "loading" and out.get("mb_total") and out.get("mb_done") is not None:
        # (megabytes actually read in: the bar follows the load's own pace until the engine reports ready.
        # The cache count's stage share must not lift it above the megabytes - after the fill the RAM tier
        # still copies for a while, and a lifted bar would sit frozen at its top while that happens)
        out["pct"] = min(97, round(100 * out["mb_done"] / out["mb_total"]))
        seg = out.get("_seg_from_mb")
        if seg is not None and out.get("stage") == "cache" and done is not None and done >= (total or 0):
            # (the silent copy after the fill: no counter moves measurably - allocations landed upfront,
            # the copy is memcpy between mapped and pinned pages - so ease from the measured reading at
            # the fill's completion toward the cap by elapsed time, between the two measured anchors)
            import math
            t0 = out.get("_seg_t0") or out["started"]
            now_s = time.time() if now is None else now
            frac = 1.0 - math.exp(-max(0.0, now_s - t0) / 18.0)
            seg_mb = seg + (0.97 * out["mb_total"] - seg) * frac
            if seg_mb > out["mb_done"]:
                out["mb_done"] = int(seg_mb)
                out["pct"] = min(97, round(100 * out["mb_done"] / out["mb_total"]))
    if out.get("state") == "loading":
        # (smooth the display toward the measured percent: sampled megabytes can race ahead of the
        # real work (a mapped file faults in wholesale during weights/layout), and a raw peg at the
        # total then sits frozen for the rest of the load - chasing with a time constant instead
        # keeps the bar moving at the load's own pace and never snapping stage to stage)
        import math
        now_s = time.time() if now is None else now
        disp = p.get("_disp_pct")
        if disp is None:
            disp = out["pct"]
        else:
            dt = max(0.0, now_s - (p.get("_disp_t") or now_s))
            alpha = 1.0 if dt > 120 else 1.0 - math.exp(-dt / 6.0)
            disp = disp + (out["pct"] - disp) * alpha
        p["_disp_pct"], p["_disp_t"] = disp, now_s
        out["pct"] = round(disp)
    hi = max(int(p.get("_pct_hi") or 0), out["pct"])     # (never backwards: the stage share handed over
    p["_pct_hi"] = hi                                    #  to the megabyte share dips once at the seam)
    out["pct"] = hi
    out = {k: v for k, v in out.items() if not k.startswith("_")}
    end = out.get("ended") or (time.time() if now is None else now)   # (a finished load's seconds stay frozen)
    out["elapsed_s"] = round(max(0.0, end - out["started"]), 1) if out.get("started") else None
    return out


def _placeholder_engine(cls):
    """An engine object before its __init__ runs (main's early dashboard: serve() answers health and the load
    bar while the real __init__ - minutes of loading - runs on this same object, as restart() already does).
    alive() reads False (ended, no process yet); the caller holds Service._engine_start across the __init__,
    so no request starts the engine twice."""
    e = object.__new__(cls)
    e.max_context, e.info, e.vram, e.last = 0, {}, [], {}
    e.load_s, e.load_progress, e.progress, e.prefill_tok_s_mean = 0.0, new_load_progress(), None, None
    e.ended, e.proc = True, None
    return e


def narrate_start(log_path: str, offset: int, args: list, done: threading.Event, heartbeat=20.0,
                  progress: dict | None = None, proc_pid=None) -> None:
    """While the engine starts, say in the server window what it is doing, from its log: the start reads tens of GB
    into RAM and locks part of it for the GPU, and on many PCs everything is slow or frozen for a minute or more -
    people closed the window thinking it had hung.  The warning comes at that step, not after it."""
    gb = 0.0
    if "--native" in args:                              # about the size of the experts it will read
        try:
            gb = os.path.getsize(args[args.index("--native") + 1]) / 1e9
        except (OSError, IndexError):
            pass
    size = f"about {gb:.0f} GB" if gb >= 1 else "tens of GB"
    # (the bar's megabytes: the arena read is the long part, and the engine's memory grows by exactly
    # what it has copied in - sampled here while the log is tailed, against the files' own total)
    total_b = load_total_bytes(args)
    total_mb = total_b // (1024 * 1024) if total_b else None
    if progress is not None and progress.get("state") == "loading" and total_mb:
        progress["mb_total"] = total_mb
        if "--pack" in args[:-1]:
            try:
                if (Path(args[args.index("--pack") + 1]) / "experts.bin").is_file():
                    progress["_mb_accurate"] = True   # (the arena read: sampled megabytes are exact)
            except (OSError, IndexError):
                pass
    base_rss = base_read = base_priv = None
    try:
        import psutil as _psutil
    except Exception:  # noqa: BLE001 - no psutil: the bar keeps its stage shares
        _psutil = None

    def sample_mb():
        nonlocal base_rss, base_read, base_priv
        if _psutil is None or not total_mb or proc_pid is None or progress is None \
                or progress.get("state") != "loading":
            return
        try:
            pid = proc_pid()
            if not pid:
                return
            proc = _psutil.Process(pid)
            rss = proc.memory_info().rss
            try:
                read_b = proc.io_counters().read_bytes
            except Exception:  # noqa: BLE001 - no IO counters here: memory growth only
                read_b = None
            priv = _proc_priv(_psutil, proc)
        except Exception:  # noqa: BLE001 - the engine went away mid-sample: the last reading stands
            return
        if base_rss is None:
            base_rss, base_read, base_priv = rss, read_b, priv
            return
        _mb_set(progress, _mb_delta(rss - base_rss, None if read_b is None or base_read is None
                                    else read_b - base_read,
                                    None if priv is None or base_priv is None else priv - base_priv))

    t0 = last = time.time()
    said = set()

    def say(key, text):
        nonlocal last
        if key not in said:
            said.add(key)
            last = time.time()
            print(text, flush=True)

    say("weights", "[mntq] starting the engine: reading the model's weights ...")
    pos = offset
    while not done.wait(0.5):
        sample_mb()
        try:
            with open(log_path, "rb") as f:
                f.seek(pos)
                chunk = f.read()
        except OSError:
            chunk = b""
        if chunk.count(b"\n"):
            cut = chunk.rfind(b"\n") + 1
            pos += cut
            for line in chunk[:cut].decode("utf-8", "replace").splitlines():
                load_progress_apply(progress, line)
                if "PLE on" in line or "expert arena:" in line:
                    if progress and progress.get("state") == "loading":
                        progress["label"] = f"Loading the experts into RAM ({size}) and locking part of them for the GPU"
                    say("arena", f"[mntq] loading the experts into RAM ({size}) and locking part of them for the GPU.\n"
                                 "         YOUR PC CAN BE SLOW OR STOP RESPONDING FOR 1-3 MINUTES NOW - this is normal.\n"
                                 "         Please wait and don't close this window; the browser opens when it is ready.")
                elif " loaded " in line and "GiB at" in line:
                    say("loaded", "[mntq] experts loaded: " + line.split(" loaded ", 1)[1].strip() +
                        f" ({time.time() - t0:.0f} s so far)")
                elif "expert cache " in line and " slots, " in line and "auto" not in line:
                    n = line.split("expert cache ", 1)[1].split(";")[0].replace(" slots,", " experts,").strip()
                    say("cache", f"[mntq] filling the GPU's expert cache ({n}) ...")
                elif "session is up" in line:
                    say("up", "[mntq] almost ready ...")
                elif "WARNING - " in line:   # the engine's own (e.g. Windows' commit limit capping the RAM tier)
                    print("[mntq] WARNING: " + line.split("WARNING - ", 1)[1].strip(), flush=True)
        if time.time() - last > heartbeat:
            last = time.time()
            print(f"[mntq] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class StrataEngine:
    """The resident engine: `strata --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default, which is greedy; `temperature=0` means the same thing, so it is not forwarded.
    """

    gpu_busy = None   # () -> bool: the engine's GPUs are working (the service's telemetry); kept across restarts
    multi = 0         # READY ... multi=<n> (set per start; the class default for engines built without __init__)

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, required: bool = True):
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died (issue #27)
        self.hot_draft = self.hot_from_args(args)   # the draft scalars this start carries (per-request GEN keys)
        self.start_error = None   # (required=False: why the start failed, the object still built - see below)
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack")}
        self.model_path = paths.get("--native") or paths.get("--pack", "pack/full")
        self.log_path = log
        self.log = SharedLogSink(log) if log else subprocess.DEVNULL
        self.load_progress = new_load_progress()        # (the dashboard's load bar: the narrator keeps it)
        loading = threading.Event()                     # set once READY: the narrator below stops
        log_start = os.path.getsize(log) if log else 0
        if log:
            threading.Thread(target=narrate_start, args=(log, log_start, args, loading),
                             kwargs={"progress": self.load_progress,
                                     "proc_pid": lambda: getattr(self.proc, "pid", None)
                                     if getattr(self, "proc", None) is not None else None},
                             daemon=True).start()
        self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE if log else subprocess.DEVNULL,
                                     text=True, encoding="utf-8", bufsize=1, env=env,
                                     creationflags=_engine_creationflags())
        if log:
            threading.Thread(target=self._pump_stderr, args=(self.proc.stderr, self.log),
                             daemon=True).start()
        # A pump thread belongs to one process generation.  restart() calls __init__ again on the same object;
        # the old pump must not be able to mark the new generation ended when its stdout finally closes.
        self._pump_epoch = getattr(self, "_pump_epoch", 0) + 1
        self.ended = False
        self.max_context = 0
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.can_pause = False           # ... and PAUSE: a STOP that keeps the state with what was written (fair slices)
        self.multi = 0                   # READY ... multi=<n>: n conversations at once (requests tagged rid=<id>)
        self._routes: dict[int, queue.Queue] = {}       # rid -> its lines (multi)
        self._routes_lock = threading.Lock()
        self._rids = itertools.count(1)
        self._tls = threading.local()                   # the request this thread is generating (pause())
        self.last = {}
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.tier_facts = {}             # GB figures from this start's log, for lanes INFO/STAT do not report (Monitor)
        self.vram = []                   # VRAM lines: what each part holds on its GPU (the Monitor's GPU map)
        self._prefill_tok_s_mean = None
        self._progress = None            # (read, total, reuse, ms) prompt progress while a prompt is read, from PP lines
        try:                             # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        for line in self.proc.stdout:
            if line.startswith("NOTE "):
                print("[mntq] " + line[5:].strip(), flush=True)
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    self.info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("VRAM "):
                part = gpu_map.parse(line)
                if part:
                    self.vram.append(part)
            if line.startswith("READY"):
                f = line.split()
                self.max_context = int(f[1])
                self.can_stop = "stop" in f[2:]
                self.can_pause = "pause" in f[2:]
                self.multi = next((int(x[6:]) for x in f[2:] if x.startswith("multi=") and x[6:].isdigit()), 0)
                break
        loading.set()
        if self.max_context > 0:
            self.load_progress.update(state="done", stage="done", label="Ready", ended=time.time())
        else:
            self.load_progress.update(state="failed", label="The engine did not start", ended=time.time())
        if self.max_context <= 0:
            msg = "the engine exited before it was ready" + (f" (see {log})" if log else "")
            if required:
                raise RuntimeError(msg)
            # required=False (the dashboard's own start): keep the object - spawn/info/proc are set, alive()
            # reads False on the dead process, and ensure_engine/restart() tries the start again on the next
            # request - so a failed start (a context the card cannot hold) leaves the dashboard up with the
            # settings fixable, instead of the process dying on a traceback.
            self.start_error = msg
            self.lines: queue.Queue = queue.Queue()
            threading.Thread(target=self._pump, daemon=True).start()
            return
        # (from PR #41, midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        if log:
            self._context_cost(log_start)
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _context_cost(self, offset: int):
        """What this start's context costs in VRAM, from the GLM engine's own start lines ("CUDA0 VRAM before the
        expert pool: ... state/KV (32768 ctx) 0.66"), summed over its GPUs: the dashboard scales it to the context
        sizes it offers (measured here, so it fits this model, this split and these cards)."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(offset)
                text = f.read(8 << 20).decode("utf-8", "replace")
        except OSError:
            return
        per = {}
        for m in re.finditer(r"\b((?:CUDA|HIP)\d+) VRAM before the expert pool:.*?state/KV \((\d+) ctx\) ([\d.]+)", text):
            per[m.group(1)] = (int(m.group(2)), float(m.group(3)))
        if per:
            self.info["kv_ctx"] = max(c for c, _ in per.values())
            self.info["kv_gb"] = round(sum(g for _, g in per.values()), 3)
        # the tiering widget's fallback facts (serve/memory_tiers.py): lanes whose INFO carries no GB
        # (the Qwen native serve lane) and which emit no STAT still log their load's sizes once -
        # the expert cache's GiB, the experts loaded into RAM, the static weights' MiB.  Read here,
        # once, from this start's own log; INFO/STAT figures where an engine reports them win.
        facts = {}
        cache = list(re.finditer(r"expert cache (\d+) slots, ([\d.]+) (GiB|GB) of VRAM", text))
        if cache and "vram_gb" not in self.info:
            facts["vram_gb"] = float(cache[-1].group(2)) * (1.0 if cache[-1].group(3) == "GiB" else 1e9 / 2**30)
        loaded = list(re.finditer(r"\bloaded ([\d.]+) (GiB|GB) at [\d.]+", text))
        if loaded and "ram_gb" not in self.info:
            facts["ram_gb"] = float(loaded[-1].group(1)) * (1.0 if loaded[-1].group(2) == "GiB" else 1e9 / 2**30)
            facts["ram_includes_vram"] = 1   # (the arena holds every expert; the VRAM cache holds copies of some)
        # the from-GGUF lane's resident tier ("8756 experts (20.13 GiB of 23.55) resident in RAM (14.34 GiB
        # pinned)"): the first figure is the arena's resident bytes - the complement of the GPU tiers, so
        # NOT ram_includes_vram. Without it a from-GGUF model has no ram_gb and no distribution at all.
        resident = list(re.finditer(
            r"experts: \d+ experts \(([\d.]+) (GiB|GB) of [\d.]+\) resident in RAM", text))
        if resident and "ram_gb" not in facts and "ram_gb" not in self.info:
            facts["ram_gb"] = float(resident[-1].group(1)) * \
                (1.0 if resident[-1].group(2) == "GiB" else 1e9 / 2**30)
        weights = sum(float(m.group(1)) / (1024 if m.group(2) == "MiB" else 1)
                      for m in re.finditer(r"([\d.]+) (MiB|GiB|GB) of weights(?: loaded|\s*$)", text, re.M))
        if weights:
            facts["static_gb"] = round(weights, 3)
        # the PLE table resident in RAM (--ple-io ram): warmed into the file cache whole or as a prefix,
        # or pinned into a locked anonymous arena (full or prefix) on an explicit RAM budget - the first
        # figure is the resident bytes either way, so the tiering widget counts them in the RAM tier,
        # not in the SSD remainder (serve/memory_tiers.py)
        ple = [(m.end(), m) for m in re.finditer(
            r"PLE table: ([\d.]+) (GiB|GB)(?: of [\d.]+ (?:GiB|GB))? (?:partially )?(?:pinned|warmed)", text)]
        if ple:
            m = max(ple)[1]
            facts["ple_ram_gb"] = float(m.group(1)) * (1.0 if m.group(2) == "GiB" else 1e9 / 2**30)
        # the native token embedding is pinned in host memory (its startup line's MiB): RAM-resident too
        emb = list(re.finditer(r"token embedding type \d+ in mapped host memory \(([\d.]+) MiB\)", text))
        if emb:
            facts["emb_ram_gb"] = float(emb[-1].group(1)) / 1024
        if facts:
            self.tier_facts = facts

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it)."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def stop(self, timeout: float = 60.0):
        """Ask the engine to end (QUIT: it frees its GPU memory itself), and end it if it does not in time - then wait
        until the GPUs have that memory back."""
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.ended = True
        wait_gpu_release(self.proc.pid)

    def _pump_stderr(self, stream, sink):
        """Drain the engine's stderr through the shared log writer, one whole line at a time."""
        try:
            for line in stream:
                sink.write(line)
            sink.flush()
        except (OSError, ValueError):
            pass

    def _pump(self):
        # Capture this generation's state.  restart() rebinds self.proc/lines/_routes; an old pump that reaches
        # EOF late must not mark the NEW engine ended or inject sentinels into its queues.
        proc, lines = self.proc, self.lines
        routes, routes_lock, multi = self._routes, self._routes_lock, self.multi
        epoch = self._pump_epoch
        for line in proc.stdout:
            if line.startswith("VRAM "):
                self._vram_line(line)
                continue
            if multi and self._route(line, routes, routes_lock):
                continue
            lines.put(line)
        if getattr(self, "_pump_epoch", -1) == epoch:  # only this generation's EOF ends this engine
            self.ended = True                           # its output closed: it is gone, even before the OS says so
        lines.put(None)
        with routes_lock:
            for q in routes.values():
                q.put(None)

    def _vram_line(self, line: str) -> None:
        """A VRAM line after the start (mntq-ds4: its vision tower's room taken for a request's pictures, then given
        back): the Monitor's map of that GPU follows it."""
        part = gpu_map.parse(line)
        if part:
            self.vram = [part if v.get("dev") == part["dev"] else v for v in self.vram]

    _TAGGED = ("T ", "LP ", "PP ", "DONE ", "ERR ")

    def _route(self, line: str, routes=None, routes_lock=None) -> bool:
        """Several conversations at once: a request's own lines (T / LP / PP / DONE / ERR <rid> ...) go to its queue, the
        engine's (STAT, NOTE) are handled here; True when the line was taken.  The pump passes the routes it captured
        at start so an EOF after a restart cannot write into the new engine's queue."""
        routes = self._routes if routes is None else routes
        routes_lock = self._routes_lock if routes_lock is None else routes_lock
        if line.startswith(self._TAGGED):
            f = line.split(None, 2)
            if len(f) >= 2 and f[1].isdigit():
                with routes_lock:
                    q = routes.get(int(f[1]))
                if q is not None:
                    q.put(line)
                    return True
                return line.startswith(("T ", "LP ", "PP ", "DONE "))   # a request already gone: dropped
            return False
        if line.startswith("STAT "):
            self._parse_stat(line)
            return True
        if line.startswith("NOTE "):
            print("[mntq] " + line[5:].strip(), flush=True)
            return True
        return False

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), else RAM."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/dahanco/mantiq/issues.")
        if getattr(getattr(self, "proc", None), "returncode", None) in (-2, -15):   # (#539: read as a lack of RAM)
            return ("A signal from outside ended it (SIGINT or SIGTERM: Ctrl+C, kill, a service manager), not a lack "
                    "of RAM.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and self.proc.poll() is None

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the engine process has used so far; None without psutil."""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:  # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    def _stall_check(self, heard: float, state: dict) -> str | None:
        """Called while the engine is silent (since `heard`, monotonic): a baseline soon after its last line, and at
        ENGINE_STALL_S of silence the comparison - no CPU, disk or GPU work in all that time: why it is ended."""
        t = time.monotonic()
        age = t - heard
        if "base" not in state:
            state["base"], state["t"], state["next"] = self._activity(), t, ENGINE_STALL_S
            return None
        if state["base"] is None or age < state["next"]:
            return None
        now = self._activity()
        try:
            gpu = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu = False
        if now is not None and not gpu and engine_frozen(state["base"], now, t - state["t"]):
            return (f"the engine said nothing for {age:.0f} s and used no CPU, disk or GPU in that time, so it was stuck "
                    "and has been ended (STRATA_ENGINE_STALL_S sets this, 0 = off)")
        state["base"], state["t"], state["next"] = now, t, age + ENGINE_STALL_S   # working: look again a window later
        return None

    def _end(self, why: str):
        """End a stuck engine now; the next request starts it again (Service.run)."""
        print(f"[mntq] {why}", flush=True)
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def restart(self):
        """Start the engine again (the same command) after it died; the new process has its own line queue."""
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass
        wait_gpu_release(self.proc.pid)
        with self._routes_lock:                         # requests still waiting on the dead one: it is gone
            for q in self._routes.values():
                q.put(None)
        info = dict(self.info)
        # The rid counter and the routes go on across the start: __init__ makes a new counter (from 1) and a new
        # table, and a request that comes in while the old ones are still unwinding would then be given the number of
        # one of them - its lines went to THAT request's queue, the request whose number it took popped its entry, and
        # it waited for its own lines for ever, holding its place in the FIFO (four of those under --parallel and no
        # request starts any more, the queue filling with requests nothing ever takes: the engine restart was the
        # trigger, the silent wait the bug).
        rids, routes, routes_lock = self._rids, self._routes, self._routes_lock
        ctx = self.max_context
        self.ended = False
        try:
            self.__init__(*self.spawn)
        except Exception:
            # (#351: a start that fails - a GPU that fell off the bus - left max_context 0, so every later request
            #  failed its size check with "exceeds the context (0)" before ensure_engine could try again; the context
            #  stays what it was, the next request starts it again or says why it cannot)
            self.max_context = ctx
            self.info = {**info, **self.info}
            self._rids, self._routes, self._routes_lock = rids, routes, routes_lock
            raise
        self._rids, self._routes, self._routes_lock = rids, routes, routes_lock
        self.info = {**info, **self.info}

    @property
    def last(self) -> dict:
        """The last DONE's figures.  With several conversations at once (multi), the figures of the request this thread
        runs (#310): requests decoded together finish within a step of each other, and one shared field let a request
        report another's timings and cached tokens.  Each request thread has its own (an empty one until its DONE)."""
        if self.multi:
            t = self._tls
            if not hasattr(t, "last"):
                t.last = {}
            return t.last
        return self._last

    @last.setter
    def last(self, v: dict):
        if self.multi:
            self._tls.last = v
        else:
            self._last = v

    @property
    def prefill_tok_s_mean(self):
        """Prompt-read speed for this request thread; see `last` for why multi mode needs TLS."""
        if self.multi:
            return getattr(self._tls, "prefill_tok_s_mean", None)
        return self._prefill_tok_s_mean

    @prefill_tok_s_mean.setter
    def prefill_tok_s_mean(self, v):
        if self.multi:
            self._tls.prefill_tok_s_mean = v
        else:
            self._prefill_tok_s_mean = v

    @property
    def progress(self):
        """(read, total, reuse, ms) for this request thread, not another conversation's in multi mode."""
        if self.multi:
            return getattr(self._tls, "progress", None)
        return self._progress

    @progress.setter
    def progress(self, v):
        if self.multi:
            self._tls.progress = v
        else:
            self._progress = v

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate fields
            self.last.update(hits=int(f[9]), lookups=int(f[10]))

    def _parse_stat(self, line):
        """STAT key=value ... (the GLM engine, every few tokens): live expert-tier counters for the Monitor."""
        st = {}
        for kv in line.split()[1:]:
            k, _, v = kv.partition("=")
            try:
                st[k] = float(v)
            except ValueError:
                st[k] = v
        st["time"] = time.time()
        self.stat = st
        hist = getattr(self, "stat_history", None)
        if hist is None:
            hist = self.stat_history = collections.deque(maxlen=120)
        hist.append(st)

    @staticmethod
    def hot_from_args(args: list) -> dict:
        """The draft scalars an engine start's args carry, as the per-request overrides sampling_keys sends
        (draft_conf / mtp_drafts / dflash_drafts / prompt_lookup): only what the flags name - an absent flag
        keeps the engine's own default and sends nothing."""
        out: dict = {}
        dc = models.flag(list(args), "--draft-conf")
        if dc is not None:
            try:
                out["draft_conf"] = float(dc)
            except ValueError:
                pass
        mt = models.flag(list(args), "--mtp-max-t")   # drafts + 1 (the pending token); 1 = off
        if mt is not None:
            try:
                out["mtp_drafts"] = max(0, int(mt) - 1)
            except ValueError:
                pass
        if models.flag(list(args), "--draft") == "dflash2":
            sp = models.flag(list(args), "--spec")   # the pack's window is drafts + 1
            if sp is not None:
                try:
                    out["dflash_drafts"] = max(1, min(7, int(sp) - 1))
                except ValueError:
                    pass
        else:
            dn = models.flag(list(args), "--spec-draft-n-max")
            if dn is not None:
                try:
                    out["dflash_drafts"] = max(1, min(7, int(dn)))
                except ValueError:
                    pass
        sd = models.flag(list(args), "--suffix-draft")
        if sd is not None:
            try:
                out["prompt_lookup"] = int(sd) != 0
            except ValueError:
                pass
        return out

    def set_hot_draft(self, hot: dict | None) -> None:
        """Replace the per-request draft scalars (a settings save on the running model: they apply from the
        next request, no engine restart)."""
        self.hot_draft = {k: v for k, v in (hot or {}).items() if v is not None}

    def _with_hot(self, sampling: dict | None) -> dict | None:
        """`sampling` with the engine's hot draft scalars merged UNDER the request's own values. Only an
        engine that advertises draft_swap=1 (the native Qwen serve) reads the keys; others keep their line."""
        hot = getattr(self, "hot_draft", None)
        if not hot or not (getattr(self, "info", None) or {}).get("draft_swap"):
            return sampling
        merged = dict(hot)
        for k, v in (sampling or {}).items():
            if v is not None:
                merged[k] = v
        return merged

    @staticmethod
    def sampling_keys(sampling: dict) -> str:
        keys = ""
        t = sampling.get("temperature")
        tb, te = sampling.get("_think_budget"), sampling.get("_think_end")   # the run config's (StrataService.run)
        think = f" think_budget={tb} think_end={te}" if isinstance(tb, int) and isinstance(te, int) and tb > 0 and \
            te >= 0 else ""
        soft, stops = sampling.get("_think_soft"), sampling.get("_think_stops")
        if think and isinstance(soft, int) and soft > 0 and isinstance(stops, str) and stops:
            think += f" think_soft={soft}{stops}"   # (#746: the engine closes at the sentence's end, a prefix of the state)
        # setup's calibration (tools/calibrate.py): engine settings for this request only, measured without a restart
        tune, tune_keys = sampling.get("strata_tune"), ""
        if isinstance(tune, dict):
            for k in ("pcie_frac", "spec_min_p", "spec_cum"):
                v = tune.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
                    tune_keys += f" {k}={float(v)!r}"
            sd = tune.get("suffix_draft")   # the DeepSeek engine's prompt lookup beside DSpark: off (0) / on (1)
            if isinstance(sd, int) and not isinstance(sd, bool) and sd in (0, 1):
                tune_keys += f" suffix_draft={sd}"
            ct = tune.get("cpu_threads")   # the GLM engine's CPU lane threads (more: STRATA_GLM_CPU_LANE_MAX)
            if isinstance(ct, int) and not isinstance(ct, bool) and ct > 0:
                tune_keys += f" cpu_threads={ct}"
            rc = tune.get("read_chunks")   # ... and the pieces it reads an expert from the SSD in (x3)
            if isinstance(rc, int) and not isinstance(rc, bool) and 1 <= rc <= 16:
                tune_keys += f" read_chunks={rc}"
            mw = tune.get("miss_skip_w")   # the GLM engine's light-miss bar (STRATA_GLM_MISS_SKIP_W) for this request
            if isinstance(mw, (int, float)) and not isinstance(mw, bool) and 0.0 <= float(mw) <= 1.0:
                tune_keys += f" miss_skip_w={float(mw)!r}"
            mf = tune.get("miss_skip_from")   # ... and its first layer (STRATA_GLM_MISS_SKIP_FROM)
            if isinstance(mf, int) and not isinstance(mf, bool) and 0 <= mf <= 1000:
                tune_keys += f" miss_skip_from={mf}"
            sw = tune.get("spec")   # the GLM engine's DFlash decode: its verify window (the anchor and drafts), 2..16;
            if isinstance(sw, int) and not isinstance(sw, bool) and 1 <= sw <= 16:   # 1: no drafting (the token loop)
                tune_keys += f" spec={sw}"
            sn = tune.get("spec_n_min")   # ... drafts it keeps whatever their confidence
            if isinstance(sn, int) and not isinstance(sn, bool) and 0 <= sn <= 15:
                tune_keys += f" spec_n_min={sn}"
        # hot draft scalars (the run config's Engine Settings, merged under the request's own values by
        # _with_hot): the native Qwen engine reads them per round and clamps them down-only to what it
        # loaded (INFO draft_swap=1); other engines skip the unknown keys.
        draft_keys = ""
        dc = sampling.get("draft_conf")
        if isinstance(dc, (int, float)) and not isinstance(dc, bool) and 0.0 <= float(dc) <= 1.0:
            draft_keys += f" draft_conf={float(dc)!r}"
        md = sampling.get("mtp_drafts")   # drafts an MTP round offers (0 = off: --mtp-max-t 1)
        if isinstance(md, int) and not isinstance(md, bool) and 0 <= md <= 15:
            draft_keys += f" mtp_drafts={md}"
        dd = sampling.get("dflash_drafts")   # the cap of drafts a DFlash2 round offers (1..7)
        if isinstance(dd, int) and not isinstance(dd, bool) and 1 <= dd <= 7:
            draft_keys += f" dflash_drafts={dd}"
        if isinstance(sampling.get("prompt_lookup"), bool):
            draft_keys += f" prompt_lookup={1 if sampling['prompt_lookup'] else 0}"
        bias = sampling.get("logit_bias")      # {id: bias}, checked by the handler (logit_bias_of)
        bias_key = (" logit_bias=" + ",".join(f"{int(i)}:{float(b):g}" for i, b in sorted(bias.items()))
                    if isinstance(bias, dict) and bias else "")
        penalty_keys = StrataEngine.penalty_keys(sampling)
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0:
            # temperature 0 is greedy: the engine reads temperature=0 as that whatever else the line says, and no other
            # sampler key goes (with only a config's top_p the engine took its sampled path: not deterministic) - but
            # the penalties do: they change the logits greedy picks from (#273: a greedy answer's loops)
            return (" temperature=0" + penalty_keys + think + tune_keys + draft_keys + StrataEngine.projection_key(sampling) +
                    bias_key + StrataEngine.restore_keys(sampling) + StrataEngine.logprob_key(sampling) +
                    StrataEngine.keep_key(sampling) + StrataEngine.minreuse_key(sampling))
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            # the engine's sampled path keeps at most 64 candidates: 0 ("off") and wider lists get all 64
            keys += f" top_k={tk if 1 <= tk <= 64 else 64}"
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        keys += penalty_keys
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        keys += think + tune_keys + draft_keys
        return (keys + StrataEngine.projection_key(sampling) + bias_key + StrataEngine.restore_keys(sampling) +
                StrataEngine.logprob_key(sampling) + StrataEngine.keep_key(sampling) +
                StrataEngine.minreuse_key(sampling))

    @staticmethod
    def penalty_keys(sampling: dict) -> str:
        """The repetition / frequency / presence penalties (llama.cpp's repeat_penalty and repeat_last_n are read as
        repetition_penalty and penalty_last_n): only the ones that change something, and their window with them.  ""
        when none does - the GEN line is then the one it was without them.  The window as llama.cpp's: none given = the
        last 64 tokens, 0 = no penalties, -1 = the whole context - the engines count at most PENALTY_WINDOW_MAX."""
        keys = ""
        pln = sampling.get("penalty_last_n")
        if isinstance(pln, int) and not isinstance(pln, bool) and pln == 0:
            return keys
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            elif pln == -1 and not isinstance(pln, bool):
                keys += f" penalty_last_n={PENALTY_WINDOW_MAX}"
            else:
                keys += " penalty_last_n=64"
        return keys

    @staticmethod
    def restore_keys(sampling: dict) -> str:
        """`marks=<pos>,...`, `tail=<pos>` and `shared=<pos>`: the DeepSeek engine's restore points for this prompt
        (Service.run puts them in `_restore` with MNTQ_DS4_RESTORE_POINTS; no other engine gets them).  "" without: the
        line as before."""
        pts = sampling.get("_restore")
        if not isinstance(pts, dict):
            return ""

        def pos(v):
            return isinstance(v, int) and not isinstance(v, bool) and v > 0
        marks = [p for p in pts.get("marks") or () if pos(p)]
        tail, shared = pts.get("tail"), pts.get("shared")
        return ((" marks=" + ",".join(str(p) for p in marks) if marks else "") +
                (f" tail={tail}" if pos(tail) else "") + (f" shared={shared}" if pos(shared) else ""))

    @staticmethod
    def logprob_key(sampling: dict) -> str:
        """`logprobs=<n>`: an LP line after each of the request's T lines, n alternatives in each (OpenAI's logprobs /
        top_logprobs, checked by the handler: logprobs_of).  "" when the request does not ask: the line as before."""
        n = logprobs_asked(sampling)
        return f" logprobs={n}" if n is not None else ""

    @staticmethod
    def projection_key(sampling: dict) -> str:
        """`cvec=0|1`: the experimental-speed-projection control vector for this request, when the engine was
        started with one (--control-vector-scaled; an engine without one ignores the key).  Absent = on."""
        on = sampling.get("experimental_speed_projection")
        return f" cvec={int(on)}" if isinstance(on, bool) else ""

    @staticmethod
    def keep_key(sampling: dict) -> str:
        """`keep=<hash>,...`: the seam checkpoint hashes of paused sessions (sessioncache.keep_hashes,
        stamped by run() as `_keep`), which the engines' checkpoint eviction spares while they remain
        valid. "" when none; engines that do not implement it skip the key. The count is capped here
        as well as in the ledger, so a long list never rides every GEN line."""
        hs = sampling.get("_keep") if isinstance(sampling, dict) else None
        if not isinstance(hs, (list, tuple)) or not hs:
            return ""
        vals = [str(int(h)) for h in hs[:24]
                if isinstance(h, int) and not isinstance(h, bool) and 0 <= int(h) <= 0xFFFFFFFFFFFFFFFF]
        return " keep=" + ",".join(vals) if vals else ""

    @staticmethod
    def minreuse_key(sampling: dict) -> str:
        """`minreuse=<n>`: checkpoint mounts shorter than n tokens are not restored (run() stamps the
        decision from the reuse prediction and queue pressure, sessioncache.min_reuse_tokens).
        "" when absent/0; engines that do not implement it skip the key."""
        n = sampling.get("_minreuse") if isinstance(sampling, dict) else None
        return f" minreuse={int(n)}" if isinstance(n, int) and not isinstance(n, bool) and n > 0 else ""

    @staticmethod
    def open_key(sampling: dict) -> str:
        """`open=<n>`: how many tokens at the END of the prompt the template's generation prompt wrote (Service.prepare
        computes it).  The client re-sends the conversation next turn but not those tokens, so its prompt breaks off
        exactly `n` tokens before the end; the engine checkpoints its state there and the next request rewinds to that
        seam and reads only its own tail - the reuse llama.cpp's prompt cache gets, for a state (a GDN recurrence)
        that cannot be truncated.  "" when the request has none (a template that writes nothing there)."""
        n = sampling.get("_open")
        return f" open={int(n)}" if isinstance(n, int) and not isinstance(n, bool) and n > 0 else ""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if self.multi:
            yield from self._generate_multi(ids, max_new, sampling, cancel, embeddings)
            return
        self.progress = None
        self.prefill_tok_s_mean = None
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        head = f"GENI {int(max_new)}{self.sampling_keys(self._with_hot(sampling) or {})}{self.open_key(sampling or {})} {embeddings}" \
            if embeddings else f"GEN {int(max_new)}{self.sampling_keys(self._with_hot(sampling) or {})}{self.open_key(sampling or {})}"
        try:
            self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            self.proc.stdin.flush()
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        heard, stall = time.monotonic(), {}               # the last line's time; the stall watchdog's samples
        # logprobs: a token is held until its LP line, which the engine writes right after its T line (an engine that
        # writes none for it: the token goes on at the next other line, without them)
        want_lp, lp_wait = logprobs_asked(sampling) is not None, None
        # strata-relic v0.3.0 / upstream #10915 (MIT/VitalyAnkh): after a token, drain already-queued
        # "T " burst lines with get_nowait() instead of a timed get per token (speculative bursts
        # arrive several at a time); a non-"T " line is carried into the outer loop untouched.
        _no_line = object()
        carry = _no_line
        try:
            while True:
                if carry is not _no_line:
                    line, carry = carry, _no_line
                else:
                    try:
                        line = self.lines.get(timeout=10)
                    except queue.Empty:
                        if lp_wait is not None:
                            t, lp_wait = lp_wait, None
                            yield t
                        if cancel.is_set():
                            return
                        if ENGINE_STALL_S > 0:
                            why = self._stall_check(heard, stall)
                            if why:
                                done = True                   # no STOP and no drain: nothing is listening
                                self._end(why)
                                raise EngineDied(why)
                        yield None
                        continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if lp_wait is not None and not line.startswith("LP "):
                    t, lp_wait = lp_wait, None
                    yield t
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if want_lp:
                        lp_wait = LpToken(int(line[2:]))
                    else:
                        yield int(line[2:])
                        if isinstance(self.lines, queue.Queue):   # #10915 burst drain (logprobs keep the path above)
                            while True:
                                try:
                                    nxt = self.lines.get_nowait()
                                except queue.Empty:
                                    break
                                if nxt is not None and nxt.startswith("T "):
                                    if cancel.is_set():
                                        return
                                    yield int(nxt[2:])
                                    continue
                                carry = nxt
                                break
                elif line.startswith("LP "):
                    if lp_wait is not None:
                        t, lp_wait = lp_attach(lp_wait, line.split()[1:]), None
                        yield t
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        # (read, total, reuse, ms): prompt progress, one per chunk: also a heartbeat (the
                        # lines reset the 10 s wait, so without this a long prompt would send no keep-alives at all).
                        # `reuse` (engines that print the field): what the conversation cache already held,
                        # `ms` the prompt read's own clock - both go to the stream's prompt_progress
                        self.progress = (int(f[1]), int(f[2]),
                                         int(f[5]) if len(f) >= 6 and f[5].isdigit() else 0,
                                         float(f[3]) if len(f) >= 4 else 0.0)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("STAT "):
                    self._parse_stat(line)
                elif line.startswith("NOTE "):                # what happens to the kept conversations
                    print("[mntq] " + line[5:].strip(), flush=True)
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._done_after_err()        # (mntq-ds4 / mntq-mm3 end the request with a DONE after it)
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                if self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                # Not bounded like the multi one: one conversation shares one line queue, so going on before this
                # request's DONE handed its lines (T ... DONE) to the next request, and every request after it read
                # the one before's answer (a request cancelled 70 s into a long prompt: the engine looks
                # at STOP between the prompt's chunks, and a 32K chunk deep in a long context takes over a minute).
                # The engine is busy with it either way, so the drain waits; only a stuck engine (the stall watchdog,
                # STRATA_ENGINE_STALL_S) ends it.  DRAIN_S is when it says so.
                t0 = heard = time.monotonic()
                said, stall = False, {}
                while True:
                    try:
                        line, quiet = self.lines.get(timeout=5), False
                    except queue.Empty:
                        line, quiet = None, True
                    # (looked at on every line too: a prompt's progress lines go on while its chunk is read)
                    if not said and time.monotonic() - t0 >= DRAIN_S:
                        said = True
                        print(f"[mntq] stopped, and the engine has not said the request ended after {DRAIN_S:.0f} s "
                              "(STRATA_DRAIN_S) - it is still working on it (a long prompt is stopped between its "
                              "chunks); waiting for it", flush=True)
                    if quiet:
                        why = self._stall_check(heard, stall) if ENGINE_STALL_S > 0 else None
                        if why:
                            self._end(why)
                            break
                        continue
                    heard = time.monotonic()
                    stall.clear()
                    if line is None:
                        self.lines.put(None)                # (the engine is gone: the next reader hears it too)
                        break
                    if line.startswith("STAT "):
                        self._parse_stat(line)   # the final snapshot can follow EOS or the consumer's last token
                        continue
                    if line.startswith("ERR"):
                        self._done_after_err()
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        if said:
                            print(f"[mntq] the stopped request ended after {heard - t0:.0f} s", flush=True)
                        break

    # How long, after an ERR, the reader waits for the DONE that may follow it: mntq-ds4 and mntq-mm3 print one right
    # after (in the same flush), the GLM engine none for most errors - so a short wait, not DRAIN_S.
    ERR_DONE_S = 0.5

    def _done_after_err(self):
        """After an ERR (single stream): take the DONE the engine may print after it, so the next request does not read
        that stale DONE as its own end (it returned an empty answer).  STAT / NOTE lines meanwhile are handled; the
        wait ends at another line, at the engine's end or after ERR_DONE_S."""
        end = time.monotonic() + self.ERR_DONE_S
        while True:
            try:
                line = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                return
            if line is None:
                self.lines.put(None)
                return
            if line.startswith("DONE"):
                return
            if line.startswith("STAT "):
                self._parse_stat(line)
            elif line.startswith("NOTE "):
                print("[mntq] " + line[5:].strip(), flush=True)
            else:
                return                                  # (not this request's end: dropped, as before)

    def command(self, line: str, expect: str, timeout: float = 60.0) -> str:
        """One control line between requests (the GLM engine's VLEND / VRECLAIM) -> its answer line; ValueError on
        the engine's ERR or no answer.  The caller holds the service's FIFO, so no request is reading the lines."""
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        end = time.time() + timeout
        while True:
            try:
                got = self.lines.get(timeout=max(0.1, end - time.time()))
            except queue.Empty:
                raise ValueError(f"the engine did not answer {line.split()[0]}") from None
            if got is None:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
            if got.startswith(expect):
                return got.strip()
            if got.startswith("ERR"):
                raise ValueError(got[4:].strip())

    def wrap(self):
        """The server is stopping: a request still thinking closes its reasoning at the next token and answers."""
        try:
            self.proc.stdin.write("WRAP\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def _generate_multi(self, ids, max_new, sampling, cancel, embeddings=None):
        """generate() on an engine that runs several conversations: this request's GEN carries rid=<id>, its lines come
        back through its own queue (_route), and STOP <id> ends it alone."""
        rid = next(self._rids)
        q: queue.Queue = queue.Queue()
        with self._routes_lock:
            self._routes[rid] = q
        self._tls.rid = rid
        self.progress = None
        self.prefill_tok_s_mean = None
        keys = self.sampling_keys(self._with_hot(sampling) or {}) + self.open_key(sampling or {}) + f" rid={rid}"
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        done = False
        try:
            try:
                self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
                self.proc.stdin.flush()
            except OSError:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            heard, stall = time.monotonic(), {}
            # how long a wait before the checks (the engine-wide stall watchdog, this request's own quiet): 10 s, or
            # less when STRATA_REQUEST_QUIET_S is set low (so a test - or a tuned server - sees it in its own time)
            poll_s = 10.0 if REQUEST_QUIET_S <= 0 else min(10.0, max(0.2, REQUEST_QUIET_S / 2))
            want_lp, lp_wait = logprobs_asked(sampling) is not None, None   # (as generate(): a token waits for its LP)
            _no_line = object()   # #10915 burst drain (as generate())
            carry = _no_line
            while True:
                if carry is not _no_line:
                    line, carry = carry, _no_line
                else:
                    try:
                        line = q.get(timeout=poll_s)
                    except queue.Empty:
                        if lp_wait is not None:
                            t, lp_wait = lp_wait, None
                            yield t
                        if cancel.is_set():
                            return
                        if ENGINE_STALL_S > 0:
                            why = self._stall_check(heard, stall)
                            if why:
                                done = True
                                self._end(why)
                                raise EngineDied(why)
                        quiet = time.monotonic() - heard
                        if REQUEST_QUIET_S > 0 and quiet >= REQUEST_QUIET_S:
                            # The engine is alive (the other requests' lines reach them), so silence for this rid is this
                            # request's loss: end it here rather than hold the FIFO place for a line that is not coming.
                            print(f"[mntq] request {rid}: the engine has said nothing of it for {quiet:.0f} s - stopping it "
                                  f"and giving its place in the queue back (STRATA_REQUEST_QUIET_S={REQUEST_QUIET_S:.0f})",
                                  flush=True)
                            try:
                                self.proc.stdin.write(f"STOP {rid}\n")
                                self.proc.stdin.flush()
                            except OSError:
                                pass
                            done = True                        # nothing of its own to drain: later lines are dropped
                            raise ValueError(f"the engine never answered this request ({quiet:.0f} s without a line of "
                                             "its own); it was stopped")
                        yield None
                        continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                f = line.split()
                if lp_wait is not None and not line.startswith("LP "):
                    t, lp_wait = lp_wait, None
                    yield t
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if want_lp:
                        lp_wait = LpToken(int(f[2]))
                    else:
                        yield int(f[2])
                        if isinstance(q, queue.Queue):   # #10915 burst drain (as generate())
                            while True:
                                try:
                                    nxt = q.get_nowait()
                                except queue.Empty:
                                    break
                                nf = nxt.split() if nxt is not None else []
                                tok = None
                                if len(nf) >= 3 and nf[0] == "T":
                                    try:
                                        tok = int(nf[2])
                                    except ValueError:
                                        tok = None
                                if tok is None:
                                    carry = nxt
                                    break
                                if cancel.is_set():
                                    return
                                yield tok
                elif line.startswith("LP "):
                    if lp_wait is not None:
                        t, lp_wait = lp_attach(lp_wait, f[2:]), None
                        yield t
                elif line.startswith("PP "):
                    if len(f) >= 4 and f[2].isdigit() and f[3].isdigit():
                        self.progress = (int(f[2]), int(f[3]),
                                         int(f[6]) if len(f) >= 7 and f[6].isdigit() else 0,
                                         float(f[4]) if len(f) >= 5 else 0.0)
                        self.prefill_tok_s_mean = float(f[5]) if len(f) >= 6 else None
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("DONE "):
                    self._parse_done("DONE " + line.split(None, 2)[2])
                    done = True
                    return
                elif line.startswith("ERR "):
                    done = True
                    raise ValueError(line.split(None, 2)[2].strip() if len(f) > 2 else "engine error")
        finally:
            if not done:                                  # the consumer stopped early: stop this request, drain it
                try:
                    self.proc.stdin.write(f"STOP {rid}\n")
                    self.proc.stdin.flush()
                except OSError:
                    pass
                # The drain is bounded: an engine that does not honour the STOP (or whose DONE for this rid was
                # already dropped) left this loop waiting for a line that never came, holding the request's place in
                # the FIFO for ever.  Past DRAIN_S: say so, drop the route, and let the next request run.
                end = time.monotonic() + DRAIN_S
                while True:
                    try:
                        line = q.get(timeout=max(0.05, end - time.monotonic()))
                    except queue.Empty:
                        print(f"[mntq] request {rid}: stopped, and the engine did not say it had ended within "
                              f"{DRAIN_S:.0f} s (STRATA_DRAIN_S) - going on; the engine may still be writing it",
                              flush=True)
                        break
                    if line is None or line.startswith("ERR "):
                        break
                    if line.startswith("DONE "):
                        self._parse_done("DONE " + line.split(None, 2)[2])
                        break
            with self._routes_lock:
                if self._routes.get(rid) is q:                # (a restarted engine's table may hold another one)
                    del self._routes[rid]
            self._tls.rid = None

    def pause(self, keep: bool = False):
        """End the request in flight at its next step and keep the conversation's state with what it wrote (the
        fair slices: prompt + written tokens then continues with one token to read).  The tokens it still writes
        before its DONE come as usual.  keep (a request's first slice): the engine first sets its prompt's state
        aside for the chat's next turn, whose history does not repeat the answer as written (no reasoning)."""
        rid = getattr(getattr(self, "_tls", None), "rid", None) if self.multi else None
        try:
            if rid is not None:
                self.proc.stdin.write(f"PAUSE {rid}{' keep' if keep else ''}\n")
            else:
                self.proc.stdin.write("PAUSE keep\n" if keep else "PAUSE\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def stop(self):
        """End the request in flight at its next step (its answer is cut there)."""
        if self.can_stop:
            try:
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def close(self):
        """QUIT, then wait for the engine to end: with kept conversations (STRATA_GLM_SLOT_KEEP) it first writes the
        one it holds, so it gets STRATA_ENGINE_QUIT_S seconds (50; llama-swap's unloadTimeout should exceed it)."""
        wait = float(os.environ.get("STRATA_ENGINE_QUIT_S", "50") or 50)
        try:
            if self.can_stop:                           # a request in flight ends at its next step first: QUIT
                self.proc.stdin.write("STOP\n")         # alone lets it run to max_tokens before the engine ends
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            end = time.monotonic() + wait
            src = getattr(self, "lines", None)          # after start-up the pump thread owns stdout: read its queue
            while self.proc.poll() is None and time.monotonic() < end:
                if src is not None:
                    try:
                        line = src.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
                    except queue.Empty:
                        continue
                else:
                    line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith("NOTE "):
                    print("[mntq] " + line[5:].strip(), flush=True)
            self.proc.wait(timeout=max(0.1, end - time.monotonic()))
        except Exception:
            print(f"[mntq] the engine did not end within {wait:.0f} s: stopped", flush=True)
            self.proc.kill()
        # The driver keeps the dead engine's VRAM for a few seconds after the process is gone.  A switch starts the
        # next model's engine immediately, and one that measures the free cards before that memory is back sizes its
        # expert pool from what is left (or fails) - the memory bug a model switch used to show.  Wait for the GPUs
        # to drop this pid before the server process ends and mntq.py starts the next one.
        pid = getattr(self.proc, "pid", None)
        if pid is not None:
            try:
                wait_gpu_release(pid)
            except Exception:
                pass


class Vision:
    """The resident image encoder: `mntq-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    and `VID <video> <out>` lines and writes each picture's embeddings (a video: one record per frame); results
    are cached by the source's hash, so a conversation that sends the same picture again (every turn, with most
    clients) encodes it once.

    On demand (start=False, `lend`/`reclaim` set - the GLM engine's VLEND / VRECLAIM): no process until a picture
    needs encoding; the engine first empties the tail of its expert cache on the first GPU and frees it, the encoder
    starts in that memory, and once the request's pictures are encoded (`active()`) it ends and the engine takes the
    memory back.  The decode keeps the whole cache between pictures (~18% faster on Mercury than with the encoder
    resident), for a second or two of start-up per request with new pictures."""

    @staticmethod
    def _cpu_threads() -> int:
        """Physical cores for CPU encoding (mtmd's default thread count is well below the plateau on this
        class of machine: measured 4.6s default vs 2.9s at physical cores). Logical threads fare no
        better beyond the physical count, so they are not used."""
        try:
            import psutil
            n = psutil.cpu_count(logical=False)
        except Exception:   # noqa: BLE001 - no psutil: fall back to logical (the plateau is wide)
            n = None
        return max(1, n or os.cpu_count() or 4)

    @staticmethod
    def _stub_model(exe_dir, model, mmproj):
        """The metadata-only vision stub for this config's text model, when that file is one the encoder
        cannot/need not read whole: a split shard (llama's loader wants split.* in every part; the
        strata-ple part 2 has none), a ple sidecar, or a missing file. The encoder loads its text model
        vocab-only - architecture, embedding width and tokenizer - which the stub carries (tools/
        make_vision_stub.py). A stub beside the exe is used as-is; otherwise one is generated on demand
        into vision-stubs/ next to the exe and cached there (tools.make_vision_stub.ensure_vision_stub).
        Used only when the stub describes the same trunk (embedding length) and the projector fits it;
        else None (the config's model stands)."""
        meta = gguf_metadata(Path(model)) if model and Path(model).is_file() else {}
        split = bool(meta.get("split.count")) or meta.get("general.architecture") == "strata-ple"
        if meta and not split:
            return None
        exe_dir = Path(exe_dir)
        cands = [exe_dir / "qwen4-35b-vision-stub.gguf"]
        try:
            from make_vision_stub import ensure_vision_stub
            gen = ensure_vision_stub(model, exe_dir / "vision-stubs", mmproj)
            if gen is not None:
                cands.append(Path(gen))
        except Exception:   # noqa: BLE001 - no generator importable here: the beside-exe stub still counts
            pass

        def embd(m):
            return next((int(v) for k, v in m.items() if k.endswith(".embedding_length") and int(v or 0)), 0)
        seen = set()
        for stub in cands:
            if stub in seen or not stub.is_file():
                continue
            seen.add(stub)
            try:
                validate_mmproj_compat(mmproj, stub)
            except Exception:   # noqa: BLE001 - a stub this projector does not fit is not this model's stub
                continue
            if embd(meta) and embd(meta) != embd(gguf_metadata(stub)):
                continue
            return stub
        return None

    def __init__(self, cfg: dict, log=None, env: dict | None = None, start: bool = True):
        model = cfg["model"]
        stub = self._stub_model(Path(cfg["exe"]).parent, model, cfg["mmproj"])
        if stub is not None:
            if Path(model) != stub:
                print(f"[mntq] images: vision.model = {stub} (metadata stub for the split/ple text model)", flush=True)
            model = str(stub)
        elif "vision-stub" in Path(model).name:
            print(f"[mntq] images: vision.model = {model}", flush=True)
        args = [cfg["exe"], "--mmproj", cfg["mmproj"], "--model", model]
        if cfg.get("gpu"):
            args.append("--gpu")
            if cfg.get("threads"):
                args += ["--threads", str(cfg["threads"])]
            if cfg.get("max_tokens"):
                args += ["--max-tokens", str(cfg["max_tokens"])]
        else:
            # CPU encoder: physical-core threads (the config may still name its own), and a token cap so an
            # oversized picture does not cost seconds of redundant patches on the CPU. 512 tokens is about
            # a 640px image: large text stays readable, small UI text is the trade. GPU mode is unchanged.
            args += ["--threads", str(cfg.get("threads") or self._cpu_threads())]
            args += ["--max-tokens", str(cfg.get("max_tokens") or 512)]
        if cfg.get("no_flash_attn"):   # GLM-5.3's encoder on a GPU: full-precision attention (cosine 0.9997 vs 0.999)
            args.append("--no-flash-attn")
        self.args, self.log, self.env = args, log, env
        self.dir = Path(tempfile.mkdtemp(prefix="mntq-vision-"))
        self.proc = None
        self.lend = self.reclaim = None   # on demand: callables (the engine's VLEND / VRECLAIM), wired by main()
        self.owed = False                 # the engine's memory is not back yet (a reclaim that kept failing)
        self.lock = threading.RLock()
        self.cache: dict[str, tuple[Path, int]] = {}
        if start:
            self._start()

    def _start(self):
        if self.lend is not None:
            self.settle()
            self.lend()
        try:
            self.proc = subprocess.Popen(self.args + (["--no-warmup"] if self.lend is not None else []),
                                         stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log or subprocess.DEVNULL, text=True, encoding="utf-8",
                                         bufsize=1, env=self.env)
            line = self._readline(120.0)
            if not line.startswith("READY"):
                raise RuntimeError("the vision encoder did not start: " + line.strip())
        except Exception:
            self._stop()
            raise

    def _readline(self, timeout: float) -> str:
        """The child's first stdout line, or a RuntimeError once `timeout` s pass: a hung encoder would
        otherwise block the load (and the whole request) on readline() forever."""
        box: dict[str, str] = {}

        def _read():
            try:
                box["line"] = self.proc.stdout.readline()
            except Exception:
                box["line"] = ""

        t = threading.Thread(target=_read, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            raise RuntimeError("the vision encoder did not start within %.0f s" % timeout)
        return box.get("line", "")

    def _stop(self):
        if self.proc is not None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()
                self.proc.wait()
            self.proc = None
        if self.reclaim is not None:
            self.owed = True
            for _ in range(40):          # the driver frees an ended process's memory within moments
                if self.settle():
                    return
                time.sleep(0.25)
            print("[mntq] the vision encoder's GPU memory is not back yet: prompts are read token by token until "
                  "it is", flush=True)

    def settle(self) -> bool:
        """The engine takes back the memory an earlier encode borrowed (true when nothing is owed)."""
        if not self.owed:
            return True
        try:
            self.reclaim()
            self.owed = False
        except ValueError:
            pass
        return not self.owed

    @contextlib.contextmanager
    def active(self):
        """The request's pictures are encoded inside: an on-demand encoder ends at the exit and the engine has its
        memory back before the request runs."""
        with self.lock:
            try:
                yield self
            finally:
                if self.lend is not None and self.proc is not None:
                    self._stop()

    @staticmethod
    def _assert_public_url(url: str) -> None:
        """Reject a URL whose host is not a public address. An image URL arrives in a request, so fetching it
        blindly would let a client reach loopback, a private LAN, or a link-local/metadata address
        (169.254.169.254) from the server - an SSRF into the host it runs on."""
        import ipaddress
        host = urlsplit(url).hostname
        if not host:
            raise ValueError("the image URL has no host")
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError as e:
            raise ValueError(f"the image host could not be resolved ({e})") from None
        for info in infos:
            if not ipaddress.ip_address(info[4][0]).is_global:
                raise ValueError("the image URL must point to a public address")

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            Vision._assert_public_url(source)

            class _GuardedRedirect(urllib.request.HTTPRedirectHandler):
                def redirect_request(self, req, fp, code, msg, headers, newurl):
                    Vision._assert_public_url(newurl)   # a public host must not redirect into the LAN
                    return super().redirect_request(req, fp, code, msg, headers, newurl)

            opener = urllib.request.build_opener(_GuardedRedirect)
            req = urllib.request.Request(source, headers={"User-Agent": "mntq"})
            with opener.open(req, timeout=60) as r:
                return r.read()
        path = source[7:] if source.startswith("file://") else source
        if path and os.path.isfile(path):
            return Path(path).read_bytes()
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats mntq-vision's decoder (stb_image) reads pass through; anything else is converted to PNG."""
        if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode(self, source: str) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens)."""
        data = self.normalize(self.load(source))
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            if self.proc is None:
                self._start()
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            img.write_bytes(data)
            self.proc.stdin.write(f"ENC {img} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            img.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            self.cache[key] = (out, int(line.split()[1]))
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    VIDEO_FPS = 4.0                                        # (llama.cpp's mtmd default: the frames a second it reads)

    @staticmethod
    def video_container(data: bytes) -> str | None:
        """The container a video's first bytes name - MP4 / MOV, WebM / MKV or AVI - else None.  Only those reach
        ffmpeg: anything else (a playlist is text) could make it open other files or URLs while it reads."""
        if data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            return "mp4"
        if data[:4] == b"\x1a\x45\xdf\xa3":
            return "webm"
        if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
            return "avi"
        return None

    @staticmethod
    def video_seconds(path: Path) -> float | None:
        """A video file's duration by ffprobe (files only - no other protocol), None when it does not say."""
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                                "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                               capture_output=True, text=True, timeout=30)
            return float(r.stdout.strip().splitlines()[0]) if r.returncode == 0 and r.stdout.strip() else None
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def encode_video(self, source: str) -> tuple[Path, list[int]]:
        """-> (embeddings file, the frames' token counts), one SVE1 record per frame."""
        import shutil
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise ValueError("videos need ffmpeg and ffprobe on this PC (Linux: sudo apt install ffmpeg; Windows: winget "
                             "install Gyan.FFmpeg; macOS: brew install ffmpeg), then restart Mantiq")
        data = self.load(source)
        if self.video_container(data) is None:
            raise ValueError("this video's format is not one Mantiq reads: send MP4, MOV, WebM, MKV or AVI")
        key = hashlib.sha256(data).hexdigest()[:32]
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            vid, out = self.dir / f"{key}.vid", self.dir / f"{key}.sve"
            vid.write_bytes(data)
            # a long video is many frames (every one an image's tokens): refused before it is decoded
            limit = max(1, int(os.environ.get("STRATA_VIDEO_MAX_FRAMES", "240") or 240))
            seconds = self.video_seconds(vid)
            if seconds is not None and seconds * self.VIDEO_FPS > limit:
                vid.unlink(missing_ok=True)
                raise ValueError(f"the video is {seconds:.0f} s long: {seconds * self.VIDEO_FPS:.0f} frames at "
                                 f"{self.VIDEO_FPS:g} a second, more than the {limit} Mantiq reads (MNTQ_VIDEO_MAX_FRAMES "
                                 f"sets it; every frame takes an image's share of the context)")
            if self.proc is None:
                self._start()
            self.proc.stdin.write(f"VID {vid} {out}\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline().strip()
            vid.unlink(missing_ok=True)
            if not line.startswith("OK"):
                raise ValueError("the video could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                     "the vision encoder stopped"))
            # the frames' token counts come from the record headers: int32 {magic, n_tokens, nx, ny, n_embd} each
            counts = []
            with open(out, "rb") as f:
                while hdr := f.read(20):
                    magic, n, _, _, n_embd = struct.unpack("<5i", hdr)
                    if magic != 0x31455653 or n_embd <= 0:
                        raise ValueError("not an SVE1 embeddings file")
                    counts.append(n)
                    f.seek(n * n_embd * 4, 1)
            self.cache[key] = (out, counts)
            if len(self.cache) > 64:                                   # oldest first
                old = next(iter(self.cache))
                self.cache.pop(old)[0].unlink(missing_ok=True)
            return self.cache[key]

    def close(self):
        if self.proc is None:
            return
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


def vision_footprint(vcfg: dict, env: dict, cache_file: Path, gpu: int) -> tuple[int, int] | None:
    """(image token cap, bytes) for the on-demand vision encoder on THIS machine's first GPU: measured once by
    `mntq-vision --measure` (before the model loads, so the GPU is otherwise idle) and cached per encoder file, cap
    and GPU.  A cap the config does not set is the largest of 4096 / 2048 / 1024 image tokens whose footprint stays
    within 15% of the card (a 32 GB card keeps 4096, an 8-12 GB card gets 1024).  None: no GPU to measure on, or
    no measurement (the encoder failed or printed no well-formed MEM line)."""
    try:
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if not isinstance(cache, dict):                     # a hand-edited or damaged file: measured again
        cache = {}
    st = Path(vcfg["mmproj"]).stat()
    caps = [int(vcfg["max_tokens"])] if vcfg.get("max_tokens") else [4096, 2048, 1024]
    for i, cap in enumerate(caps):
        key = f"{Path(vcfg['mmproj']).resolve()}|{st.st_size}|{int(st.st_mtime)}|gpu{gpu}|cap{cap}|" \
              f"fa{0 if vcfg.get('no_flash_attn') else 1}"
        m = cache.get(key)
        if not isinstance(m, dict) or not all(isinstance(m.get(k), int) and m[k] > 0 for k in ("bytes", "total")):
            m = None
        if m is None:
            args = [vcfg["exe"], "--mmproj", vcfg["mmproj"], "--model", vcfg["model"], "--gpu", "--max-tokens", str(cap),
                    "--measure"] + (["--no-flash-attn"] if vcfg.get("no_flash_attn") else [])
            print(f"[mntq] images: measuring the vision encoder on this GPU ({cap} image tokens) ...", flush=True)
            try:
                r = subprocess.run(args, capture_output=True, text=True, timeout=600, env=env)
                # only a measurement that ran to its end (an encoder whose warm-up failed exits 1 without one)
                f = next((l.split() for l in r.stdout.splitlines() if l.startswith("MEM ")), None) \
                    if r.returncode == 0 else None
            except (OSError, subprocess.TimeoutExpired):
                f = None
            if f is None or len(f) != 4 or not all(x.isdigit() for x in f[1:]) or int(f[3]) == 0:
                return None
            # its weights and work buffers, the context this process had (and whatever else used the card then -
            # the safe side), and 256 MB of slack
            m = cache[key] = {"bytes": int(f[1]) + int(f[2]) + (256 << 20), "total": int(f[3])}
            try:
                cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            except OSError:
                pass
        if len(caps) == 1 or m["bytes"] <= 0.15 * m["total"] or i == len(caps) - 1:
            return cap, int(m["bytes"])
    return None


trained_context = models.trained_context            # (the context a model was trained for: serve/models.py)
trained_context_ds4 = models.trained_context_ds4


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def _engine_creationflags() -> int:
    """Windows process creation flags for an engine child: BELOW_NORMAL_PRIORITY_CLASS, so the desktop, the
    browser and the harness terminal stay responsive while the engine saturates its (capped) threads."""
    return 0x00004000 if os.name == "nt" else 0


def clamp_engine_threads(args) -> list[str]:
    """Windows: cap the engine's CPU threads (-t/--threads) at logical CPUs - 2, reserving cores for the OS
    and the harness.  A config's smaller value stands; an unreadable one is left as sent."""
    out = list(args or [])
    if os.name != "nt":
        return out
    cap = max(1, (os.cpu_count() or 2) - 2)
    i = 0
    while i < len(out):
        if out[i] in ("-t", "--threads") and i + 1 < len(out):
            try:
                out[i + 1] = str(min(int(out[i + 1]), cap))
            except (TypeError, ValueError):
                pass
            i += 2
            continue
        i += 1
    return out


VRAM_RESERVE_FLOOR_MB = 500        # Windows: VRAM kept free of the expert pool for WDDM/the desktop (lowered from
                                   # 1536: heavy quants on 8GB cards sized the auto expert cache to 0 slots and
                                   # refused --spec; the engine's own post-cache accounting still guards the rest)


def _raise_vram_reserve(args, floor_mb=None) -> list[str]:
    """Windows: raise an engine reserve flag already present (--vram-reserve-mib / --reserve-mib) to at least
    the floor (VRAM_RESERVE_FLOOR_MB, or tier_alloc.MIN_RESERVE_MIB in manual tiering), so the pool never
    pushes allocation into slow PCIe shared-memory fallback and stalls dwm.  A flag the config does not
    carry is not invented (engines differ in what they accept)."""
    floor = VRAM_RESERVE_FLOOR_MB if floor_mb is None else floor_mb
    out = list(args or [])
    if os.name != "nt":
        return out
    for flag in ("--vram-reserve-mib", "--reserve-mib"):
        if flag in out:
            i = out.index(flag)
            if i + 1 < len(out):
                try:
                    value = int(out[i + 1])
                except (TypeError, ValueError):
                    value = 0
                if value < floor:
                    out[i + 1] = str(floor)
            break
    return out


def manual_launch(cfg: dict):
    """(args to set, env to set) for a config's manual tiering, recomputed against this machine now -
    so a calibrated reserve/expert-cache/RAM cap in the config can never override the user's targets
    at launch either.  ({}, {}) outside manual mode."""
    if not tier_alloc.is_manual(cfg):
        return {}, {}
    picked = [g for g in models.machine_gpus(str(cfg.get("backend") or "cuda"))
              if g.get("index") in set(gpu_list(cfg))]
    vram_total = sum(g["vram_gb"] for g in picked if g.get("vram_gb")) or None
    clamped = tier_alloc.clamped_for_cfg(cfg, vram_total, tier_alloc.ram_total_gb())
    set_args, set_env, _drop = tier_alloc.manual_flags(models.family(cfg), clamped)
    return set_args, set_env


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments: the config's, and with several GPUs the layer split across them ("layer_split" in the
    config: "auto" by default, or the first layer of each later GPU's share, e.g. "18" or "16,32")."""
    args = list(cfg["args"])
    if len(gpu_list(cfg)) > 1 and "--layer-split" not in args:
        args += ["--layer-split", str(cfg.get("layer_split") or "auto")]
    set_args, _set_env = manual_launch(cfg)
    for name, value in set_args.items():
        args = models.set_flag(args, name, value)
    floor = tier_alloc.MIN_RESERVE_MIB if tier_alloc.is_manual(cfg) else VRAM_RESERVE_FLOOR_MB
    return clamp_engine_threads(_raise_vram_reserve(args, floor))


def child_env(cfg: dict) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    elif gpu_list(cfg) and cfg.get("backend") not in ("metal", "cpu", "vulkan"):   # issue #51: the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    # engine settings the config carries (AMD: the GEMM tuning table), under BOTH names: env_in left the config with the
    # older STRATA_ one, and some of the engines' settings are read by their MNTQ_ name alone (issue #686)
    mntq_names.export_env(env, cfg.get("env"))
    _set_args, set_env = manual_launch(cfg)   # (manual tiering's env, recomputed: it wins over the config's copies)
    for k, v in set_env.items():
        env[k] = v
        for alias in mntq_names.both_names(k):
            env[alias] = v
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}         # (its <|im_end|>: the engine's own end of a turn, as the packs' eos is theirs)

    def encode(self, text, parse_special=False, plain=()):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if parse_special and text.startswith(s, i) and not any(a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ llama lane
class LlamaServerEngine:
    """A bundled `llama-server` as Mantiq's engine, so a model the ggml CPU engine does not implement (Qwen4's
    `qwen4exp`) still runs behind Mantiq's dashboard, API, templates and sampling.

    llama-server streams `/completion` chunks that carry the raw generated ids (`return_tokens`) and a final chunk
    with its timings - the same token-id contract `Service` uses with `StrataEngine`.  The server process is kept
    resident on a private port; Mantiq's own HTTP server stays on the user's port and is the only one clients see.
    """

    gpu_busy = None
    multi = 0

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None):
        self.spawn = (str(exe), [str(a) for a in args], cwd, log, env)
        self.log_path = log
        self.log = None
        self.proc = None
        self.ended = False
        self.max_context = 0
        self.info = {}
        self.vram = []
        self.last = {}
        self.load_s = 0.0
        self.load_progress = new_load_progress("Starting llama-server…")   # (the dashboard's load bar)
        self.progress = None
        self.prefill_tok_s_mean = None
        self._port = 0
        self._lock = threading.Lock()
        self.model_path = (models.flag(self.spawn[1], "-m") or models.flag(self.spawn[1], "--model") or "")
        try:
            self._start()
        except Exception:
            self.load_progress.update(state="failed", label="llama-server did not start", ended=time.time())
            raise

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    @staticmethod
    def _private_args(args: list[str]) -> list[str]:
        """The config's llama-server arguments without the ones Mantiq owns (its public host/port)."""
        out, i = [], 0
        while i < len(args):
            if args[i] in ("--host", "--port", "--parallel", "-np", "--parallel-slots"):
                i += 2
                continue
            out.append(args[i])
            i += 1
        return out

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _get(self, path: str, timeout: float = 10.0):
        with urllib.request.urlopen(self.base + path, timeout=timeout) as r:
            return json.loads(r.read())

    def _start(self):
        self.load_progress.update(stage="weights", label="Loading the model")
        exe, args, cwd, log, env = self.spawn
        self._port = self._free_port()
        cmd = [exe, *self._private_args(args), "--host", "127.0.0.1", "--port", str(self._port),
               "--parallel", "1", "--no-webui"]
        if log:
            self.log = open(log, "a", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=self.log or subprocess.DEVNULL,
                                     stderr=subprocess.STDOUT, creationflags=_engine_creationflags())
        self.ended = False
        t0 = time.time()
        props = None
        total_b = load_total_bytes(args)               # (the bar's megabytes, as in the native lane)
        if total_b:
            self.load_progress["mb_total"] = total_b // (1024 * 1024)
            self.load_progress["_mb_accurate"] = True   # (its stage stays "weights" throughout: no cap)
        base_rss = base_read = base_priv = None
        try:
            import psutil as _psutil
        except Exception:  # noqa: BLE001 - no psutil: stage shares only
            _psutil = None
        while time.time() - t0 < 900:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited before it was ready (see {log or 'its output'})")
            if _psutil is not None and total_b:
                try:
                    proc = _psutil.Process(self.proc.pid)
                    rss = proc.memory_info().rss
                    try:
                        read_b = proc.io_counters().read_bytes
                    except Exception:  # noqa: BLE001 - memory growth only
                        read_b = None
                    priv = _proc_priv(_psutil, proc)
                    if base_rss is None:
                        base_rss, base_read, base_priv = rss, read_b, priv
                    else:
                        _mb_set(self.load_progress, _mb_delta(rss - base_rss,
                                        None if read_b is None or base_read is None else read_b - base_read,
                                        None if priv is None or base_priv is None else priv - base_priv))
                except Exception:  # noqa: BLE001 - the last reading stands
                    pass
            try:
                props = self._get("/props", timeout=5)
                break
            except Exception:
                time.sleep(0.5)
        if props is None:
            raise RuntimeError("llama-server did not become ready")
        settings = props.get("default_generation_settings") or {}
        self.max_context = int(settings.get("n_ctx") or props.get("n_ctx") or 0)
        if self.max_context <= 0:
            raise RuntimeError("llama-server did not report a context size")
        self.info = {"engine": str(props.get("build_info") or "llama-server"), "context": self.max_context,
                     "logit_bias": 1}
        self.load_s = round(time.time() - t0, 1)
        self.load_progress.update(state="done", stage="done", label="Ready", ended=time.time())
        if not self.model_path:
            self.model_path = str(props.get("model_path") or "")

    @staticmethod
    def _sampling(sampling: dict | None, max_new: int) -> dict:
        s = sampling or {}
        body = {"prompt": [], "n_predict": int(max_new), "stream": True, "return_tokens": True,
                "return_progress": True, "cache_prompt": True}
        # KV-shift salvage (the engine's --kv-shift; here executed by llama.cpp itself as cache-reuse): when a
        # harness prompt diverges early (a timestamp, a file tree) but a long block after it is unchanged,
        # llama-server shifts that block's KV by RoPE instead of re-reading it.  Eligibility is upstream's:
        # pure-attention models shift, hybrid/recurrent ones reuse only from context checkpoints.  The native
        # engine applies its own stricter gate (--kv-shift auto|on|off); MNTQ_KV_SHIFT=off disables both lanes'
        # salvage, MNTQ_KV_SHIFT_MIN sets the smallest block worth shifting (default 64 tokens).
        if (os.environ.get("MNTQ_KV_SHIFT") or "auto").strip().lower() != "off":
            try:
                body["cache_reuse"] = max(0, int(os.environ.get("MNTQ_KV_SHIFT_MIN") or 64))
            except ValueError:
                body["cache_reuse"] = 64
        # no temperature in the merged sampling: leave llama-server's own default (its GGUF generation
        # config / built-in 0.8) in place, exactly as a direct llama-server start would - forcing greedy
        # here made the llama lane sample differently from llama.cpp on the same fields-off request
        if s.get("temperature") is not None:
            body["temperature"] = float(s["temperature"])
        for key in ("top_p", "top_k", "min_p", "seed", "presence_penalty", "frequency_penalty"):
            if s.get(key) is not None:
                body[key] = s[key]
        if s.get("repetition_penalty") is not None:
            body["repeat_penalty"] = s["repetition_penalty"]
        if s.get("penalty_last_n") is not None:
            body["repeat_last_n"] = s["penalty_last_n"]
        # the thinking budget, in llama-server's own terms (its reasoning-budget sampler forces the end
        # tag at the budget): without this the llama lane had no hard close at all, and a reasoning block
        # with no sentence boundary after the soft budget ran to max_new and finished as reasoning-only
        tb, te = s.get("_think_budget"), s.get("_think_end_text")
        if isinstance(tb, int) and tb > 0 and isinstance(te, str) and te:
            body["reasoning_budget_tokens"] = tb
            body["reasoning_budget_end_tags"] = [te]
            ts = s.get("_think_start_text")
            if isinstance(ts, str) and ts:
                body["reasoning_budget_start_tag"] = ts
        return body

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Token ids in, token ids out.  None is a heartbeat while llama-server reads a long prompt."""
        self.progress = None
        self.prefill_tok_s_mean = None
        body = self._sampling(sampling, max_new)
        body["prompt"] = [int(t) for t in ids]
        req = urllib.request.Request(self.base + "/completion", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        produced, t0, timings = 0, time.time(), None
        try:
            with urllib.request.urlopen(req, timeout=3600) as r:
                for raw in r:
                    if cancel.is_set():
                        return
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    prog = obj.get("prompt_progress")
                    if prog:
                        # llama-server's [total, cache, processed, ms] while it reads the prompt
                        if isinstance(prog, list) and len(prog) >= 3:
                            total, cached, done = (int(prog[0]), int(prog[1]), int(prog[2]))
                            ms = float(prog[3]) if len(prog) >= 4 else 0.0
                            self.progress = (done, total, cached, ms)
                            self.prefill_tok_s_mean = (done - cached) / (ms / 1000.0) if ms > 0 else None
                        yield None
                        continue
                    for t in obj.get("tokens") or []:
                        if cancel.is_set():
                            return
                        produced += 1
                        yield int(t)
                    if obj.get("stop"):
                        timings = obj.get("timings") or {}
                        break
        except Exception as e:  # noqa: BLE001 - an external process and its socket
            if cancel.is_set():
                return
            raise EngineDied(f"llama-server stopped answering: {e}") from None
        finally:
            t = timings or {}
            self.last = {
                "generated": int(t.get("predicted_n") or produced),
                "decode_ms": float(t.get("predicted_ms") or (time.time() - t0) * 1000.0),
                "prompt_ms": float(t.get("prompt_ms") or 0.0),
                "reused": int(t.get("cache_n") or 0),
            }

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def exit_code(self):
        return None if self.proc is None else self.proc.returncode

    def death_note(self) -> str:
        return ("The bundled llama-server stopped; its log says why" +
                (f" ({self.log_path})" if self.log_path else "") + ".")

    def close(self):
        p, self.proc = self.proc, None
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    pass
        if self.log is not None:
            try:
                self.log.close()
            except OSError:
                pass
            self.log = None
        self.ended = True

    def stop(self, timeout: float = 60.0):
        self.close()

    def restart(self):
        with self._lock:
            self.close()
            self.ended = False
            self._start()

    def set_context(self, n: int):
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        for key in ("-c", "--ctx-size", "--context"):
            if key in args[:-1]:
                args[args.index(key) + 1] = str(int(n))
                break
        else:
            args += ["-c", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def pause(self, keep: bool = False):
        pass

    def wrap(self):
        pass

    def command(self, line: str, expect: str, timeout: float = 60.0) -> str:
        raise ValueError("this engine has no control commands")

    def gpu_busy_now(self):
        return None


# ------------------------------------------------------------------------------------------------ core
class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


def vision_start_safe(vcfg, log=None, env=None):
    """A started Vision encoder, or None (pictures refused): an encoder that cannot load its text model -
    e.g. a Mantiq split whose part 2 is the strata-ple sidecar the bundled llama loader rejects - must not
    kill the whole server at startup (the restart-sync path already degrades this way)."""
    if not (vcfg or {}).get("gpu"):   # CPU encoder chosen: launch it directly, no GPU attempt first
        try:
            return Vision(vcfg, log=log, env=env)
        except Exception as e:  # noqa: BLE001
            print(f"[mntq] images: the vision encoder did not start ({e}) - pictures are refused until it does",
                  flush=True)
            return None
    try:
        return Vision(vcfg, log=log, env=env)
    except Exception as e:  # noqa: BLE001 - a GPU encoder that cannot start (a tight card) retries on the CPU
        print(f"[mntq] images: the vision encoder did not start ({e}); trying the CPU", flush=True)
    try:
        return Vision(dict(vcfg, gpu=False), log=log, env=env)
    except Exception as e:  # noqa: BLE001
        print(f"[mntq] images: the vision encoder did not start ({e}) - pictures are refused until it does",
              flush=True)
        return None


def speculation_modes(info: dict, dspark=None, lookup=None) -> list:
    """The drafters an engine runs with, for the Monitor's Speculation: DSpark (DeepSeek's server says, MiniMax's engine
    itself), DFlash2 or MTP (GLM's INFO dflash= / mtp=: its DFlash decode takes the request first, else MTP; CYBER-FROST's
    mtp=) and the prompt lookup (CYBER-FROST's INFO lookup=, DeepSeek's --suffix-draft).  Empty: drafting is off."""
    def on(v):
        try:
            return float(v) > 0
        except (TypeError, ValueError):
            return False
    modes = []
    ds = dspark if dspark is not None else info.get("dspark")
    if on(ds):
        modes.append("DSpark")
    if on(info.get("dflash")):
        modes.append("DFlash2")
    elif on(info.get("mtp")):
        modes.append("MTP")
    lk = lookup if lookup is not None else info.get("lookup")
    if on(lk):
        modes.append("Lookup")
    return modes


def request_spec_off(sampling) -> bool:
    """A request that switches drafting off for itself (the GLM engine's spec=1: the plain token loop)."""
    tune = (sampling or {}).get("strata_tune")
    return isinstance(tune, dict) and tune.get("spec") == 1 and not isinstance(tune.get("spec"), bool)


def hot_draft_from_cfg(cfg: dict) -> dict:
    """The hot draft scalars a config carries (models.shown_settings' draft_conf / mtp_drafts /
    dflash_drafts / prompt_lookup), for StrataEngine.set_hot_draft after a save on the running model."""
    try:
        shown = models.shown_settings(cfg)
    except Exception:   # noqa: BLE001 - a config the page cannot show keeps the engine's current scalars
        return {}
    return {k: shown[k] for k in ("draft_conf", "mtp_drafts", "dflash_drafts", "prompt_lookup")
            if shown.get(k) is not None}


class RequestStat:
    """One request's live figures: when its first answer token came (None while it reads the prompt) and its
    (time, generated) samples over RATE_WINDOW_S for the live decode rate."""

    def __init__(self):
        self.first_token = None
        self.task_id = 0                                # llama.cpp's `task N` in the slot log lines
        self.slot = 0                                   # (its log tag's slot in multi mode; 0 = untagged)
        self.prompt_tokens = 0                          # (its own prompt/max, for its progress lines: the
        self.max_tokens = 0                             #  shared status holds the last starter's instead)
        self.spec_off = False                           # it asked for no drafting (spec=1)
        self.base = None                                # (time, generated) at the window's start: the rate counts from it
        self.samples = collections.deque(maxlen=4096)   # the samples inside the window, oldest first

    def clear(self):
        self.base = None
        self.samples.clear()

    def _slide(self, now):
        while self.samples and self.samples[0][0] <= now - RATE_WINDOW_S:
            self.base = self.samples.popleft()

    def note(self, now, n):
        self.samples.append((now, n))
        self._slide(now)

    def tok_s(self, now) -> float:
        """From `base` (the last sample at or before now - RATE_WINDOW_S) to the newest.  Measuring from the first
        sample INSIDE the window read a burst after a long quiet stretch (tokens held up, then sent at once) as its size
        over a fraction of a second - a 300-token burst and a token 0.3 s later read ~1000 tok/s.  Younger than
        RATE_MIN_SPAN_S: the mean so far, span floored."""
        self._slide(now)
        start = self.base or (self.samples[0] if self.samples else None)
        if start is None:
            return 0.0
        t1, n1 = self.samples[-1] if self.samples else self.base
        if t1 - start[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (n1 - start[1]) / (t1 - start[0]))
        return (n1 - start[1] + 1) / max(RATE_MIN_SPAN_S, now - start[0])


class Service:
    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.default_effort = None                    # the run config's `reasoning_effort`: a request without one
        self.shared = {}                              # the web app's Chat settings for every client (POST /settings)
        self.shared_path = None                       # where they are kept between starts (next to the config)
        self.fifo = FairLock()
        self.stopping = False            # the server is ending: a request still queued is refused, not started
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self._log_tls = threading.local()             # (this thread's request + slot, for [mntqN] log tags)
        self._slots_used = set()                      # (slots 1..fifo.capacity taken, for the same)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.response_limits = limits_from_env()
        self.responses = ResponseStore.from_limits(self.response_limits)
        self.response_jobs = BackgroundJobs(self.responses, self.response_limits)
        # pages on OTHER origins allowed to call /v1/* from a browser (CORS; the config's "cors_origins"): exact origins
        # like "http://127.0.0.1:8090", or "*" for every page.  Empty = no CORS headers at all.
        self.cors_origins: list[str] = []
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.active = 0                                 # requests with the engine now (several: READY multi=<n>)
        self.current_requests: set[RequestStat] = set()  # the requests decoding now: first token to the end of run()
        self.latest_request: RequestStat | None = None  # the request that last got the engine
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals, issue #35)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       "outcomes": {"completed": 0, "cancelled": 0, "failed": 0},   # how counted requests ended
                       "outlen": {"short": 0, "long": 0, "unknown": 0},             # the output-length bins seen
                       "ttft_buckets": [0] * (len(TTFT_BUCKETS_S) + 1), "ttft_sum_s": 0.0, "ttft_count": 0,
                       "peak_decode": None}   # the fastest answer's decode: {tok_s, tokens, time} (PEAK_MIN_TOKENS+)
        # session identity + prefix-reuse prediction (serve/sessioncache.py): who is talking (agent
        # session headers / prompt_cache_key) and how much of each prompt a finished one already held
        self.sessions = sessioncache.ledger_from_env()
        # the loop guard (serve/loop_guard.py; MNTQ_LOOP_GUARD=0 / "loop_guard": false: off) and what it did since
        # the server started: loops seen, and how each was broken (the Monitor's totals, /metrics, Prometheus)
        self.loop_guard = True
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0, "tool_repeats": 0,
                                  "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
        # an operator-forced tool choice for tool-bearing requests whose client asked for none ("auto"):
        # None (off, llama.cpp's default), "required", or one declared tool's name - force_tool_choice_setting
        self.force_tool_choice = None
        # the loop guard on tool-bearing API requests: off by default (loop_guard_api_setting)
        self.loop_guard_api = False
        # the harness anti-loop guard (anti_loop_plan): on by default, steers probe loops (harness_anti_loop_setting)
        self.harness_anti_loop = True
        self.max_probe_loops = 3
        # the Windows memory guard (_memory_guard): free-RAM reserve + checkpoint metadata cap (ram_reserve_mb_setting)
        self.ram_reserve_mb = 4096 if os.name == "nt" else 0
        self.max_cache_ram_mb = 0
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.web_search_keys = {}                        # the run config's web_search provider keys (serve/web_search.py); env keys still apply
        self._task_seq = itertools.count(1)              # llama.cpp's `task N` for the slot log lines
        self.log_style = (os.environ.get("MNTQ_LOG_STYLE") or "mntq").strip().lower()
        self.config_path = None                          # the run config (a context change is saved into it)
        self._pending_vision = None                      # a vision-encoder change to apply at the next engine start
        self.savings = None                              # serve/savings.py's Ledger: what the API would have charged
        self.model_dir = None                            # the model's folder (free disk on the dashboard)
        self.weights_file = None                         # the GGUF the engine loads (--native): About's path, see model_path()
        self.model_label = None                          # what runs, as users see it: "MiniMax M3.1 · Mantiq-XS"
        self.trained_context = None                      # what the model was trained for (its GGUF): the slider's top
        self.lookup = None                               # DeepSeek's prompt lookup (--suffix-draft above 0); the others' INFO says
        self.dspark = None                               # DeepSeek's: drafts with its DSpark blocks (its engine's INFO
        #                                                  does not say: the config's --dspark and the pack's drafter)
        self.reload = None                               # a context change: {state, from, to, started, error}
        self._load_cancelled = False                     # (the load bar's Cancel stopped this load: its failed
                                                         #  snapshot leaves no bar - simply unloaded)
        # "idle_unload_s" / --idle-unload (as Strata's): after this long without a request the engine ends, giving back
        # its GPU memory and its pinned RAM tier, and the next request starts it again (0: never).  With
        # STRATA_GLM_SLOT_KEEP=1 the conversation in the model is kept on disk across it.
        self.idle_unload_s = 0.0
        self.keep_alive_s = None                          # a request's keep_alive (None: idle_unload_s; -1: never)
        self.puller = None                               # serve/model_pull.py: the one model download (the Models page, /api/pull)
        self.whisper_dl = None                           # serve/stt.py: the one STT model download (the Models page)
        self.adder = None                                # serve/model_add.py: the one model being added (the Models page, /api/models/add-local)
        self.mtp_job = None                              # an external MTP being built for a model (the Models page, /api/models/mtp)
        self._mtp_lock = threading.Lock()
        self.vision_job = None                           # an image encoder being set for a model (the Models page, /api/models/vision)
        self._vision_lock = threading.Lock()
        self.dflash_job = None                           # a DFlash2 drafter being set for a model (the Models page, /api/models/dflash)
        self._dflash_lock = threading.Lock()
        self.unloaded = False                            # the engine was ended by the idle unload (not by a crash)
        self._engine_start = threading.Lock()            # ensure_engine: one start, also with --parallel's requests
        self.updater = Updater(MNTQ_VERSION)             # About > Updates: a newer release, and updating to it
        # The ids that end an answer server-side.  A string that is not a special token in this vocabulary
        # (GLM-5.3 has no <|im_end|>) encodes to its TEXT pieces, whose ids occur inside ordinary answers -
        # stopping on them would cut generation at any '<'.  Only single-token (real special) encodings count.
        def _special_ids(s: str) -> list[int]:
            ids = tokenizer.encode(s, parse_special=True)
            return ids if len(ids) == 1 else []
        # GLM ends an assistant turn with the next role's token (<|user|> / <|observation|>): the engine stops on it,
        # and it must not reach the answer's text either
        self.stop_ids = set(_special_ids(IM_END) + _special_ids("<|endoftext|>") + _special_ids("<|user|>") +
                            _special_ids("<|observation|>") +
                            # DeepSeek-V4.1 ends a turn with its EOS (and would start the next with <｜User｜>)
                            _special_ids("<｜end▁of▁sentence｜>") + _special_ids("<｜User｜>") +
                            # MiniMax-M3.1 with [e~[ (and would start the next turn with ]~b])
                            _special_ids("[e~[") + _special_ids("]~b]"))
        # DeepSeek's turn openers: where its last user turn starts and its system prompt ends (MNTQ_DS4_RESTORE_POINTS)
        self.ds_user_id = (_special_ids("<｜User｜>") or [None])[0]
        self.ds_system_id = (_special_ids("<｜System｜>") or [None])[0]
        # ... and a model that spells a role marker out of ordinary pieces ('<|', 'user', '|>') has ended its turn just
        # the same: the text stops there.  Only markers that are special tokens in this vocabulary count.
        self.stop_texts = [s for s in ("<|user|>", "<|observation|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<｜User｜>",
                                       "[e~[", "]~b]")
                           if _special_ids(s)]
        # the thinking budget (run config `thinking_budget`, tokens; 0 = none): a reasoning block that reaches it is
        # closed with the template's </think> and the answer follows - GLM at High can plan for 14k+ tokens
        self.think_budget = 0
        # (MiniMax-M3.1 closes its reasoning with </mm:think>; its vocabulary may hold a plain "</think>" too)
        end = _special_ids("</mm:think>") if getattr(template, "minimax", False) else _special_ids("</think>")
        self.think_end_id = end[0] if end else None
        # the tokens the engine itself ends a request at, whatever the server does (see THINK_RESTARTS): a pack
        # tokenizer that names its "eos" (DeepSeek's, MiniMax's: their engines' --eos default) ends there only; the
        # GLM/Qwen engine ends at every turn-end token of its vocabulary (GLM: <|endoftext|>, <|user|>,
        # <|observation|>), and its tokenizer names them by their GGUF keys - all of stop_ids then
        sid = getattr(tokenizer, "special_ids", None) or {}
        self.eos_ids = {sid["eos"]} if isinstance(sid.get("eos"), int) else set(self.stop_ids)
        # the special literals that stay text inside a message (frontend.mark_literals): every one the vocabulary has
        self.literals = literal_tags(getattr(tokenizer, "special_tokens", None))

    def session_identity(self, headers, req: dict | None = None):
        """(session_id, source) for a request: the agent session headers clients send, else the body's
        prompt_cache_key (serve/sessioncache.resolve_identity). Stored in the request dict as `_session`
        and read by run() when the request gets its turn; never sent to the engine."""
        return sessioncache.resolve_identity(headers, (req or {}).get("prompt_cache_key"))

    def check_request(self, req: dict) -> None:
        """A request's sampling fields and logit_bias, checked (a ValueError is the 400) and kept in the form the engine
        line takes, before anything is sent.  A logit_bias needs an engine that applies it (INFO logit_bias=1): an
        older one would answer as if it had none."""
        check_request_sampling(req)
        bias = logit_bias_of(req.get("logit_bias"), len(getattr(self.tok, "tokens", None) or ()) or None)
        if bias and (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
            raise ValueError("logit_bias: this engine does not apply token biases - update Mantiq (./mntq.sh --setup)")
        # ignore_eos (vLLM's and llama.cpp's): the tokens that end an answer are banned, so it runs to max_tokens - as
        # llama.cpp does it, through the logit bias, so the text past the model's natural end stays text it would write
        ignore = req.get("ignore_eos")
        if ignore is not None and not isinstance(ignore, bool):
            raise ValueError("ignore_eos: true or false")
        if ignore:
            try:
                limit = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)
            except (TypeError, ValueError):
                limit = 0
            if limit <= 0:
                raise ValueError("ignore_eos: needs max_tokens (the answer would run until the context is full)")
            if (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
                raise ValueError("ignore_eos: this engine does not apply token biases - update Mantiq (./mntq.sh --setup)")
            bias = {**bias, **{t: -100.0 for t in sorted(self.stop_ids | self.eos_ids)}}
        if "logit_bias" in req or ignore:
            req["logit_bias"] = bias
        # logprobs need an engine that writes them (INFO logprobs=<n>: the DeepSeek engine); another would answer
        # without them, which a client that asked could not tell from a bug
        n = logprobs_of(req)
        if isinstance(req.get("top_logprobs"), str):
            req["top_logprobs"] = n
        top = (getattr(self.engine, "info", None) or {}).get("logprobs")
        if n is not None and not (isinstance(top, int) and top >= n):
            raise ValueError("logprobs: this model's engine does not report token log-probabilities (the DeepSeek "
                             "engine does - update Mantiq (./mntq.sh --setup) if it is that one)")

    def render_ids(self, messages, tools, kwargs, suffix="") -> list[int]:
        """The template rendered for `messages` and `tools` (+ `suffix`, text the server appends to the prompt) and
        tokenized.  A special token's text inside a message or a tool is encoded as that text; only the literals the
        template (or the suffix) writes are special tokens."""
        marked, marked_tools, changed = mark_literals(messages, tools, self.literals)
        prompt = self.template.render(marked, tools=marked_tools, **kwargs)
        if kwargs.get("enable_thinking") is False and prompt.endswith("<think>"):
            # GLM-5.3's template opens the thinking block whatever it is told (no enable_thinking, and an effort it
            # does not know means 'max'): with thinking off the answer was written inside an open <think>.  Close
            # it empty, the form the same template writes for a past turn that did not think.
            prompt += "</think>"
        if not changed:
            ids = self.tok.encode(prompt + suffix, parse_special=True)
        else:
            prompt, plain = unmark_literals(prompt, self.literals)
            ids = self.tok.encode(prompt + suffix, parse_special=True, plain=plain)
        if os.environ.get("STRATA_DEBUG_PROMPT") and kwargs.get("add_generation_prompt", True) is not False:
            _debug_dump("render", {"chars": len(prompt + suffix), "ids": len(ids),
                                   "ids_sha": hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16],
                                   "prompt": prompt + suffix})
        return ids

    def generation_open(self, ids, messages, tools, kwargs) -> int:
        """How many tokens at the END of `ids` the template's generation prompt wrote (add_generation_prompt): the
        assistant turn's header and, for a reasoning model, its opening `<think>`.  The client re-sends the
        conversation next turn but NOT those tokens, so its prompt breaks off exactly that many tokens before the end -
        the seam the engine checkpoints its state at (`open=<n>` in GEN; a GDN recurrence cannot be truncated, so this
        is how its prompt cache reuses work the way llama.cpp's does).  0 when the template writes nothing there, the
        two renderings do not share the prefix that makes the seam exact, or the request carries a forced prefill (the
        engine then keeps its whole-prompt behaviour)."""
        try:
            ids0 = self.render_ids(messages, tools, {**kwargs, "add_generation_prompt": False})
        except Exception:  # noqa: BLE001 - a template that cannot render without it: no seam
            return 0
        if not ids0 or len(ids0) >= len(ids) or ids[:len(ids0)] != ids0:
            return 0
        return len(ids) - len(ids0)

    def set_shared(self, defaults) -> dict:
        """The Chat settings every client gets for what it leaves out; {} / None = clients use their own again."""
        self.shared = clean_shared_defaults(defaults)
        if self.shared_path:
            try:
                if self.shared:
                    Path(self.shared_path).write_text(json.dumps(self.shared, indent=1), encoding="utf-8")
                else:
                    Path(self.shared_path).unlink(missing_ok=True)
            except OSError as e:
                print(f"[mntq] could not save the shared settings: {e}", flush=True)
        return self.shared

    def with_shared(self, req: dict, api: str) -> dict:
        """The request with the shared thinking level and max tokens filled in where it has none of its own."""
        s = self.shared
        if not s:
            return req
        req = dict(req)
        if "max_tokens" in s and not req.get("max_tokens") and not req.get("max_completion_tokens"):
            req["max_tokens"] = s["max_tokens"]
        effort = s.get("reasoning_effort")
        if effort:
            if api == "openai":
                ctk = req.get("chat_template_kwargs") if isinstance(req.get("chat_template_kwargs"), dict) else {}
                if not req.get("reasoning_effort") and not req.get("reasoning") and \
                        "enable_thinking" not in ctk and "reasoning_effort" not in ctk:
                    req["reasoning_effort"] = effort
            elif not req.get("thinking") and not req.get("output_config"):
                if effort == "none":
                    req["thinking"] = {"type": "disabled"}
                else:
                    req["output_config"] = {"effort": effort}
        return req

    def close_for_restart(self):
        """Before the server ends for an update: the engine, the pictures encoder and the MCP servers stop first."""
        for part in (self.response_jobs, self.engine, self.vision, self.mcp):
            try:
                if part is self.engine and hasattr(part, "alive") and not part.alive():
                    continue          # (already unloaded: nothing to quit, and its close would wait out the quit timeout)
                if part is not None and hasattr(part, "close"):
                    part.close()
            except Exception as e:  # noqa: BLE001 - ending anyway
                print(f"[mntq] stopping {type(part).__name__}: {e}", flush=True)

    # ---- the vision encoder follows the run config across an engine restart ----
    # The encoder is built once in main() from the config as it was at server start.  A setup that adds (or
    # removes) "vision" while the server runs therefore took effect only at the next FULL server restart:
    # an engine restart respawned the stored spawn (no --vision arg, no lend room) and Service.vision stayed
    # None, so picture requests were refused.  The two syncs below re-read the run config around an engine
    # restart (ensure_engine / a context reload): before it, the spawn gains --vision and the lend room the
    # encoder was measured to need; after it, the encoder is built and wired exactly as main() wires it.
    # Nothing here may fail the restart: a vision problem is logged and pictures stay refused, as before.
    def _vision_keys(self, vcfg):
        return (str(vcfg.get("exe")), str(vcfg.get("mmproj")), str(vcfg.get("model"))) if vcfg else None

    def _running_vision_key(self):
        args = getattr(self.vision, "args", []) or []
        def flag(name):
            return str(args[args.index(name) + 1]) if name in args[:-1] else ""
        return (str(args[0]), flag("--mmproj"), flag("--model")) if args else None

    def _spawn_vision(self, want, lend_mb=None):
        """--vision (and the lend room) in/out of the StrataEngine's stored spawn, so the coming start carries
        them: restart() respawns spawn verbatim, the same reason the MTP switch refreshes the spawn env."""
        eng = self.engine
        if not isinstance(eng, StrataEngine) or not getattr(eng, "spawn", None):
            return
        exe, args, cwd, log, env = eng.spawn
        args, env = list(args), dict(env or {})
        if want and "--vision" not in args:
            args.append("--vision")
        elif not want:
            args = [a for a in args if a != "--vision"]
        if lend_mb is not None:
            env["STRATA_GLM_VISION_LEND_MB"] = str(int(lend_mb))
        else:
            env.pop("STRATA_GLM_VISION_LEND_MB", None)
        eng.spawn = (exe, args, cwd, log, env)

    def _vision_sync_before_restart(self):
        self._pending_vision = None
        if not self.config_path or not isinstance(self.engine, StrataEngine):
            return
        try:
            cfg = mntq_names.env_in(models.read(Path(self.config_path)))
        except Exception as e:  # noqa: BLE001 - an unreadable config keeps the running encoder as it is
            print(f"[mntq] images: could not re-read the run config for the vision encoder: {e}", flush=True)
            return
        vcfg = cfg.get("vision") or None
        if self._vision_keys(vcfg) == self._running_vision_key():
            return                                   # already running the configured encoder (or none wanted)
        venv = child_env(cfg)
        gpus = gpu_list(cfg)
        if vcfg and vcfg.get("gpu") and gpus:
            venv["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
        vlog = None
        if vcfg and cfg.get("log"):
            try:
                vlog = open(cfg["log"], "a", encoding="utf-8")
            except OSError:
                vlog = None
        backend = cfg.get("backend")
        on_demand = bool(vcfg) and bool(vcfg.get("gpu")) and not vcfg.get("resident") \
            and backend not in ("metal", "cpu", "vulkan")
        lend_mb, mode, vcfg2 = None, "cpu", vcfg
        if on_demand:
            alive = hasattr(self.engine, "alive") and self.engine.alive()
            fp = None
            if not alive:                            # measuring beside a loaded model would read its memory too
                fp = vision_footprint(vcfg, venv, Path(self.config_path).resolve().with_name("vision-memory.json"),
                                      (gpus or [0])[0])
            if fp is not None:
                vcfg2, mode, lend_mb = dict(vcfg, max_tokens=fp[0]), "ondemand", (fp[1] >> 20) + 1
                print(f"[mntq] images: the vision encoder needs {fp[1] / 2**30:.2f} GB on this GPU at up to "
                      f"{fp[0]} image tokens", flush=True)
            else:
                print("[mntq] images: the vision encoder runs on the CPU for now (its GPU footprint is measured "
                      "when the model is not loaded; a full server start does that)", flush=True)
        elif vcfg and vcfg.get("gpu") and not vcfg.get("resident"):
            mode = "resident"
        self._spawn_vision(bool(vcfg), lend_mb)
        self._pending_vision = (vcfg2, mode, venv, vlog)

    def _vision_sync_after_restart(self):
        pending, self._pending_vision = self._pending_vision, None
        if pending is None:
            return
        vcfg, mode, venv, vlog = pending
        if self.vision is not None:
            try:
                self.vision.close()
            except Exception:  # noqa: BLE001 - ending it anyway; the new state replaces it below
                pass
            self.vision = None
        if not vcfg:
            print("[mntq] images: the vision encoder is off (the run config has no \"vision\" entry)", flush=True)
            return
        vision = None
        try:
            if mode == "ondemand":
                lent = int((getattr(self.engine, "info", {}) or {}).get("vision_lend") or 0)
                if lent > 0:
                    vision = Vision(vcfg, log=vlog, env=venv, start=False)
                    vision.lend = lambda: self.engine.command("VLEND", "VLENT")
                    vision.reclaim = lambda: self.engine.command("VRECLAIM", "VRECLAIMED")
                    print(f"[mntq] images: the vision encoder starts when a picture arrives, in {lent / 2**30:.2f} GB "
                          "the model lends it", flush=True)
                else:   # the model's GPU memory is too small to lend that much (or an engine without lending)
                    print("[mntq] images: the model cannot lend the vision encoder its GPU memory here - the encoder "
                          "runs on the CPU", flush=True)
                    vision = Vision(dict(vcfg, gpu=False), log=vlog, env=venv)
            elif mode == "resident":
                vision = Vision(vcfg, log=vlog, env=venv)
            else:
                vision = Vision(dict(vcfg, gpu=False), log=vlog, env=venv)
        except Exception as e:  # noqa: BLE001 - a GPU encoder that cannot start (a tight card) retries on the CPU
            print(f"[mntq] images: the vision encoder did not start on the GPU ({e}); trying the CPU", flush=True)
            try:
                vision = Vision(dict(vcfg, gpu=False), log=vlog, env=venv)
            except Exception as e2:  # noqa: BLE001
                print(f"[mntq] images: the vision encoder did not start ({e2}) - pictures are refused until it does",
                      flush=True)
                vision = None
        with self.status_lock:
            self.vision = vision

    def ensure_engine(self):
        """The engine running (the caller holds the FIFO): started again after an idle unload, or after it died in an
        earlier request (issue #27) instead of failing every request.  With --parallel several requests hold a place
        each: the first one starts it, the others wait for that start."""
        if not hasattr(self.engine, "alive") or self.engine.alive():
            return
        with self._engine_start:
            if self.engine.alive():                      # (another request started it meanwhile)
                return
            if getattr(self, "_load_cancelled", False):
                # (its load was cancelled from the dashboard: stay unloaded until an explicit Load -
                # a queued or retrying request must not restart it behind the user's back)
                raise RuntimeError("the model is unloaded (its load was cancelled): press Load to start it again")
            if self.unloaded:
                print("[mntq] loading the model again after an idle unload (a minute or so) ...", flush=True)
            else:
                code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                print(f"[mntq] the engine had stopped (exit code {code}); starting it again "
                      "(a minute or two) ...", flush=True)
            self._vision_sync_before_restart()
            self._load_cancelled = False
            self.engine.restart()
            self.unloaded = False
            self._vision_sync_after_restart()
            self._warmup_locked()
            # the FIFO's places are the conversations the restarted engine reports: a start that came back with other
            # numbers (a different --parallel, no multi= at all) queued or over-admitted every request from here on
            places = max(1, int(getattr(self.engine, "multi", 0) or 1))
            if places != self.fifo.capacity:
                self.fifo.set_capacity(places)
            print("[mntq] the engine is running again", flush=True)

    def _warmup_locked(self):
        """One tiny generation on the just-started engine (the caller holds the FIFO, so no request can
        interleave on its pipes): faults in the prefill/decode kernels and the prompt's experts on their
        first real use, so the first answer does not pay for them.  Bounded (20 s) and best-effort - a
        warm-up that fails leaves the engine exactly as loaded."""
        if isinstance(self.engine, MockEngine) or not getattr(self.engine, "max_context", 0):
            return                                   # (the mock replays a script per call: don't spend one)
        try:
            ids = list(self.tok.encode("Hello, how are you? " * 24))[:256]
        except Exception:  # noqa: BLE001 - no usable prompt ids: no warm-up
            return
        if not ids:
            return
        cancel = threading.Event()
        timer = threading.Timer(20.0, cancel.set)
        timer.start()
        t0 = time.time()
        try:
            for _tok in self.engine.generate(ids, 1, {}, cancel):
                pass
        except Exception as e:  # noqa: BLE001 - a warm-up that fails leaves the engine as loaded
            print(f"[mntq] engine warm-up skipped ({e})", flush=True)
            return
        finally:
            timer.cancel()
        print(f"[mntq] engine warmed up ({time.time() - t0:.1f} s)", flush=True)

    def warmup_engine(self):
        """_warmup_locked under the FIFO: the start-up call (main, once the engine is loaded)."""
        if isinstance(self.engine, MockEngine) or not getattr(self.engine, "max_context", 0):
            return
        if not self.fifo.acquire(blocking=True):
            return
        try:
            self._warmup_locked()
        finally:
            self.fifo.release()

    def unload(self, idle_for: float | None = None) -> str:
        """End the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, a context
        reload is on, or - with idle_for - one ran more recently than that) or "unsupported"."""
        if not (hasattr(self.engine, "close") and hasattr(self.engine, "restart") and hasattr(self.engine, "alive")):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):        # every place: nothing runs or waits for the engine
            return "busy"
        try:
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued") or self.active:
                    return "busy"
                if self.reload and self.reload.get("state") in ("waiting", "running"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            # QUIT (close: with STRATA_GLM_SLOT_KEEP the engine first writes the conversation it holds), then the GPU has
            # its memory back.  (StrataEngine.stop is the request's STOP, not the engine's end.)
            self.engine.close()
            self.engine.ended = True
            pid = getattr(getattr(self.engine, "proc", None), "pid", None)
            if pid is not None:
                wait_gpu_release(pid)
            self.unloaded = True
            print(f"[mntq] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''} (GPU memory and the "
                  "RAM tier given back); the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def idle_limit(self) -> float:
        """Seconds without a request before the model unloads: the last request's keep_alive, else the config's
        idle_unload_s; 0 = never."""
        ka = self.keep_alive_s
        if ka is None:
            return self.idle_unload_s
        return 0.0 if ka < 0 else ka

    def start_idle_unload(self):
        if not hasattr(self.engine, "close"):
            return
        if self.idle_unload_s:
            print(f"[mntq] the model unloads after {self.idle_unload_s:g} s without requests", flush=True)

        def loop():
            while True:
                limit = self.idle_limit()
                time.sleep(max(1.0, min(30.0, (limit or 120.0) / 4)))
                limit = self.idle_limit()
                if not limit:
                    continue
                try:
                    self.unload(idle_for=limit)
                except Exception as e:  # noqa: BLE001 - tried again at the next turn; the thread keeps running
                    print(f"[mntq] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def reloading(self) -> bool:
        with self.status_lock:
            return bool(self.reload) and self.reload.get("state") in ("waiting", "running")

    def _load_stale(self, snap: dict) -> bool:
        """A loading/failed load snapshot the running engine has outlived (True: heal it to done).

        The snapshot is written by the start that owns it; a start that ends through a path which
        never rewrites it (a restart whose __init__ raises after Popen, a failed first attempt the
        next request's retry then completes, a placeholder filled in place) leaves "loading" or
        "failed" standing while the engine answers - every client then shows Loading... on a model
        that is running.  An alive engine with a context is loaded by definition, unless a start
        is in flight right now (_engine_start held across it, as main and ensure_engine do)."""
        eng = self.engine
        try:
            alive = bool(eng.alive()) if hasattr(eng, "alive") else False
        except Exception:  # noqa: BLE001 - a hiccup there decides nothing: the snapshot stands
            alive = False
        if not alive or not getattr(eng, "max_context", 0):
            return False
        lock = getattr(self, "_engine_start", None)
        if lock is not None and lock.locked():
            return False
        prog = getattr(eng, "load_progress", None)
        if isinstance(prog, dict):
            prog.update(state="done", stage="done", label="Ready", ended=time.time())
        return True

    def load_info(self) -> dict | None:
        """The load in progress, for the dashboard's bar (GET /health, /metrics, /api/models, /api/context):
        the engine's own tracked load (its narrator's stages), else a context reload, else the switch this
        server is about to restart into.  None when the model is simply running (or unloaded)."""
        snap = load_snapshot(getattr(self.engine, "load_progress", None))
        if snap and snap["state"] in ("loading", "failed"):
            if snap["state"] == "failed" and getattr(self, "_load_cancelled", False):
                pass        # (a cancelled load: no bar at all - the model is simply unloaded, like any other)
            elif self._load_stale(snap):
                pass        # (the snapshot is stale: the engine is up - fall through to no load)
            else:
                return snap
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        if reload and reload.get("state") in ("waiting", "running"):
            return load_snapshot({"state": "loading", "stage": "reload",
                                  "label": f"Reloading with a {reload.get('to')}-token context"
                                           if reload.get("to") else "Reloading the model",
                                  "done": None, "total": None, "unit": None, "detail": None,
                                  "started": reload.get("started")})
        restart = getattr(self, "model_restart", None)
        if restart:
            return load_snapshot({"state": "loading", "stage": "switch", "label": "Switching model…",
                                  "done": None, "total": None, "unit": None, "detail": None,
                                  "started": restart.get("started")})
        return None

    def context_limits(self) -> dict:
        """The dashboard's Context size: the range it offers and the engine's measured cost of the current one."""
        info = dict(getattr(self.engine, "info", {}) or {})
        rng = models.context_range(self.trained_context, self.engine.max_context, str(info.get("engine_kind") or ""))
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        # a streamed cache's RAM (KV streaming: mntq-mm3's VRAM lines' kv_ram - every position's K / V in pinned RAM,
        # the engine's own count at this context) and the RAM free now: the dashboard scales the one against the other
        kv_ram = sum(int(p.get("kv_ram") or 0) for p in getattr(self.engine, "vram", None) or [])
        ram = {}
        if kv_ram:
            try:
                import psutil
                vm = psutil.virtual_memory()
                ram = {"ram_gb": round(vm.total / 2**30, 1), "ram_free_gb": round(vm.available / 2**30, 1)}
            except Exception:  # noqa: BLE001 - psutil is optional: no RAM figures, no RAM warning
                pass
        return {"context": self.engine.max_context, **rng,
                "kv_gb": info.get("kv_gb"), "kv_ctx": info.get("kv_ctx"),
                "kv_resident": info.get("kv_resident") or 0,
                "kv_ram_gb": round(kv_ram / 2**30, 3) if kv_ram else None, **ram,
                "vram_gb": info.get("vram_gb"), "vram_slots": info.get("vram_slots"), "reload": reload,
                "load_s": getattr(self.engine, "load_s", None),   # (the engine's last load: what a reload takes here)
                "load": self.load_info()}                # (the load in progress: the dashboard's bar)

    def set_context(self, n: int) -> dict:
        """Reload the engine with an n-token context (the dashboard's Context size), on a thread: after the request in
        flight; new requests get a 503 meanwhile.  A start that fails (the context does not fit) puts the old one back;
        a good one is saved into the run config, so the next start keeps it."""
        lim = self.context_limits()
        if not lim["min"] <= n <= lim["max"]:
            raise ValueError(f"the context must be between {lim['min']} and {lim['max']} tokens")
        with self.status_lock:
            if self.reload and self.reload.get("state") in ("waiting", "running"):
                raise ValueError("the model is already reloading")
            self.reload = {"state": "waiting", "from": self.engine.max_context, "to": n, "started": time.time(),
                           "error": None}
            reload = dict(self.reload)
        threading.Thread(target=self._reload, args=(reload["from"], n), daemon=True).start()
        return reload

    def _restart_with(self, n: int):
        if hasattr(self.engine, "set_context"):
            self.engine.stop()
            self.engine.set_context(n)
            self.engine.restart()
        else:                                            # the mock engine: nothing to start
            time.sleep(float(os.environ.get("STRATA_MOCK_RELOAD_S", "2")))
            self.engine.max_context = n

    def _reload(self, old: int, n: int):
        with self.fifo:                                  # the request in flight finishes first
            with self.status_lock:
                self.reload["state"] = "running"
            print(f"[mntq] reloading the model with a {n}-token context (was {old}) ...", flush=True)
            err = None
            t0 = time.time()
            self._vision_sync_before_restart()
            try:
                self._restart_with(n)
                self.engine.load_s = round(time.time() - t0, 1)
            except Exception as e:  # noqa: BLE001 - any failed start: put the old context back
                err = f"the engine did not start with a {n}-token context ({e})"
                print(f"[mntq] {err}; starting it again with {old} ...", flush=True)
                try:
                    self._restart_with(old)
                except Exception as e2:  # noqa: BLE001
                    err += f"; starting again with {old} failed too ({e2}) - the next request tries once more"
            self._vision_sync_after_restart()
            self._warmup_locked()
            places = max(1, int(getattr(self.engine, "multi", 0) or 1))   # the reloaded engine's conversations
            if places != self.fifo.capacity:
                self.fifo.set_capacity(places)
            if err is None:
                self._save_context(n)
                print(f"[mntq] the model runs with a {n}-token context now", flush=True)
            with self.status_lock:
                self.reload.update(state="failed" if err else "done", error=err, ended=time.time(),
                                   context=self.engine.max_context)
            if err is None:                             # a harness already connected: its context limit follows this engine
                sync_harness_context(self)

    def _save_context(self, n: int):
        """--max-context in the run config (its other keys as they are), so the next start keeps the new size."""
        if not self.config_path:
            return
        try:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            inst = cfg.setdefault("installer", {})       # (the first change from the page: what the setup wrote first,
            if "as_set_up" not in inst:                  #  the Models page's Reset - as models.save keeps it)
                inst["as_set_up"] = models.settings_of(cfg)
            args = list(cfg.get("args") or [])
            if "--max-context" in args[:-1]:
                args[args.index("--max-context") + 1] = str(int(n))
            else:
                args += ["--max-context", str(int(n))]
            cfg["args"] = args
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except (OSError, ValueError) as e:
            print(f"[mntq] could not save the new context in {self.config_path}: {e}", flush=True)

    def think_budget_info(self) -> dict:
        """The dashboard's Thinking budget: tokens (0 = no limit), whether this model has a think block at all."""
        return {"budget": int(self.think_budget or 0), "supported": self.think_end_id is not None,
                "saved": bool(self.config_path)}

    def set_think_budget(self, value) -> dict:
        """The dashboard's Thinking budget: 0 or 256..262144 tokens.  It applies from the next request (think_budget is
        read per request, no restart) and is saved into the run config - marked as the user's own, so a setup or a
        switch keeps it."""
        if self.think_end_id is None:
            raise ValueError("this model has no thinking budget")
        n = mntq_quants.check_thinking_budget(value)
        self.think_budget = n
        saved = False
        if self.config_path:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            cfg["thinking_budget"] = n
            cfg.setdefault("installer", {})["thinking_budget_set"] = True
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
            saved = True
        print(f"[mntq] thinking budget: {n or 'no limit'}" + (" (saved)" if saved else ""), flush=True)
        return {"budget": n, "supported": True, "saved": saved}

    def web_search_info(self) -> dict:
        """Settings › Tools › Web Search: the effective provider settings (serve/web_search.py), and whether
        they can be saved into the run config (this server runs one)."""
        eff = web_search.provider_settings(getattr(self, "web_search_keys", None))
        return {"searxng_url": eff["searxng_url"], "provider": eff["provider"],
                "fetch_pages": eff["fetch_pages"], "saved": bool(self.config_path)}

    def set_web_search(self, patch) -> dict:
        """The dashboard's Web Search settings (SearXNG URL, provider, read-top-pages): validated by
        web_search.settings_from_config, applied at once (the next request reads them) and saved into the run
        config's "web_search" block when there is one.  API keys are not accepted here - they stay in the
        environment or the config file itself."""
        if not isinstance(patch, dict):
            raise ValueError("web search settings must be an object")
        keep = ("searxng_url", "provider", "fetch_pages")
        cleaned = {k: v for k, v in web_search.settings_from_config({"web_search": patch}).items() if k in keep}
        if "searxng_url" in patch and "searxng_url" not in cleaned:
            raise ValueError(f"SearXNG URL {patch.get('searxng_url')!r} is not an http(s) URL")
        if "provider" in patch and "provider" not in cleaned:
            raise ValueError(f"unknown web search provider {patch.get('provider')!r}")
        if not cleaned:
            raise ValueError("nothing to save: give a searxng_url, a provider, or fetch_pages")
        merged = {**(getattr(self, "web_search_keys", None) or {}), **cleaned}
        self.web_search_keys = merged
        saved = False
        if self.config_path:
            p = Path(self.config_path)
            cfg = json.loads(p.read_text(encoding="utf-8-sig"))
            cfg.setdefault("web_search", {}).update(cleaned)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
            os.replace(tmp, p)
            saved = True
        info = self.web_search_info()
        print(f"[mntq] web search: provider={info['provider']}, SearXNG at {info['searxng_url']}, "
              f"reading top pages {'on' if info['fetch_pages'] else 'off'}" + (" (saved)" if saved else ""), flush=True)
        return {**info, "saved": saved}

    def port_info(self) -> dict:
        """The dashboard's Port: where the server listens, and whether a new port can apply at once (mntq.py started
        this server and starts it again on the saved port) or only from the next start."""
        host, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        return {"port": port, "host": host, "restarts": bool(os.environ.get("MNTQ_RESTART_ON_UPDATE")),
                "saved": bool(self.config_path), "restarting": getattr(self, "port_restart", None)}

    def set_port(self, n: int) -> dict:
        """The dashboard's Port: n saved into the run config (and Mantiq's start scripts for it), then - when mntq.py
        started this server - the server ends with RESTART_EXIT after the request in flight, and mntq.py starts it again
        on n.  The port must be free on this server's address now (a busy one: an error, nothing saved)."""
        host, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        if not 1024 <= n <= 65535:
            raise ValueError("the port must be a number from 1024 to 65535")
        if n == port:
            raise ValueError(f"Mantiq listens on {n} already")
        if not self.config_path:
            raise ValueError("this server runs without a config, so a port cannot be saved: start it with --port")
        if getattr(self, "port_restart", None):
            raise ValueError("Mantiq is already moving to another port")
        import socket
        try:
            with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, n))
        except OSError as e:
            raise ValueError(f"port {n} is in use or not allowed here ({e.strerror or e})") from None
        self._save_port(n)
        restarts = bool(os.environ.get("MNTQ_RESTART_ON_UPDATE"))
        if restarts:
            self.port_restart = n
            threading.Thread(target=self._restart_on_port, args=(n,), daemon=True).start()
        print(f"[mntq] the port {n} is saved" + (": Mantiq starts again on it" if restarts else
              " - it applies from the next start"), flush=True)
        return {"port": n, "restarts": restarts}

    def _restart_on_port(self, n: int):
        time.sleep(0.5)                                  # (the answer to the page goes out first)
        with self.fifo:                                  # the request in flight finishes first
            print(f"[mntq] starting again on port {n} ...", flush=True)
            self.close_for_restart()
            os._exit(RESTART_EXIT)

    def _save_port(self, n: int):
        """"port" in the run config, and --port in Mantiq's start scripts beside it that start this config (setup writes
        run-mntq-<model>.bat / .sh with the port then chosen; a script would otherwise move it back)."""
        p = Path(self.config_path)
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
        cfg["port"] = int(n)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        os.replace(tmp, p)
        for script in list(p.parent.glob("run-*.bat")) + list(p.parent.glob("run-*.sh")):
            try:
                raw = script.read_bytes()                # (bytes: a .bat keeps its CR LF line ends)
                if p.name.encode() not in raw:
                    continue
                new = re.sub(rb"(--port\s+)\d+", lambda m: m.group(1) + str(int(n)).encode(), raw)
                if new != raw:
                    script.write_bytes(new)
            except OSError as e:
                print(f"[mntq] could not change the port in {script.name}: {e}", flush=True)

    # -------------------------------------------------------------- the Models page (serve/models.py)
    def models_root(self) -> Path:
        """Where the configs are: the project folder (its models_cfg/ beside it is read too - models.config_paths),
        or, for a config kept elsewhere, that config's folder."""
        if self.config_path:
            d = Path(self.config_path).resolve().parent
            if d not in (ROOT, ROOT / "models_cfg"):
                return d
        return getattr(self, "_models_root_override", None) or ROOT

    def models_info(self) -> dict:
        """The configs the setup wrote, the running one marked, each with its engine settings; whether a switch or a
        change to the running one can start Mantiq again at once (mntq.py started this server)."""
        out = models.listing(self.models_root(), self.config_path)
        out.update(restarts=bool(os.environ.get("MNTQ_RESTART_ON_UPDATE")),
                   running=Path(self.config_path).name if self.config_path else None,
                   restarting=getattr(self, "model_restart", None),
                   deleted=getattr(self, "deleted", None),          # (the model running before, deleted at this start)
                   loaded=not hasattr(self.engine, "alive") or bool(self.engine.alive()),
                   load=self.load_info(),                # (the load in progress: the dashboard's bar)
                   can_unload=all(hasattr(self.engine, x) for x in ("close", "restart", "alive")),
                   pull=self.pull_slot().snapshot(),                # (the download running now, or the last one)
                   mtp_job=self.mtp_snapshot(),                    # (the external MTP being built now, or the last one)
                   leftovers=models.leftovers(self.models_root()))
        return out

    def _model_path(self, name) -> Path:
        name = str(name or "")
        if re.fullmatch(r"mntq-[^/\\]+\.json", name) and not name.endswith(".shared-settings.json"):
            # (the folders the page lists them from: the project's and its models_cfg/ - a model of the user's own)
            for p in models.config_paths(self.models_root()):
                if p.name == name:
                    return p
        raise ValueError(f"no model config named {name!r} here")

    def _is_running(self, p: Path) -> bool:
        return bool(self.config_path) and p.resolve() == Path(self.config_path).resolve()

    def _restart_busy(self):
        if getattr(self, "model_restart", None) or getattr(self, "port_restart", None):
            raise ValueError("Mantiq is already starting again")
        if self.reloading() or self.updater.busy():
            raise ValueError("Mantiq is reloading or updating; try again when it is done")

    def model_settings(self, name, settings, dry_run: bool = False) -> dict:
        """The engine settings of the config `name` (the Models page): checked, and unless dry_run saved into it.  The
        running model's start Mantiq again with them (when mntq.py started this server), after the request in flight;
        another model's apply when it is switched to.  dry_run: the command they make, nothing saved."""
        p = self._model_path(name)
        cfg = models.read(p)
        if not cfg:
            raise ValueError(f"{p.name}: not a config Mantiq can read")
        new = models.apply(cfg, settings)                 # (a ValueError: what is wrong, nothing saved)
        if dry_run:
            return {"command": models.command(new), "settings": models.shown_settings(new)}
        running = self._is_running(p)
        if running:
            self._restart_busy()
        out = models.save(p, settings)
        restarts = swapped = False
        if running and (out.get("changed") or out.get("swap") or out.get("hot")):
            cfg = models.read(p)
            # (a drafter kind/file change the resident engine can hot-swap: no restart, the trunk stays loaded)
            if out.get("swap") and not out.get("changed") and self._try_swap_draft(cfg):
                swapped = True
            else:
                if hasattr(self.engine, "set_hot_draft"):   # hot scalars: live from the next request
                    self.engine.set_hot_draft(hot_draft_from_cfg(cfg))
                restarts = bool((out.get("changed") or out.get("swap"))
                                and os.environ.get("MNTQ_RESTART_ON_UPDATE"))
                if restarts:
                    self._restart_into(p, "settings")
        print(f"[mntq] {p.name}: engine settings saved" + (": Mantiq starts again with them" if restarts else
              ": the model hot-swapped its drafter (weights stayed loaded)" if swapped else
              ": draft settings live from the next request" if running and out.get("hot") and not out.get("changed")
              and not out.get("swap") else
              " - they apply from its next start" if (out.get("changed") or out.get("swap")) else " (nothing changed)"),
              flush=True)
        return {**out, "running": running, "restarts": restarts, "swapped": swapped}

    # ------------------------------------------------ external MTP (the Models page's Draft chip)
    def _refresh_spawn(self, cfg: dict) -> None:
        """Point the resident engine's next start at the config just written.  ensure_engine's reload
        reuses the spawn captured at server start (StrataEngine.restart -> __init__(*self.spawn)), so a
        config edit that changes engine ARGS (a drafter switch pack<->GGUF, --vision, a new --mtp) would
        otherwise reload with the old command until the next full server start - the page says the
        drafter changed while the engine keeps (or falls back from) the previous one."""
        spawn = getattr(self.engine, "spawn", None)
        if not spawn or len(spawn) != 5:
            return
        exe0, _args0, cwd0, log0, _env0 = spawn
        self.engine.spawn = (exe0, engine_args(cfg), cwd0, log0, child_env(cfg))

    # ------------------------------------------------ in-engine draft hot-swap (the resident Qwen engine)
    def _swap_eligible(self) -> bool:
        """The resident engine can swap its drafter between requests (its INFO advertises draft_swap=1: the
        native Qwen single-conversation serve; multi-row engines and every other family keep the reload)."""
        eng = self.engine
        info = getattr(eng, "info", {}) or {}
        return bool(hasattr(eng, "command") and not getattr(eng, "multi", 0) and info.get("draft_swap") == 1)

    @staticmethod
    def _draft_target(cfg: dict) -> tuple[str, str, str, int]:
        """(kind, path, vocab, spec) the config's args draft with, for a DRAFT swap: the DF2P pack, the
        DFlash2 GGUF, the MTP pack dir (kind "none" with its path when --mtp-max-t 1 keeps drafting off -
        the MTP layer stays loaded so a later swap back needs no reload), or none without a drafter."""
        args = cfg.get("args") or []
        spec = models._int(models.flag(args, "--spec"), 0) or 0
        if models.flag(args, "--draft") == "dflash2":
            return ("dflash2", str(models.flag(args, "--draft-model") or ""),
                    str(models.flag(args, "--mtp-draft-vocab") or ""), spec)
        if models.flag(args, "--dflash"):
            return ("dflash", str(models.flag(args, "--dflash")), "", spec)
        if models.flag(args, "--mtp"):
            kind = "none" if models.flag(args, "--mtp-max-t") == "1" else "mtp"
            return (kind, str(models.flag(args, "--mtp")), "", spec)
        return ("none", "", "", spec)

    def _try_swap_draft(self, cfg: dict, target: tuple | None = None) -> bool:
        """Hot-swap the resident engine's drafter to `cfg`'s (between requests, under the FIFO; the base
        weights and the conversations' KV stay resident).  False - nothing sent, or the engine declined
        and rolled back - when the engine cannot swap to it (a wider verify window than it loaded, an old
        or multi-row engine): the caller then takes its usual reload/next-start path."""
        if not self._swap_eligible():
            return False
        kind, path, vocab, spec = target or self._draft_target(cfg)
        info = getattr(self.engine, "info", {}) or {}
        if isinstance(info.get("spec"), int) and spec > info["spec"]:
            return False   # (the verify window is sized at load; a wider one needs the reload)
        if kind != "none" and not path:
            return False
        line = "DRAFT\t" + kind + "\t" + path + (("\t" + vocab) if vocab else "")
        try:
            with self.fifo:   # (no request in flight: the engine answers between requests only)
                self.engine.command(line, "DRAFTED", timeout=180)
        except (ValueError, EngineDied) as e:
            print(f"[mntq] the in-engine draft swap was declined ({e}); it applies from the next start",
                  flush=True)
            return False
        if hasattr(self.engine, "set_hot_draft"):
            self.engine.set_hot_draft(hot_draft_from_cfg(cfg))
        print(f"[mntq] the drafter hot-swapped to {kind}{f' ({Path(path).name})' if path else ''}"
              " - the model stayed loaded", flush=True)
        return True

    def mtp_snapshot(self) -> dict | None:
        """The external-MTP build running now (or the last one), as the page polls it.  Its last output lines
        are included (like an add's), so the page can show the converter working, not just a spinner.  While
        the model reloads with the new drafter (stage "restarting"), the engine's own load snapshot rides
        along (`load`), so the dialog/page show the load bar moving instead of a frozen "Restarting…"."""
        with self._mtp_lock:
            if not self.mtp_job:
                return None
            out = dict(self.mtp_job)
            out["log"] = list(out.get("log") or [])[-12:]
        if out.get("stage") in ("restarting", "done"):
            out["load"] = load_snapshot(getattr(self.engine, "load_progress", None))
        return out

    def _mtp_set(self, **kw):
        with self._mtp_lock:
            if self.mtp_job is not None:
                self.mtp_job.update(kw)

    def _mtp_log(self, text: str):
        with self._mtp_lock:
            if self.mtp_job is not None:
                self.mtp_job["log"] = (self.mtp_job.get("log") or [])[-59:] + [text]

    def set_model_mtp(self, name, gguf) -> dict:
        """The Models page's MTP picker: build the pack's drafter from the external GGUF `gguf` (or, with None,
        revert to the model's in-file NextN block).  Validated here (a clear error, nothing built); the build
        itself runs in _mtp_run - the running model is unloaded first, then loaded again once it succeeds.  A
        ggml (Metal/CPU/Vulkan) model needs no build: _mtp_run points the engine at the chosen GGUF itself
        (MNTQ_GLM_MTP_FILE)."""
        p = self._model_path(name)
        cfg = models.read(p)
        if models.family(cfg) != "qwen":
            raise ValueError("an external MTP applies to a Qwen model (the native or ggml CPU/Metal/Vulkan builds)")
        is_ggml = models.ggml(cfg)
        pack = models.pack_of(cfg)
        if (pack is None or not pack.is_dir()) and not is_ggml:
            raise ValueError(f"{p.name}: its pack is not on this PC")
        files = models.model_gguf_files(cfg)
        if not files:
            raise ValueError(f"{p.name}: its config names no model file to check an MTP file against")
        if gguf:
            cand = Path(str(gguf)).expanduser()
            validate_external_mtp(files[0], cand)     # (a ValueError naming what does not match)
            external = True
        else:
            cand = next((f for f in files if gguf_has_mtp(f)), None)
            if cand is None:
                raise ValueError(f"{files[0].name}: no in-file NextN block to revert to")
            external = False
        self._restart_busy()
        with self._mtp_lock:
            if self.mtp_job and self.mtp_job.get("state") in ("starting", "working"):
                if (self.mtp_job.get("file") == p.name and self.mtp_job.get("path") == str(cand)
                        and self.mtp_job.get("external") == external):
                    return dict(self.mtp_job)   # (a duplicate submit - double click, retry: that build is the answer)
                raise ValueError(f"an MTP drafter is being built for {self.mtp_job.get('file')}; wait for it")
            self.mtp_job = {"file": p.name, "path": str(cand), "name": cand.name, "external": external,
                            "revert": not external, "state": "starting", "stage": "starting", "error": None,
                            "done": 0, "total": 0, "started": time.time(), "message": "", "log": []}
        threading.Thread(target=self._mtp_run, args=(p, pack, cand, external), daemon=True).start()
        return self.mtp_snapshot()

    def _mtp_run(self, p: Path, pack: Path, cand: Path, external: bool):
        """set_model_mtp's build, in its own thread: unload the running model cleanly (between requests),
        back the current <pack>/mtp up, build the new drafter beside it, swap it in, record the choice in
        the config (installer.mtp_external) and the pack marker, then load the model again if it was loaded."""
        was_loaded = False
        # (the resident native Qwen engine can hot-swap its MTP pack in place: build beside the running
        # model, swap the files under the FIFO, and swap the drafter in the engine - no unload, no reload)
        hot = bool(self._is_running(p) and self._swap_eligible())
        try:
            if self._is_running(p) and not hot:
                self._mtp_set(state="working", stage="stopping",
                              message="Stopping the model so its drafter files are free…")
                for _ in range(30):                   # (unload waits for no request in flight or queued)
                    r = self.unload()
                    if r == "unloaded":
                        was_loaded = True
                        break
                    if r == "not loaded":
                        break
                    if r == "unsupported":
                        raise ValueError("this engine cannot be stopped cleanly to rebuild its drafter")
                    self._mtp_set(message="The model is answering; it stops between requests…")
                    time.sleep(2)
                else:
                    raise ValueError("the model kept answering; try again when it is idle")
            if models.ggml(models.read(p)):
                # A ggml engine reads the chosen NextN GGUF itself (MNTQ_GLM_MTP_FILE): no converter, no pack
                # build - point its environment at the file (or drop it, back to the model file's own block).
                self._mtp_set(stage="applying", message="Pointing the engine at the chosen MTP file…" if external
                              else "Reverting to the model file's own NextN block…")
                cfg = models.read(p)
                env = dict(cfg.get("env") or {})
                for name in (*mntq_names.both_names("MNTQ_GLM_MTP_FILE"),
                             *mntq_names.both_names("MNTQ_GLM_MTP_DECODE"),
                             *mntq_names.both_names("MNTQ_GLM_NO_MTP")):
                    env.pop(name, None)
                env[mntq_names.shown("MNTQ_GLM_MTP_DECODE")] = "1"   # (mounting a drafter drafts with it)
                if external:
                    env[mntq_names.shown("MNTQ_GLM_MTP_FILE")] = str(cand)
                if env:
                    cfg["env"] = env
                else:
                    cfg.pop("env", None)
                inst = cfg.get("installer") if isinstance(cfg.get("installer"), dict) else {}
                if external:
                    inst["mtp_external"] = str(cand)
                else:
                    inst.pop("mtp_external", None)
                cfg["installer"] = inst
                models.write(p, cfg)
                if isinstance(self.engine, StrataEngine) and getattr(self.engine, "spawn", None):
                    # (the reload reuses the spawn captured at startup: refresh it from the config just
                    # written, so this reload gets MNTQ_GLM_MTP_FILE - or loses it on a revert)
                    self._refresh_spawn(cfg)
                if pack is not None and Path(pack).is_dir():
                    write_mtp_marker(Path(pack), cand, external)
                self._mtp_set(stage="done" if not was_loaded else "restarting",
                              message="Loading the model with the new MTP drafter…" if was_loaded
                              else "The new MTP drafter applies from its next start")
                if was_loaded:
                    with self.fifo:                       # (ensure_engine's caller holds the FIFO)
                        self.ensure_engine()
                    self._mtp_set(stage="done", message="The model is running with the new MTP drafter")
                self._mtp_set(state="success", error=None)
                print(f"[mntq] {p.name}: MTP now drafts from "
                      + (f"an external file ({cand.name})" if external else "the model file's own NextN block")
                      + ("" if was_loaded else " (applies from its next start)"), flush=True)
                return
            self._mtp_set(stage="building", message=f"Building the MTP drafter from {cand.name}…")
            tmp = pack / f"mtp.build-tmp-{os.getpid()}"
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
            proc = subprocess.Popen([sys.executable, str(ROOT / "tools" / "mtp_from_gguf.py"), "--gguf", str(cand),
                                     "--out", str(tmp)], cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    env={**os.environ, "PYTHONUNBUFFERED": "1"})
            last = ""
            for line in (proc.stdout or []):
                text = line.strip()
                if text:
                    last = text
                    self._mtp_log(text)
                m = model_add._EXPERTS.search(line)
                if m:
                    self._mtp_set(done=int(m.group(1)), total=int(m.group(2)))
            rc = proc.wait()
            if rc != 0 or not (tmp / "dense.txt").is_file():
                raise RuntimeError(last or f"mtp_from_gguf.py stopped (code {rc})")
            self._mtp_set(stage="applying", message="Putting the new drafter in place…")
            mtp_dir, backup, replaced = pack / "mtp", pack / "mtp-infile-backup", pack / "mtp-replaced"
            if mtp_dir.exists():                      # (the current drafter, kept to revert / restore from)
                if not backup.exists():
                    os.rename(mtp_dir, backup)
                else:
                    if replaced.exists():
                        shutil.rmtree(replaced, ignore_errors=True)
                    os.rename(mtp_dir, replaced)
            try:
                os.rename(tmp, mtp_dir)
            except OSError:
                for gone in (backup, replaced):       # (put the previous drafter back)
                    if gone.exists() and not mtp_dir.exists():
                        os.rename(gone, mtp_dir)
                        break
                raise
            if replaced.exists():
                shutil.rmtree(replaced, ignore_errors=True)
            cfg = models.read(p)
            args = models.set_flag(list(cfg.get("args") or []), "--mtp", str(mtp_dir))
            args = models.set_flag(args, "--mtp-max-t", "2")
            if not models.flag(args, "--spec"):
                args = models.set_flag(args, "--spec", "3")
            cfg["args"] = args
            inst = cfg.get("installer") if isinstance(cfg.get("installer"), dict) else {}
            if external:
                inst["mtp_external"] = str(cand)
            else:
                inst.pop("mtp_external", None)
            cfg["installer"] = inst
            models.write(p, cfg)
            self._refresh_spawn(cfg)   # (the reload below must run the flags just written, not the spawn's)
            write_mtp_marker(pack, cand, external)
            if hot:
                if self._try_swap_draft(cfg):
                    self._mtp_set(stage="done",
                                  message="The model is running with the new MTP drafter (hot-swapped, weights stayed loaded)")
                    self._mtp_set(state="success", error=None)
                    print(f"[mntq] {p.name}: MTP drafter now built from {cand.name} (hot-swapped, model stayed loaded)",
                          flush=True)
                    return
                was_loaded = True   # (declined: stop cleanly and take the reload path below)
                for _ in range(30):
                    if self.unload() in ("unloaded", "not loaded"):
                        break
                    time.sleep(2)
            self._mtp_set(stage="done" if not was_loaded else "restarting",
                          message="Loading the model with the new MTP drafter…" if was_loaded
                          else "The new MTP drafter applies from its next start")
            if was_loaded:
                with self.fifo:                       # (ensure_engine's caller holds the FIFO)
                    self.ensure_engine()
                self._mtp_set(stage="done", message="The model is running with the new MTP drafter")
            self._mtp_set(state="success", error=None)
            print(f"[mntq] {p.name}: MTP drafter now built from {cand.name}"
                  + ("" if was_loaded else " (applies from its next start)"), flush=True)
        except Exception as e:   # noqa: BLE001 - the page is told, and a stopped model is brought back below
            msg = str(e) or type(e).__name__
            print(f"[mntq] {p.name}: the MTP drafter was not changed: {msg}", flush=True)
            self._mtp_set(state="error", stage="error", error=msg, message=msg)
            if was_loaded:
                try:
                    with self.fifo:
                        self.ensure_engine()
                except Exception:   # noqa: BLE001 - the next request loads it again (ensure_engine)
                    pass

    def vision_snapshot(self) -> dict | None:
        """The image-encoder change running now (or the last one), as the page polls it."""
        with self._vision_lock:
            if not self.vision_job:
                return None
            out = dict(self.vision_job)
            out["log"] = list(out.get("log") or [])[-12:]
            return out

    def _vision_set(self, **kw):
        with self._vision_lock:
            if self.vision_job is not None:
                self.vision_job.update(kw)

    def _vision_log(self, text: str):
        with self._vision_lock:
            if self.vision_job is not None:
                self.vision_job["log"] = (self.vision_job.get("log") or [])[-59:] + [text]

    def _vision_vocab(self, cfg: dict, fam: str, cand: Path) -> str:
        """The GGUF `mntq-vision` reads beside the mmproj (`--model`): the metadata stub beside the encoder
        when this model's text file is a split/ple shard the encoder cannot read whole, else the config's own
        vision entry's, else - Qwen - the model's own GGUF, else a *vocab*.gguf beside the mmproj (GLM's
        encoder reads its vocabulary from one)."""
        have = next((str(cfg[key]["model"]) for key in ("vision", "vision_off")
                     if isinstance(cfg.get(key), dict) and cfg[key].get("model")), None)
        files0 = models.model_gguf_files(cfg)
        stub = Vision._stub_model(VEXE.parent, have or (str(files0[0]) if files0 else None), cand)
        if stub is not None:
            return str(stub)
        for key in ("vision", "vision_off"):
            v = cfg.get(key)
            if isinstance(v, dict) and v.get("model") and Path(str(v["model"])).is_file():
                return str(v["model"])
        files = models.model_gguf_files(cfg)
        if fam == "qwen" and files:
            return str(files[0])
        near = [f for f in sorted(cand.parent.glob("*vocab*.gguf")) + sorted(cand.parent.glob("*.gguf"))
                if f != cand]
        if near:
            return str(near[0])
        if files:
            return str(files[0])
        raise ValueError(f"{cand.name}: no vocabulary GGUF beside it (mntq-vision needs one: pass the model's own "
                         "GGUF, or a *vocab*.gguf in the same folder)")

    def _vision_build(self):
        """Compile the image encoder on a copy that was never built for one (build-vision/bin/mntq-vision), with the
        setup's own `mntq.py --build-vision --yes --no-start` entry point: its lines are streamed into this change's
        log as they arrive.  Raises RuntimeError carrying the last line when it does not end in a built encoder (a
        missing toolkit, cmake, or a failed compile)."""
        self._vision_log(f"building the image encoder: {VEXE}")
        proc = subprocess.Popen([sys.executable, str(ROOT / "mntq.py"), "--build-vision", "--yes", "--no-start"],
                                cwd=str(ROOT), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        last = ""
        for line in (proc.stdout or []):
            text = line.rstrip()
            if text.strip():
                last = text.strip()
                self._vision_log(text)
        rc = proc.wait()
        if rc != 0 or not VEXE.is_file():
            raise RuntimeError(last or f"the image encoder did not build (mntq.py exited with code {rc})")

    def set_model_vision(self, name, mmproj) -> dict:
        """The Models page's Images picker: point the model's image encoder at the mmproj GGUF `mmproj` (GLM and Qwen
        packs read pictures through mntq-vision - the ggml builds too, with the CPU encoder), or, with None, take the
        encoder off (text only).  Validated here (a clear error, nothing written); the change itself runs in _vision_run
        - the running model is unloaded first, then loaded again with the encoder."""
        p = self._model_path(name)
        cfg = models.read(p)
        fam = models.family(cfg)
        if fam not in ("glm", "qwen"):
            raise ValueError("an image encoder applies to a GLM or Qwen model; this engine reads pictures another way, "
                             "or reads text only")
        if mmproj:
            cand = Path(str(mmproj)).expanduser()
            validate_vision_mmproj(cand)                # (a ValueError naming what does not match)
            vocab = self._vision_vocab(cfg, fam, cand)  # (the encoder is compiled in _vision_run when it is missing)
            validate_mmproj_compat(cand, vocab)         # (its projector must land in this model's embedding width)
        else:
            cand, vocab = None, None
        self._restart_busy()
        with self._vision_lock:
            if self.vision_job and self.vision_job.get("state") in ("starting", "working"):
                if self.vision_job.get("file") == p.name and \
                        self.vision_job.get("path") == (str(cand) if cand else None):
                    return dict(self.vision_job)        # (a duplicate submit - that change is the answer)
                raise ValueError(f"an image encoder is being set for {self.vision_job.get('file')}; wait for it")
            self.vision_job = {"file": p.name, "path": str(cand) if cand else None,
                               "name": cand.name if cand else None, "off": cand is None,
                               "state": "starting", "stage": "starting", "error": None,
                               "started": time.time(), "message": "", "log": []}
        threading.Thread(target=self._vision_run, args=(p, cand, vocab), daemon=True).start()
        return self.vision_snapshot()

    def _vision_run(self, p: Path, cand: Path | None, vocab: str | None):
        """set_model_vision's change, in its own thread: compile the image encoder first when this copy has none (the
        model keeps answering while it builds), then unload the running model cleanly (between requests), write the
        config's "vision" entry (or move it to "vision_off", kept so Images can be switched on again), and load the
        model again if it was loaded."""
        was_loaded = False
        try:
            if cand and not VEXE.is_file():
                self._vision_set(state="working", stage="building",
                                 message="Building the image encoder (llama.cpp's mtmd: several minutes, once)…")
                self._vision_build()
            if self._is_running(p):
                self._vision_set(state="working", stage="stopping",
                                 message="Stopping the model so its image encoder can change…")
                for _ in range(30):                       # (unload waits for no request in flight or queued)
                    r = self.unload()
                    if r == "unloaded":
                        was_loaded = True
                        break
                    if r == "not loaded":
                        break
                    if r == "unsupported":
                        raise ValueError("this engine cannot be stopped cleanly to change its image encoder")
                    self._vision_set(message="The model is answering; it stops between requests…")
                    time.sleep(2)
                else:
                    raise ValueError("the model kept answering; try again when it is idle")
            self._vision_set(stage="applying",
                             message=f"Setting the image encoder to {cand.name}…" if cand
                             else "Taking the image encoder off…")
            cfg = models.read(p)
            args = [x for x in (cfg.get("args") or []) if x != "--vision"]
            if cand:
                # `gpu` drives mntq-vision's --gpu: CPU by default (Engine Settings -> Vision device switches
                # it to the GPU, where the engine lends it VRAM while a picture is read)
                cfg["vision"] = {"exe": str(VEXE), "mmproj": str(cand), "model": str(vocab), "gpu": False}
                cfg.pop("vision_off", None)
                args = args + ["--vision"]                 # (the engine's GENI requests, as the setup writes it)
                self._vision_log(f"vision.exe    = {VEXE}")
                self._vision_log(f"vision.mmproj = {cand}")
                self._vision_log(f"vision.model  = {vocab}")
            else:
                off = cfg.pop("vision", None)
                if isinstance(off, dict):
                    cfg["vision_off"] = off                # (kept, so Images can be switched on again)
            cfg["args"] = args
            models.write(p, cfg)
            self._refresh_spawn(cfg)   # (the reload below must run the flags just written, not the spawn's)
            self._vision_set(stage="done" if not was_loaded else "restarting",
                             message="Loading the model with the image encoder…" if was_loaded
                             else "The image encoder applies from the model's next start")
            if was_loaded:
                with self.fifo:                           # (ensure_engine's caller holds the FIFO)
                    self.ensure_engine()
                self._vision_set(stage="done", message="The model is running with the new image encoder")
            self._vision_set(state="success", error=None)
            print(f"[mntq] {p.name}: image encoder " + (f"set to {cand.name}" if cand else "taken off")
                  + ("" if was_loaded else " (applies from its next start)"), flush=True)
        except Exception as e:   # noqa: BLE001 - the page is told, and a stopped model is brought back below
            msg = str(e) or type(e).__name__
            print(f"[mntq] {p.name}: the image encoder was not changed: {msg}", flush=True)
            self._vision_set(state="error", stage="error", error=msg, message=msg)
            if was_loaded:
                try:
                    with self.fifo:
                        self.ensure_engine()
                except Exception:   # noqa: BLE001 - the next request loads it again (ensure_engine)
                    pass

    def dflash_snapshot(self) -> dict | None:
        """The DFlash2 drafter change running now (or the last one), as the page polls it.  While the
        model reloads with the new drafter (stage "restarting"), the engine's own load snapshot rides
        along (`load`), so the card/dialog show the load bar moving instead of a frozen "Restarting…"
        (like the external-MTP job's snapshot)."""
        with self._dflash_lock:
            if not self.dflash_job:
                return None
            out = dict(self.dflash_job)
            out["log"] = list(out.get("log") or [])[-12:]
        if out.get("stage") in ("restarting", "done"):
            out["load"] = load_snapshot(getattr(self.engine, "load_progress", None))
        return out

    def _dflash_set(self, **kw):
        with self._dflash_lock:
            if self.dflash_job is not None:
                self.dflash_job.update(kw)

    def _dflash_log(self, text: str):
        with self._dflash_lock:
            if self.dflash_job is not None:
                self.dflash_job["log"] = (self.dflash_job.get("log") or [])[-59:] + [text]

    def set_model_dflash(self, name, gguf) -> dict:
        """The Models page's Draft picker: point the model's DFlash2 drafter at the DF2P pack `gguf` (.pack ->
        --draft dflash2 --draft-model) or the legacy GGUF (.gguf -> --dflash), or, with None, drop the choice
        (the drafter found beside the model is used, if any). Validated here (a clear error, nothing written);
        the change itself runs in _dflash_run - the running model is unloaded first, then loaded again with
        the new file. Choosing a file switches the model to DFlash2 and runs it alone."""
        p = self._model_path(name)
        cfg = models.read(p)
        if models.family(cfg) != "qwen" or models.ggml(cfg):
            raise ValueError("a DFlash2 drafter applies to the native Qwen model (the CUDA / HIP engine)")
        if gguf:
            cand = Path(str(gguf)).expanduser()
            if not cand.is_file():
                raise ValueError(f"{cand}: not a file")
            if cand.suffix.lower() not in (".gguf", ".pack"):
                raise ValueError(f"{cand.name}: a DFlash2 drafter is a .pack (DF2P) or .gguf file")
        else:
            cand = None
        self._restart_busy()
        with self._dflash_lock:
            if self.dflash_job and self.dflash_job.get("state") in ("starting", "working"):
                if self.dflash_job.get("file") == p.name and \
                        self.dflash_job.get("path") == (str(cand) if cand else None):
                    return dict(self.dflash_job)        # (a duplicate submit - that change is the answer)
                raise ValueError(f"a DFlash2 drafter is being set for {self.dflash_job.get('file')}; wait for it")
            self.dflash_job = {"file": p.name, "path": str(cand) if cand else None,
                               "name": cand.name if cand else None, "off": cand is None,
                               "state": "starting", "stage": "starting", "error": None,
                               "started": time.time(), "message": "", "log": []}
        threading.Thread(target=self._dflash_run, args=(p, cand), daemon=True).start()
        return self.dflash_snapshot()

    def _dflash_run(self, p: Path, cand: Path | None):
        """set_model_dflash's change, in its own thread: unload the running model cleanly (between requests), write the
        config's --dflash (dropping --mtp so DFlash2 runs alone, and raising --spec to fit its block), and load the
        model again if it was loaded."""
        was_loaded = False
        hot = bool(self._is_running(p) and self._swap_eligible())   # (swap in place, no unload: see _mtp_run)
        try:
            if self._is_running(p) and not hot:
                self._dflash_set(state="working", stage="stopping",
                                 message="Stopping the model so its drafter can change…")
                for _ in range(30):                       # (unload waits for no request in flight or queued)
                    r = self.unload()
                    if r == "unloaded":
                        was_loaded = True
                        break
                    if r == "not loaded":
                        break
                    if r == "unsupported":
                        raise ValueError("this engine cannot be stopped cleanly to change its DFlash2 drafter")
                    self._dflash_set(message="The model is answering; it stops between requests…")
                    time.sleep(2)
                else:
                    raise ValueError("the model kept answering; try again when it is idle")
            self._dflash_set(stage="applying",
                             message=f"Setting the DFlash2 drafter to {cand.name}…" if cand
                             else "Using the DFlash2 drafter found beside the model…")
            cfg = models.read(p)
            args = cfg.get("args") or []
            for fl in ("--dflash", "--spec-draft-n-max", "--draft", "--draft-model", "--draft-conf",
                       "--mtp-draft-vocab", "--draft-tap", "--draft-fallback"):
                args = models.drop_flag(args, fl)
            if cand and cand.suffix.lower() == ".pack":
                # DF2P pack: --draft dflash2 runs alone by default (no MTP layer loaded) - so --mtp /
                # --mtp-max-t are stripped (their ~359 MiB goes to the expert cache; switching back to
                # MTP re-adds them from the pack's built drafter). The block is 8 rows; the window
                # is --spec = drafts + 1, and a newly chosen drafter starts at the default 3 drafts a
                # round (--spec 4; the Settings stepper can raise it to the whole block, 7).
                args = models.drop_flag(args, "--mtp")
                args = models.drop_flag(args, "--mtp-max-t")
                args = models.set_flag(args, "--draft", "dflash2")
                args = models.set_flag(args, "--draft-model", str(cand))
                vocab = models.qwen_draft_vocab_file(cfg)
                if vocab is not None:
                    args = models.set_flag(args, "--mtp-draft-vocab", vocab)
                args = models.set_flag(args, "--draft-conf", "0.7")
                args = models.set_flag(args, "--spec", 4)
                self._dflash_log(f"draft dflash2 pack = {cand}")
            elif cand:
                # DFlash2 runs alone: no MTP loaded beside it. A newly chosen drafter starts at the
                # default 3 drafts a round (--spec-draft-n-max 3, cumulative gate --draft-conf 0.7 in
                # draft_finish, verify window --spec 4 = 1 + 3 like the pack; the Settings stepper can
                # raise it to the whole block, 7 = the cap flag left out).
                args = models.drop_flag(args, "--mtp")
                args = models.drop_flag(args, "--mtp-max-t")
                args = models.set_flag(args, "--dflash", str(cand))
                args = models.set_flag(args, "--spec-draft-n-max", 3)
                args = models.set_flag(args, "--draft-conf", "0.7")
                spec = models.flag(args, "--spec")
                if not spec or int(spec) < 4:
                    args = models.set_flag(args, "--spec", 4)
                self._dflash_log(f"dflash = {cand}")
            cfg["args"] = args
            models.write(p, cfg)
            self._refresh_spawn(cfg)   # (the reload below must run the flags just written, not the spawn's)
            if hot:
                if self._try_swap_draft(cfg):
                    self._dflash_set(stage="done",
                                     message="The model is running with the new DFlash2 drafter (hot-swapped, weights stayed loaded)")
                    self._dflash_set(state="success", error=None)
                    print(f"[mntq] {p.name}: DFlash2 drafter "
                          + (f"set to {cand.name}" if cand else "back to the file beside the model")
                          + " (hot-swapped, model stayed loaded)", flush=True)
                    return
                was_loaded = True   # (declined: stop cleanly and take the reload path below)
                for _ in range(30):
                    if self.unload() in ("unloaded", "not loaded"):
                        break
                    time.sleep(2)
            self._dflash_set(stage="done" if not was_loaded else "restarting",
                             message="Loading the model with the new DFlash2 drafter…" if was_loaded
                             else "The DFlash2 drafter applies from the model's next start")
            if was_loaded:
                with self.fifo:                           # (ensure_engine's caller holds the FIFO)
                    self.ensure_engine()
                self._dflash_set(stage="done", message="The model is running with the new DFlash2 drafter")
            self._dflash_set(state="success", error=None)
            print(f"[mntq] {p.name}: DFlash2 drafter "
                  + (f"set to {cand.name}" if cand else "back to the file beside the model")
                  + ("" if was_loaded else " (applies from its next start)"), flush=True)
        except Exception as e:   # noqa: BLE001 - the page is told, and a stopped model is brought back below
            msg = str(e) or type(e).__name__
            print(f"[mntq] {p.name}: the DFlash2 drafter was not changed: {msg}", flush=True)
            self._dflash_set(state="error", stage="error", error=msg, message=msg)
            if was_loaded:
                try:
                    with self.fifo:
                        self.ensure_engine()
                except Exception:   # noqa: BLE001 - the next request loads it again (ensure_engine)
                    pass

    def turbo_info(self) -> dict:
        """The Turbo button: whether it is on, what switching it on changes in the engine's settings, and whether this
        server can start the engine again by itself.  A server with no run config (--config) has only the request-level
        half: the page's greedy decoding, thinking and prompts."""
        restarts = bool(os.environ.get("MNTQ_RESTART_ON_UPDATE"))
        if not self.config_path:
            return {"on": bool(getattr(self, "turbo_mem", False)), "engine": False, "plan": {}, "env": {},
                    "restarts": False, "family": None}
        cfg = models.read(Path(self.config_path))
        return {**models.turbo_info(cfg), "engine": True, "restarts": restarts,
                "restarting": getattr(self, "model_restart", None)}

    def set_turbo(self, on: bool) -> dict:
        """Turbo on or off.  The engine's part (models.turbo_enable / turbo_disable: the context, the expert skipping, the
        drafting, written into the run config) starts Mantiq again as a saved engine setting does, after the request in
        flight; nothing to restart where the engine already runs so (or without a run config)."""
        if not self.config_path:
            self.turbo_mem = bool(on)
            return self.turbo_info()
        p = Path(self.config_path)
        self._restart_busy()
        out = models.turbo_enable(p) if on else models.turbo_disable(p)
        restarts = swapped = False
        if out.get("swap") and not out.get("changed") and self._try_swap_draft(models.read(p)):
            swapped = True   # (Turbo's drafter change, hot-swapped like a Draft-chip change)
        else:
            if hasattr(self.engine, "set_hot_draft"):
                self.engine.set_hot_draft(hot_draft_from_cfg(models.read(p)))
            restarts = bool((out.get("changed") or out.get("swap")) and os.environ.get("MNTQ_RESTART_ON_UPDATE"))
            if restarts:
                self._restart_into(p, "settings")
        print(f"[mntq] Turbo {'on' if on else 'off'}: {p.name}" + (": Mantiq starts again" if restarts else
              " - the engine settings apply from its next start" if out["changed"] else " (the engine needs no restart)"),
              flush=True)
        return {**self.turbo_info(), "restarting_now": restarts, "changed": out["changed"], "swapped": swapped}

    def switch_model(self, name) -> dict:
        """The Models page's Switch: the config `name` becomes the most recently used one (a start without --config
        picks it), and when mntq.py started this server it ends with RESTART_EXIT after the request in flight, leaving
        mntq.py a note (models.SWITCH_FILE) to start that config, on this port."""
        p = self._model_path(name)
        if self._is_running(p) and hasattr(self.engine, "alive") and self.engine.alive():
            raise ValueError(f"{p.name} is the model running now")
        # (the running config with its engine unloaded: starting again with it loads it - the Models
        # page's card shows it as a normal model then, with Switch to this instead of an Unloaded pill)
        cfg = models.read(p)
        why = models.missing(cfg)                        # (mntq.py would stop at it: no model would run)
        if why:
            raise ValueError(f"{p.name} cannot start: {why} - run the setup again to repair it")
        self._restart_busy()
        if models.own_defaults(p):                       # (its model's own sampling and level, as the setup writes)
            print(f"[mntq] {p.name}: its model's own sampling and thinking level written into it", flush=True)
        os.utime(p)
        restarts = bool(os.environ.get("MNTQ_RESTART_ON_UPDATE"))
        if restarts:
            self._restart_into(p, "switch")
        print(f"[mntq] {p.name} is the model to start" + (": Mantiq starts again with it" if restarts else
              " next (a start without --config picks it)"), flush=True)
        return {"to": p.name, "model": cfg.get("model_name") or "", "restarts": restarts}

    def delete_model(self, name, files: bool = False, dry_run: bool = False, then=None) -> dict:
        """The Models page's Delete: the config `name` off the list (models.delete), with `files` what its setup
        downloaded for it as well.  Not while Mantiq starts again.  The model running: it is unloaded in place
        (the engine ends, its VRAM/RAM comes back, the load cancel holds so nothing auto-loads again), the active
        model state is cleared, and its files are deleted at once - no switch to another model, ever.  `then` is
        accepted for old callers and ignored.  dry_run: what would go (models.delete_plan), nothing deleted."""
        p = self._model_path(name)
        running = self._is_running(p)
        if getattr(self, "model_restart", None):
            raise ValueError("Mantiq is starting again; try again when it is done")
        if dry_run:
            return {"file": p.name, "running": running, **models.delete_plan(self.models_root(), p)}
        if running:
            return self._delete_running(p, files, then)
        out = models.delete(self.models_root(), p, bool(files))
        print(f"[mntq] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if files else
              " (its files stay)") + "".join(f"; {n} drafts with MTP now (its DFlash2 drafter was deleted)"
                                             for n in out["drafter_users"]), flush=True)
        return out

    def _delete_running(self, p: Path, files: bool, then=None) -> dict:
        """Deleting the model running now, in place: under the FIFO (the request in flight finishes, new ones
        wait behind us) the load cancel goes on first - so no request can reload it - the engine ends and the GPU
        gives its memory back, the vision encoder stops (it can hold the model's own files open), the active
        model state is cleared, and only then are the files deleted: the engine process is gone, so its Windows
        file locks are released and the delete cannot race them.  No other model is loaded, and none auto-loads
        after (the cancel holds until an explicit Load).  A failed file delete leaves the config on the list with
        the engine unloaded, which Load/switch brings back."""
        if files:                                        # (checked now: nothing is stopped for a refusal)
            plan = models.delete_plan(self.models_root(), p)
            if not plan["ok"]:
                raise ValueError(plan["why"])
        cfg = models.read(p)                             # (its name, for the page once the config is gone)
        root = self.models_root()
        with self.fifo:
            with self.status_lock:
                busy = bool(self.status.get("busy") or self.status.get("queued") or self.active)
            if busy:
                raise ValueError("a request is running or waiting: stop it, then delete the running model")
            self._load_cancelled = True                  # (no auto-reload from here on: ensure_engine refuses)
            eng = self.engine
            if eng is not None and hasattr(eng, "close") and hasattr(eng, "alive") and eng.alive():
                eng.close()
                eng.ended = True
                pid = getattr(getattr(eng, "proc", None), "pid", None)
                if pid is not None:
                    wait_gpu_release(pid)
            self.unloaded = True
            if getattr(self, "vision", None) is not None:
                try:
                    self.vision.close()
                except Exception:  # noqa: BLE001 - deleting anyway; a stuck encoder is ended with the server
                    pass
                with self.status_lock:
                    self.vision = None
            if root not in (ROOT, ROOT / "models_cfg"):
                self._models_root_override = root        # (the listing keeps finding this folder once cleared)
            self.config_path = None
            self.model = ""
            self.model_label = ""
            out = models.delete(root, p, bool(files))
        self.deleted = {**out, "model": cfg.get("model_name") or "", "quant": models.quant_label(cfg, p),
                        "time": time.time()}
        print(f"[mntq] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if files else
              " (its files stay)") + "; no model is loaded now", flush=True)
        return {**out, "running": False, "unloaded": True}

    def _stop_for_last(self, p: Path, files: bool):
        """The only model is being deleted: the note mntq.py reads - it stops, takes it off the list (with its files
        when asked), and starts again with nothing set up."""
        _, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        note = {"config": str(p.resolve()), "files": bool(files), "port": port, "why": "delete-last", "time": time.time(),
                "from": str(Path(self.config_path).resolve()) if self.config_path else "-"}
        (self.models_root() / models.SWITCH_FILE).write_text(json.dumps(note), encoding="utf-8")
        self.model_restart = {"to": None, "why": "delete-last", "started": time.time()}
        ev = self._new_restart_event()
        threading.Thread(target=self._restart_for_last, args=(ev,), daemon=True).start()

    def _restart_for_last(self, ev=None):
        time.sleep(0.5)                                  # (the answer to the page goes out first)
        with self.fifo:                                  # the request in flight finishes first
            if self._restart_aborted(ev):
                print("[mntq] the stop to delete the last model was cancelled from the dashboard", flush=True)
                return
            print("[mntq] stopping to delete the last model ...", flush=True)
            self.close_for_restart()
            os._exit(RESTART_EXIT)

    def finish_delete(self):
        """The model that ran before this start, deleted now that another one runs (the Models page deleted the
        running one: its note, models.DELETE_FILE, read once).  self.deleted says how it went, for the page."""
        note_path = self.models_root() / models.DELETE_FILE
        try:
            note = json.loads(note_path.read_text(encoding="utf-8"))
            note_path.unlink()
        except (OSError, ValueError):
            return
        p = Path(str(note.get("config") or ""))
        if (time.time() - float(note.get("time") or 0) > 900 or not p.is_file()
                or p.parent not in (self.models_root(), ROOT / "models_cfg")):
            return                                       # (stale, gone already, or not one of these configs)
        if self._is_running(p):                          # (the switch did not happen: it runs again)
            self.deleted = {"file": p.name, "error": "it is the model running now", "time": time.time()}
            print(f"[mntq] {p.name} not deleted: it is the model running now", flush=True)
            return
        try:
            out = models.delete(self.models_root(), p, bool(note.get("files")))
        except (OSError, ValueError) as e:
            self.deleted = {"file": p.name, "error": str(e), "time": time.time()}
            print(f"[mntq] {p.name} not deleted: {e}", flush=True)
            return
        self.deleted = {**out, "model": note.get("model") or "", "quant": note.get("quant") or "", "time": time.time()}
        print(f"[mntq] {p.name} deleted" + (f", and its files ({out['freed'] / 2**30:.1f} GB)" if out["files"] else
              " (its files stay)"), flush=True)

    def pull_slot(self):
        """The model download slot (serve/model_pull.py); MNTQ_PULL_COMMAND (a JSON list with {model}) replaces the
        setup's command - a test hook."""
        if self.puller is None:
            def command(ident, cfg):
                hook = os.environ.get("MNTQ_PULL_COMMAND")
                if not hook:
                    return model_pull.setup_command(ident, cfg)
                return [a.replace("{model}", ident) for a in json.loads(hook)]
            self.puller = model_pull.Puller(self.models_root(), command)
        return self.puller

    def pull_model(self, ident) -> dict:
        cfg = models.read(Path(self.config_path)) if self.config_path else None
        return self.pull_slot().start(ident, cfg).snapshot()

    def stt_slot(self):
        """The speech-to-text model download slot (serve/stt.py)."""
        if self.whisper_dl is None:
            self.whisper_dl = whisper_stt.WhisperDownload()
        return self.whisper_dl

    def stt_info(self) -> dict:
        """GET /api/stt/status (and /metrics' stt): the whisper binary, its models, any download running."""
        return {**whisper_stt.status(), "download": self.stt_slot().snapshot()}

    def add_slot(self):
        """The model-add slot (serve/model_add.py); MNTQ_ADD_COMMAND (a JSON list with {path}) replaces the setup's
        command - a test hook."""
        if self.adder is None:
            def command(path):
                hook = os.environ.get("MNTQ_ADD_COMMAND")
                if not hook:
                    return model_add.add_command(path)
                return [a.replace("{path}", str(path)) for a in json.loads(hook)]
            self.adder = model_add.Adder(self.models_root(), command)
        return self.adder

    def delete_installed(self, name) -> dict:
        """DELETE /api/delete and the Models page: the model's config and its own files (models.delete_plan
        never lists a file another config runs from).  The running model too (delete_model unloads it in
        place), but not during a download."""
        p = model_api.find_config(self.models_root(), name)
        if p is None:
            raise KeyError(name)
        if self.pull_slot().busy():
            raise ValueError("a model is downloading; delete when it is done")
        return self.delete_model(p.name, True)

    def model_listing(self) -> list:
        return models.listing(self.models_root(), self.config_path)["models"]

    def expires_at(self):
        limit = self.idle_limit()
        return (self.last_request_at or self.started_at) + limit if limit else None

    def delete_leftover(self, path) -> dict:
        """The Models page's files no model uses: one deleted (models.delete_leftover)."""
        out = models.delete_leftover(self.models_root(), path)
        print(f"[mntq] {out['deleted']} deleted ({out['freed'] / 2**30:.1f} GB): no model here used it", flush=True)
        return out

    def _restart_into(self, p: Path, why: str):
        _, port = getattr(self, "listen", None) or ("127.0.0.1", None)
        # "from" (the config running now): a switch cancelled while the next engine loads sends mntq.py back
        # to it (cancel_restart, phase "loading") - the note is how the two servers tell the wrapper.
        note = {"config": str(p.resolve()), "port": port, "why": why, "time": time.time(),
                "from": str(Path(self.config_path).resolve()) if self.config_path else "-"}
        (self.models_root() / models.SWITCH_FILE).write_text(json.dumps(note), encoding="utf-8")
        self.model_restart = {"to": p.name, "why": why, "started": time.time()}
        ev = self._new_restart_event()
        threading.Thread(target=self._restart_for_models, args=(p.name, why, ev), daemon=True).start()

    def _restart_for_models(self, name: str, why: str, ev=None):
        time.sleep(0.5)                                  # (the answer to the page goes out first)
        with self.fifo:                                  # the request in flight finishes first
            if self._restart_aborted(ev):
                print(f"[mntq] starting again with {name} was cancelled from the dashboard", flush=True)
                return
            print(f"[mntq] starting again with {name} ..." if why == "switch" else
                  f"[mntq] starting again with {name}'s new engine settings ...", flush=True)
            self.close_for_restart()
            os._exit(RESTART_EXIT)

    def _new_restart_event(self) -> threading.Event:
        """A fresh restart's own cancel event (cancel_restart sets the current one): a cancelled restart
        standing down late cannot abort the next restart started in its place."""
        ev = threading.Event()
        with self.status_lock:
            self._restart_event, self._restart_exiting = ev, False
        return ev

    def _restart_aborted(self, ev=None) -> bool:
        """Whether this restart was cancelled (cancel_restart), claimed under the lock so a cancel arriving
        as the exit begins still counts as too late, not as cancelled."""
        with self.status_lock:
            if ev is not None and ev.is_set():
                return True
            self._restart_exiting = True
            return False

    def cancel_restart(self) -> dict:
        """The load bar's Cancel, for a switch (or a settings/delete restart): abandon it and keep this model.

        Pending here (this server has not exited yet): flag the restart thread, clear the pending restart and
        its note - once the answer in flight finishes, the thread stands down and the model keeps running.
        Loading in the next server (this start was the switch's target: main set switch_from from mntq.py's
        note): leave a note naming no config, stop the loading engine, and end with RESTART_EXIT so mntq.py
        starts again with no model (the previous one already unloaded for the switch; loading it again is
        minutes nobody asked for).  Too late (already exiting, or simply running): say so."""
        with self.status_lock:
            if getattr(self, "_restart_exiting", False):
                return {"cancelled": False, "phase": "exiting"}
            pending = getattr(self, "model_restart", None)
            if pending:
                ev = getattr(self, "_restart_event", None)
                if ev is not None:
                    ev.set()
                self.model_restart = None
        if pending:
            try:
                (self.models_root() / models.SWITCH_FILE).unlink(missing_ok=True)
            except OSError:
                pass
            print("[mntq] the restart was cancelled from the dashboard; the model keeps running")
            return {"cancelled": True, "phase": "pending", "why": pending.get("why")}
        frm = getattr(self, "switch_from", None)       # (a config path, or "-" for a dashboard-only start)
        snap = load_snapshot(getattr(self.engine, "load_progress", None))
        if frm is not None and snap and snap["state"] in ("loading", "failed"):
            _, port = getattr(self, "listen", None) or ("127.0.0.1", None)
            own = str(Path(self.config_path).resolve()) if self.config_path else None
            # (no reload of the previous model: it already unloaded for the switch, and loading it again
            # takes minutes - cancelling settles on the dashboard with no model, started from Models)
            note = {"config": None, "from": own, "port": port, "why": "switch",
                    "time": time.time(), "cancelled": True}
            (self.models_root() / models.SWITCH_FILE).write_text(json.dumps(note), encoding="utf-8")
            proc = getattr(self.engine, "proc", None)
            if proc is not None:
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001 - already gone: the exit below is what matters
                    pass
            # (the exit is armed before anything else here: a print that blocks - stdout a full pipe, say -
            # must not be able to hold the response, or the exit, up with it)
            threading.Timer(0.6, lambda: os._exit(RESTART_EXIT)).start()   # (the answer to the page goes first)
            print("[mntq] the switch was cancelled from the dashboard while loading; "
                  "stopping with no model loaded ...")
            return {"cancelled": True, "phase": "loading"}
        phase = "loaded" if frm is not None and snap and snap["state"] == "done" else "running"
        print(f"[mntq] switch cancel refused (phase={phase}: switch_from={'yes' if frm is not None else 'no'}, "
              f"load={snap['state'] if snap else 'none'})", flush=True)
        return {"cancelled": False, "phase": phase}

    def cancel_load(self) -> dict:
        """The load bar's Cancel for an in-process Load (POST /models/load): stop the engine being started, so
        its start ends with no model loaded (the dashboard stays up; Load starts it again).  _load_cancelled
        keeps that ending from showing as a failed load's bar."""
        snap = load_snapshot(getattr(self.engine, "load_progress", None))
        proc = getattr(self.engine, "proc", None)
        if snap and snap["state"] == "loading" and proc is not None:
            self._load_cancelled = True
            try:
                proc.kill()
            except Exception:  # noqa: BLE001 - already gone: its start ends either way
                pass
            print("[mntq] loading the model was cancelled from the dashboard", flush=True)
            return {"cancelled": True, "phase": "loading"}
        return {"cancelled": False, "phase": (snap or {}).get("state") or "running"}

    def model_file(self) -> str | None:
        """The model the engine loads (About): the GGUF of a pack run, its folder otherwise. The path only - the
        dashboard names the model, it does not measure drives."""
        p = self.weights_file or self.model_dir
        return str(p) if p else None

    def _model_size_bytes(self) -> int | None:
        """The loaded model's total size in bytes, for the Monitor's tiering widget: cached per path,
        since /metrics polls it every second and the loaded model's files do not change.  Resolved from
        every place a config can name its weights, in order: the recorded weights file (a split GGUF's
        whole shard group), the engine spawn's file flags (--native/--gguf/-m/--model, split groups
        included), its --pack folder (a directory model's every file: EXL3/safetensors shards,
        experts.bin), and finally the model folder (load_total_bytes' files, else its GGUFs).  Relative
        paths resolve against the engine's working directory.  None when nothing is named (the mock)."""
        key = self.model_file()
        hit = getattr(self, "_model_bytes_cache", None)
        if hit and hit[0] == key:
            return hit[1]
        size = None
        args, cwd = [], None
        spawn = getattr(getattr(self, "engine", None), "spawn", None)
        if spawn and len(spawn) > 1:
            args = [str(a) for a in spawn[1] or []]
            cwd = spawn[2] if len(spawn) > 2 else None

        def located(raw):
            p = Path(raw)
            return p if p.is_absolute() or not cwd else Path(cwd) / p

        def flag_value(name):
            return args[args.index(name) + 1] if name in args[:-1] else None

        try:
            files = [self.weights_file] + [flag_value(n) for n in ("--native", "--gguf", "-m", "--model")]
            for raw in files:
                if not raw:
                    continue
                p = located(raw)
                if p.is_dir():
                    size = _dir_total_bytes(p)
                elif p.is_file():
                    size = _model_file_bytes(p)
                if size:
                    break
            if not size:
                pack = flag_value("--pack") or flag_value("--glm-pack")
                if pack:
                    d = located(pack)
                    size = _dir_total_bytes(d) if d.is_dir() else \
                        (_model_file_bytes(d) if d.is_file() else None)
            if not size and self.model_dir:
                d = Path(self.model_dir)
                if d.is_file():
                    size = _model_file_bytes(d)
                elif d.is_dir():
                    size = load_total_bytes(["--pack", str(d)]) or \
                        (sum(p.stat().st_size for p in d.glob("*.gguf")) or None)
        except (OSError, ValueError):
            size = None
        self._model_bytes_cache = (key, size)
        return size

    def _tier_cfg(self) -> dict:
        """The running config's manual-tiering fields (the Monitor card's echo), cached on the config
        file's mtime - /metrics polls this every second."""
        p = getattr(self, "config_path", None)
        if not p:
            return {}
        try:
            stamp = Path(p).stat().st_mtime
        except OSError:
            return {}
        hit = getattr(self, "_tier_cfg_cache", None)
        if hit and hit[0] == (p, stamp):
            return hit[1]
        cfg = models.read(Path(p)) or {}
        out = {k: cfg[k] for k in ("tier_mode", "manual_vram_target_gb", "manual_ram_target_gb") if k in cfg}
        self._tier_cfg_cache = ((p, stamp), out)
        return out

    def report(self) -> str:
        """A plain-text report for an issue (the dashboard's Copy report): versions, this PC, the engine's facts, the
        run config without its secrets, and the engine log's telling lines."""
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, st = tel.get("now") or {}, tel.get("static") or {}
        gib = lambda b: f"{b / 2**30:.1f} GB" if isinstance(b, (int, float)) else "?"  # noqa: E731
        import platform
        out = [f"Mantiq {MNTQ_VERSION or '?'} - report of {time.strftime('%Y-%m-%d %H:%M')}",
               f"System: {platform.platform()}, Python {platform.python_version()}",
               f"GPU: {st.get('gpu_name') or 'not readable'} ({gib(hw.get('gpu_mem_total'))} VRAM)",
               f"CPU: {st.get('cpu_name') or '?'}, {st.get('threads') or '?'} threads; RAM {gib(hw.get('ram_total'))}",
               f"Model: {self.model}" + (f" ({self.model_label})" if self.model_label else "") +
               f", context {self.engine.max_context}"]
        info = dict(getattr(self.engine, "info", {}) or {})
        if info:
            out.append("Engine: " + " ".join(f"{k}={v}" for k, v in sorted(info.items())))
        if self.config_path:
            try:
                cfg = json.loads(Path(self.config_path).read_text(encoding="utf-8-sig"))
                secret = re.compile(r"key|token|secret|password", re.I)
                env = {mntq_names.shown(k): ("***" if secret.search(k) else v) for k, v in (cfg.get("env") or {}).items()}
                out.append(f"Config: {Path(self.config_path).name}: args {' '.join(map(str, cfg.get('args') or []))}; "
                           f"gpu {cfg.get('gpu')}; env {json.dumps(env)}")
            except (OSError, ValueError):
                pass
        log = getattr(self.engine, "log_path", None)
        if log:
            try:
                with open(log, "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - (2 << 20)))
                    lines = f.read().decode("utf-8", "replace").splitlines()
                keep = [ln for ln in lines if REPORT_LINES.search(ln)]
                out += ["", f"Engine log ({log}), the telling lines of the last 2 MB:"] + keep[-150:]
            except OSError:
                pass
        return "\n".join(out) + "\n"

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip",
                                       busy=lambda: bool(self.active or self.status.get("busy") or self.status.get("queued")))
            if isinstance(self.engine, StrataEngine):
                self.engine.gpu_busy = self._gpu_busy     # the stall watchdog's third sign of work
        self.start_queue_watch()

    def touch_telemetry(self) -> None:
        """A request starts: the hardware sampler returns to its once-a-second pace now (an idle server samples slower)."""
        tel = getattr(self, "telemetry", None)
        if tel is not None:
            tel.touch()

    def start_queue_watch(self):
        """A queue that has stopped moving says so, every QUEUE_WARN_S, with what holds the engine and what is waiting:
        a FIFO place that is never given back (a request waiting on an engine line that never came, a place leaked by
        an error) makes every later request wait for ever, and until this line appeared nothing said anything - the
        server looked idle, the requests piled up, and none of them expired."""
        if getattr(self, "_queue_watch", None) is not None:
            return

        def loop():
            warned = 0.0
            while True:
                time.sleep(QUEUE_TICK_S)
                try:
                    oldest, waiting = self.fifo.oldest_wait(), self.fifo.waiting()
                except Exception:  # noqa: BLE001 - a diagnostic must never end the thread
                    continue
                if not waiting or oldest < QUEUE_WEDGED_S or time.monotonic() - warned < QUEUE_WARN_S:
                    continue
                warned = time.monotonic()
                with self.status_lock:
                    s = dict(self.status)
                    active = self.active
                doing = (f"a request is running ({s.get('phase') or 'working'}, {s.get('generated')} tokens so far)"
                         if s.get("busy") else "nothing is running")
                print(f"[mntq] WARNING: {waiting} request(s) have waited for the engine for up to {oldest:.0f} s and "
                      f"{doing}; {self.fifo.held_by()}, {active} request(s) counted active. A request that holds the "
                      f"engine and waits on it for ever stops every request behind it - STRATA_REQUEST_QUIET_S / "
                      f"STRATA_DRAIN_S bound those waits, so this line is what a wedged FIFO would look like. "
                      f"Queue state: GET /status, /metrics (queued, active).", flush=True)

        self._queue_watch = threading.Thread(target=loop, daemon=True, name="strata-queue-watch")
        self._queue_watch.start()

    def _gpu_busy(self) -> bool:
        """Any of the engine's GPUs busier than STALL_GPU_BUSY in the telemetry's last sample (one a second)."""
        now = self.telemetry.now
        utils = [g.get("util") for g in now.get("gpus") or []] or [now.get("gpu_util")]
        return any(isinstance(u, (int, float)) and u > STALL_GPU_BUSY for u in utils)

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds, summed over the requests decoding now.  0.0 while none is.
        Every reading is also the Monitor's live Decode figure, so one above the peak decode becomes the peak."""
        with self.status_lock:
            if not self.status.get("busy"):
                return 0.0
            now = time.time()
            rate = sum(r.tok_s(now) for r in self.current_requests)
            n = sum((r.samples[-1] if r.samples else r.base or (0, 0))[1] for r in self.current_requests)
            self._note_peak(rate, n, now)
            return rate

    def _note_peak(self, tok_s, tokens, when):
        """The Monitor's peak decode (status_lock held): the highest decode rate it has shown - a running answer's live
        rate or a finished answer's - rounded as shown (0.1 tok/s), once the answers hold PEAK_MIN_TOKENS tokens."""
        tok_s = round(tok_s or 0.0, 1)
        peak = self.totals.get("peak_decode")
        if tok_s > 0 and tokens >= PEAK_MIN_TOKENS and (peak is None or tok_s > peak["tok_s"]):
            self.totals["peak_decode"] = {"tok_s": tok_s, "tokens": tokens, "time": when}

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            s = dict(self.status)
            r = self.latest_request if self.latest_request in self.current_requests else None
        if not s.get("busy") or r is None:
            return 0.0
        return s["generated"] / max(1e-6, time.time() - r.first_token)

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.latest_request not in self.current_requests
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        rate = self._tok_s()                            # (first: a live rate above the peak is the peak in `totals`)
        with self.status_lock:
            s = dict(self.status)
            answering = self.latest_request in self.current_requests
            hist = list(self.history)
            totals = dict(self.totals)
            guard = dict(self.loop_guard_counts, on=bool(self.loop_guard))   # (what the loop guard did since start)
            active = self.active
            writing = len(self.current_requests)        # (of the active ones, those past their prompt)
            spec_off = bool(self.current_requests) and all(r.spec_off for r in self.current_requests)
        now = time.time()
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and not answering:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        else:
            state = "unloaded" if self.unloaded else "idle"
        live = {"state": state, "queued": s.get("queued", 0), "active": active,   # (answering at once: --parallel)
                "writing": writing, "spec_off": spec_off,   # (the request(s) running asked for no drafting)
                "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(rate, 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress[0], progress[1]
        # the prompt the conversation cache already held (the Monitor's Context bar), from the engine's PP lines
        live["prompt_reused"] = progress[2] if s.get("busy") and progress and len(progress) > 2 else None
        engine = {"model": self.model, "model_label": self.model_label, "max_context": self.engine.max_context,
                  "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {}), "mntq_version": MNTQ_VERSION,
                  "trained_context": self.trained_context,
                  **({"dspark": self.dspark} if self.dspark is not None else {})}
        # the drafters on (empty: drafting is off): the Monitor's Speculation says "off", or the draft acceptance
        engine["speculation"] = speculation_modes(engine, lookup=self.lookup)
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        # the GLM engine's expert tiers (STAT lines): the latest reading and the recent series for the sparklines
        tiers = None
        stat = getattr(self.engine, "stat", None)
        if stat:
            sh = list(getattr(self.engine, "stat_history", []) or [])
            tiers = {"now": stat, "history": {k: [s.get(k) for s in sh] for k in
                                              ("tok_s", "ms_tok", "vram_hit", "ram_fetch", "disk", "promo",
                                               "cpu", "ram", "disk_mb", "engram_ms")}}   # (the last four: DeepSeek's)
        hw = dict(tel["now"])
        cards = hw.pop("vram", None)                      # (each card's processes: for the GPU map only)
        gmap = self._gpu_map(cards)
        # the tiering widget's join-up (serve/memory_tiers.py): INFO + STAT + GPU map + hardware,
        # read-only counters only - nothing here touches the engine's decode loop
        tiers_fill = memory_tiers.build({**engine, **dict(getattr(self.engine, "tier_facts", {}) or {})}, stat, gmap, hw, self._model_size_bytes(),
                                        loaded=(not self.unloaded and bool(self.engine.max_context)), now=now)
        tiers_fill.update(self._tier_cfg())   # (the saved manual split, echoed for the Monitor card)
        return {"engine": engine, "live": live, "tiers": tiers, "memory_tiers": tiers_fill, "gpu_map": gmap,
                "requests": hist[::-1][:None if all_requests else 12],
                "requests_kept": len(hist), "totals": totals, "loop_guard": guard, "hardware": hw,
                "sessions": self.sessions.stats() if getattr(self, "sessions", None) is not None else None,
                "hardware_static":
                tel["static"], "history": tel["history"], "time": now, "reload": reload, "load": self.load_info(),
                "add": self.add_slot().snapshot(),        # (a model being added: the same bar, on every page)
                "model_file": self.model_file(),
                "savings": self.savings.summary() if self.savings is not None else None,
                "stt": self.stt_info()}                   # (speech-to-text readiness: the mic button's hint)

    def _gpu_map(self, cards):
        """What fills each GPU (serve/gpu_map.py): the engine's VRAM lines and NVML's cards, with the engine's and the
        vision encoder's processes told apart from other programs; None for an engine without VRAM lines."""
        report = getattr(self.engine, "vram", None)
        if not report:
            return None
        proc = getattr(self.engine, "proc", None)
        v = self.vision
        vproc = getattr(v, "proc", None) if v is not None else None
        lent = v is not None and getattr(v, "lend", None) is not None and (vproc is not None or getattr(v, "owed", False))
        listed = {pid for c in cards or [] for pid in c.get("procs") or {}}
        return gpu_map.view(report, cards, nvml_pids(proc.pid if proc is not None else None, listed),
                            nvml_pids(vproc.pid if vproc is not None else None, listed), lent)

    # the GLM engine's live STAT values (StrataEngine._parse_stat) exported as gauges: key -> help
    PROM_STAT = {"tok_s": "Decode rate over the running request, tokens/s",
                 "draft_rounds": "DSpark draft calls in the current decode interval (all requests with parallel serving)",
                 "draft_ms": "DSpark drafter measured host time in the current decode interval, ms",
                 "verify_ms": "DSpark verification forward measured host time in the current decode interval, ms",
                 "vram_hit": "Share of the routed experts found in VRAM (0..1)",
                 "ram_fetch": "Experts a token read from the RAM tier",
                 "disk": "Experts a token read from the SSD",
                 "promo": "Experts a token promoted into VRAM",
                 "cpu": "Experts a token computed on the CPU lane (DeepSeek)",
                 "disk_mb": "MB a token the storage read (DeepSeek, Linux)",
                 "engram_ms": "The n-gram memory's (Engram) read time a token, ms (DeepSeek)",
                 "eg_cache_rows": "Engram rows held in the host cache",
                 "eg_cache_cap": "Engram host cache capacity, rows",
                 "eg_cache_row_bytes": "Engram host cache payload bytes per row",
                 "eg_lookup_rows": "Consumer Engram row lookups since engine start",
                 "eg_lookup_hits": "Consumer Engram row lookups served without a file read since engine start",
                 "eg_lookup_reads": "Consumer Engram on-demand file reads since engine start (prefetch reads are separate)",
                 "slot_ram": "Parked DeepSeek conversations held in RAM",
                 "slot_disk": "Parked DeepSeek conversations held in the slot folder",
                 "slot_ram_bytes": "Parked DeepSeek conversation payload bytes in RAM",
                 "slot_ram_cap": "Parked DeepSeek conversation RAM budget, bytes; 0 means count-limited only",
                 "vram_used": "Expert slots in use in VRAM", "vram_slots": "Expert slots in VRAM",
                 "ram_used": "Expert slots in use in RAM", "ram_slots": "Expert slots in RAM"}
    PROM_STAT_COUNTERS = {"eg_lookup_rows", "eg_lookup_hits", "eg_lookup_reads"}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the requests and the engine's expert tiers as
        mntq:*."""
        with self.status_lock:
            s, t, active = dict(self.status), dict(self.totals), self.active
            guard = dict(self.loop_guard_counts)
        stat = dict(getattr(self.engine, "stat", None) or {})
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the kept conversation already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s",
             prompt_n / prompt_s if prompt_s else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s",
             t["output_tokens"] / decode_s if decode_s else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", max(active, int(bool(s.get("busy"))))),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("mntq:requests_total", "counter", "Requests finished", t["requests"]),
            ("mntq:decode_peak_tokens_seconds", "gauge",
             f"The fastest answer's generation throughput in tokens/s ({PEAK_MIN_TOKENS} tokens or more)",
             (t.get("peak_decode") or {}).get("tok_s") or 0),
            ("mntq:engine_alive", "gauge", "1 while the engine process runs",
             int(self.engine.alive()) if hasattr(self.engine, "alive") else 1),
            ("mntq:loop_guard_detected_total", "counter", "Loops the loop guard saw in answers", guard["detected"]),
            ("mntq:loop_guard_penalised_total", "counter",
             "Loops broken by dropping the repeats and a short repetition penalty", guard["penalised"]),
            ("mntq:loop_guard_thinking_closed_total", "counter", "Loops in the thinking that closed it",
             guard["thinking_closed"]),
            ("mntq:loop_guard_stopped_total", "counter", "Answers the loop guard ended (a loop that came back)",
             guard["stopped"]),
            ("mntq:loop_guard_tool_repeats_total", "counter",
             "Tool calls made again and again with the same result that got a note after them", guard["tool_repeats"]),
            ("mntq:loop_guard_tool_blocked_total", "counter",
             "Tool calls the loop guard did not let out (made again after its notes)", guard["tool_blocked"]),
            ("mntq:loop_guard_kept_going_total", "counter",
             "Answers that would have ended the turn with nothing in a conversation that repeats itself, kept going",
             guard["kept_going"]),
            ("mntq:loop_guard_collapsed_total", "counter",
             "Prompts the loop guard left the model's repeats out of (a conversation that repeats itself)",
             guard["collapsed"]),
        ]
        # outcomes, output-length bins, sessions and prefix reuse (serve/sessioncache.py): the delivered
        # reuse and its prediction are counted over the same cohort (requests the engine answered), so
        # their ratio to prefix_prompt_tokens_total is the cache's keep rate, and predicted > delivered
        # is what checkpoint eviction lost
        _oc = t.get("outcomes") or {}
        _ol = t.get("outlen") or {}
        _ss = self.sessions.stats() if getattr(self, "sessions", None) is not None else {}
        rows += [
            ("mntq:requests_completed_total", "counter", "Counted requests the engine answered", _oc.get("completed", 0)),
            ("mntq:requests_cancelled_total", "counter", "Counted requests the client left before an answer", _oc.get("cancelled", 0)),
            ("mntq:requests_failed_total", "counter", "Counted requests that never answered and were not cancelled", _oc.get("failed", 0)),
            ("mntq:outlen_short_total", "counter", "Requests signalling a short answer (tool call or a cap under 500)", _ol.get("short", 0)),
            ("mntq:outlen_long_total", "counter", "Requests signalling a long reasoning answer", _ol.get("long", 0)),
            ("mntq:outlen_unknown_total", "counter", "Requests with no output-length signal", _ol.get("unknown", 0)),
            ("mntq:prefix_predicted_reused_tokens_total", "counter",
             "Prompt tokens a finished prompt already held (block index, before the engine ran)", _ss.get("predicted_reused_tokens", 0)),
            ("mntq:prefix_delivered_reused_tokens_total", "counter",
             "Prompt tokens the engine's conversation cache held, same cohort", t["reused"]),
            ("mntq:prefix_prompt_tokens_total", "counter",
             "Prompt tokens of the requests the prediction was scored on", _ss.get("prompt_tokens", 0)),
            ("mntq:prefix_blocks_indexed", "gauge", "Finished-prompt prefix blocks in the prediction index", _ss.get("prefix_blocks", 0)),
            ("mntq:sessions_active", "gauge", "Tracked agent sessions", _ss.get("sessions", 0)),
            ("mntq:sessions_inflight", "gauge", "Tracked sessions with a request running", _ss.get("in_flight", 0)),
        ]
        rows += [(f"mntq:engine_{k}", "counter" if k in self.PROM_STAT_COUNTERS else "gauge", h, stat[k])
                 for k, h in self.PROM_STAT.items()
                 if isinstance(stat.get(k), (int, float)) and not isinstance(stat.get(k), bool)]
        for category, values in (("cache", self.responses.stats()), ("jobs", self.response_jobs.stats())):
            gauges = {"entries", "blocks", "bytes", "inflight_bytes", "peak_inflight_bytes", "max_entries",
                      "max_bytes", "ttl_s", "records", "running", "queued", "event_bytes", "readers"}
            rows += [(f"mntq:responses_{category}_{key}", "gauge" if key in gauges else "counter",
                      f"Responses {category} {key}", value) for key, value in values.items()]
        out = "".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                      for name, kind, help_, value in rows)
        # TTFT as a histogram (buckets stored per-edge, emitted cumulative as Prometheus expects)
        _bk = t.get("ttft_buckets") or [0] * (len(TTFT_BUCKETS_S) + 1)
        hist = ["# HELP mntq:ttft_seconds Time from the engine turn to the first token, answered requests\n",
                "# TYPE mntq:ttft_seconds histogram\n"]
        _cum = 0
        for _i, _edge in enumerate(TTFT_BUCKETS_S):
            _cum += _bk[_i] if _i < len(_bk) else 0
            hist.append(f'mntq:ttft_seconds_bucket{{le="{_edge:g}"}} {_cum}\n')
        hist.append(f'mntq:ttft_seconds_bucket{{le="+Inf"}} {t.get("ttft_count", 0)}\n')
        hist.append(f"mntq:ttft_seconds_sum {t.get('ttft_sum_s', 0.0)}\n")
        hist.append(f"mntq:ttft_seconds_count {t.get('ttft_count', 0)}\n")
        return out + "".join(hist)

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            active = self.active
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}
        places = max(1, int(getattr(self.engine, "multi", 0) or 0))   # requests the engine answers at once

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        return {
            "service": "mntq", "model": self.model,
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": places, "requested": places},   # more than that wait their turn
            "dialects": ["/v1/chat/completions", "/v1/responses", "/v1/messages"],
            "responses": {"cache": self.responses.stats(), "jobs": self.response_jobs.stats(),
                          "structured_outputs": {"mode": "validate-before-publish", "schema_draft": "2020-12",
                                                 "constrained_decoding": False}},
            "vision": {"enabled": images, "available": images,
                       "error": None if images or (getattr(self.engine, "info", {}) or {}).get("vision") != "off"
                       else "the model's vision tower did not load (the server's log says why)"},
            # (a Windows APU: Windows' commit - the page file - kept experts off the GPU; either engine's NOTE says so)
            "memory_note": (lambda i: None if not i.get("gpu_commit_capped_gb") else
                            f"{i['gpu_commit_capped_gb']} GB of experts stay off the GPU: Windows' page file is too small; "
                            f"a page file of {i.get('pagefile_hint_gb')} GB keeps them on the GPU")(
                                getattr(self.engine, "info", {}) or {}),
            "activity": {"requests": totals["requests"] + max(int(busy), active),
                         "in_flight": max(int(busy), active) + int(s.get("queued") or 0),
                         # the FIFO's state: a queue whose first waiter is old while nothing runs is stuck, not busy
                         "queue": {"waiting": int(s.get("queued") or 0),
                                   "first_waited_s": round(self.fifo.oldest_wait(), 1),
                                   "places": self.fifo.capacity},
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}

    @staticmethod
    def _looks_like_compaction(messages) -> bool:
        """A request whose job is a summary, not a tool call (a harness's compaction): the operator's
        forced tool choice must never turn it into a tool call - forced calls in a greeting loop filled
        the context here, and the summariser then followed suit with another call ("Compaction produced
        no summary")."""
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if isinstance(c, str):
                text = c
            elif isinstance(c, list):
                text = " ".join(p.get("text", "") if isinstance(p, dict) else "" for p in c)
            else:
                continue
            low = text.lower()
            if "compaction" in low or "summarize the conversation" in low or "summarise the conversation" in low or \
                    "consolidated summary" in low or "required summary template" in low or \
                    "update the existing checkpoint" in low:
                return True
        return False

    @classmethod
    def _compaction_turn(cls, messages) -> bool:
        """Whether this request's own last turn asks for a compaction summary (not merely a compaction instruction
        earlier in the history: the harness step policy must keep applying to tool continuations after one)."""
        last = messages[-1] if messages else None
        return bool(isinstance(last, dict) and last.get("role") == "user" and cls._looks_like_compaction([last]))

    def prepare(self, messages, tools, kwargs, max_new=None, cancel=None, guard=None, api=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  A tool_choice that requires a call ("_force_tool": "" any, else the tool's name)
        starts the answer with the call's opening, thinking off; that text goes back in kwargs["_prefill"] for run().
        With the loop guard (`guard`, else the server's) a tool call the model keeps making with the same result gets
        a note after that result (_tool_repeat); one it made again after TOOL_NUDGES such notes is blocked in this
        answer (kwargs["_blocked"] for run(), _block_suffixes); and in a conversation that repeats itself an answer
        may not end the turn short (kwargs["_blocked"]["_keep"], _keep_suffix)."""
        on = self.loop_guard if guard is None else guard
        blocked = loop_guard.tool_blocked(messages) if on else {}
        looping = bool(blocked) or bool(on and loop_guard.echoes(messages))
        asked = messages                            # (the request's own, before the prompt leaves anything out)
        if on:
            noted = self._tool_repeat(messages)
            if blocked and len(noted) == len(messages) and messages and messages[-1].get("role") == "user" \
                    and loop_guard.go_on(messages[-1]):     # "continue": which calls stay blocked, said at once
                noted = messages + [{"role": "user", "content": loop_guard.blocked_note(blocked)}]
            messages = self._scrub_degenerate(self._collapse(messages) + noted[len(messages):])
        given, force = kwargs, kwargs.get("_force_tool")
        # the client's own thinking flag, before any policy below decides for itself (the head-stabiliser only
        # rewrites a flip the CLIENT asked for - an operator's MNTQ_HARNESS_STEP_THINK=0 keeps its plain off)
        client_off_think = kwargs.get("enable_thinking") is False
        req_budget = given.pop("_think_budget_req", None)
        if isinstance(req_budget, int) and not isinstance(req_budget, bool) and req_budget > 0:
            given["_think_req"] = req_budget           # (a client's numeric thinking budget: a cap on the reasoning)
        kwargs = {k: v for k, v in kwargs.items() if k not in ("_force_tool", "_think_req", "_act_suffix")}
        if harness_stable_head() and \
                not getattr(self.template, "deepseek", False) and not getattr(self.template, "minimax", False) and \
                "Reasoning effort is set to" in (getattr(self.template, "source", "") or ""):
            # the head-stabiliser, effort-level half: the template writes the client's effort LEVEL into the
            # system prompt's first line ("...set to high/low."), so two consecutive requests at different
            # levels (a harness session low, the web chat high - or a harness flipping mid-session) diverged
            # at token ~9 every turn and the engine re-read the whole conversation from the root checkpoint.
            # The level is dropped from the render on every request: the head always renders the run
            # config's effort (filled in below) or the template default, and how long the model actually
            # thinks is governed by the decode-time budgets (_think_req / the harness caps), which a numeric
            # client budget still sets.  The requested LEVEL is mapped onto that same budget channel below,
            # so switching high/low (UI picker included) still changes how long the model thinks - never
            # what the prompt says.  Only where the template actually renders that line (DeepSeek and
            # MiniMax encode effort outside this template path and keep theirs).
            budget = effort_budget(kwargs.get("reasoning_effort")) or effort_budget(kwargs.get("effort_name"))
            if budget and kwargs.get("enable_thinking") is not False:
                prev = given.get("_think_req")
                if not isinstance(prev, int) or isinstance(prev, bool) or prev <= 0:
                    given["_think_req"] = budget
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("effort_name", None)
        if force is None and tools and not self._looks_like_compaction(messages):
            # the operator's forced tool choice (run config / MNTQ_FORCE_TOOL_CHOICE): a client's own
            # choice - required, a named function, or "none" (which stripped the tools above, so this
            # never fires) - always wins; a named forced tool must be one this request declared.
            # Only mid-loop, though: a tool result is already in the history. A fresh chat's first turn
            # ("hello") stays free to answer in text - forcing it produced a shell call, then forced
            # calls all the way down until compaction failed (2026-12-13 12:53 retry).
            forced = getattr(self, "force_tool_choice", None)
            if forced and any(isinstance(m, dict) and m.get("role") == "tool" for m in messages):
                if forced == "required":
                    force = ""
                else:
                    declared = {t.get("name") if isinstance(t, dict) else None for t in tools}
                    declared |= {((t.get("function") or {}).get("name") if isinstance(t, dict) else None) for t in tools}
                    if forced in declared:
                        force = forced
        if getattr(self, "harness_anti_loop", True) and tools and force is None and \
                harness_request(tools, {"_api": api}) and not self._looks_like_compaction(messages):
            # the anti-loop guard (anti_loop_plan): past max_probe_loops consecutive probe-only turns the
            # model is circling instead of working - nudge it at the tail (prefix cache untouched: only the
            # tail grows), or past one more probe open the turn with a declared edit/write call outright
            plan = anti_loop_plan(asked, tools, getattr(self, "max_probe_loops", 3))
            if plan is not None:
                if plan[0] == "force":
                    force = plan[1]
                    print(f"[harness-guard] {plan[2]} consecutive probe calls without an edit -> opening the "
                          f"{plan[1]} tool call", flush=True)
                else:
                    messages = messages + [{"role": "user", "content": plan[1]}]
                    print(f"[harness-guard] {plan[2]} consecutive probe calls without an edit -> injecting "
                          "edit steering nudge", flush=True)
        if client_off_think and force is None and harness_request(tools, {"_api": api}) and harness_stable_head():
            # the head-stabiliser (HARNESS_OFF_THINK above): the client asked for no thinking, but the template
            # writes that flag into the FIRST line of the system prompt, so a harness that flips it between its
            # requests rewrote the cacheable prefix every turn and the engine re-read the whole conversation.
            # Drop the flag from what is rendered (the head keeps the session's normal effort) and close the
            # reasoning promptly through the engine's decode-time budget instead - the same brief-not-off policy
            # the step budget uses.  A forced prefill (force set) keeps thinking off: its call opening closes the
            # reasoning in the prompt itself.  A compaction turn keeps it too - it rewrites the history anyway.
            kwargs = {k: v for k, v in kwargs.items() if k != "enable_thinking"}
            prev = given.get("_think_req")
            given["_think_req"] = HARNESS_OFF_THINK if not isinstance(prev, int) or isinstance(prev, bool) \
                or prev <= 0 else min(prev, HARNESS_OFF_THINK)
        if force is not None and tools:
            # Keep the head stable: the template writes the effort flag into the system prompt's first
            # line, so setting enable_thinking=False here flipped it ("off" vs the session's effort) and
            # the engine diverged at token ~9, pinned its restore at the root checkpoint and re-read the
            # whole conversation every turn. The forced prefill closes the reasoning instead (its think-close
            # prefix below, in the prefill text the client never re-sends).
            kwargs.pop("enable_thinking", None)
            if kwargs.get("reasoning_effort") == "off":
                kwargs.pop("reasoning_effort", None)
        if self._looks_like_compaction(messages) and "enable_thinking" not in kwargs and \
                "reasoning_effort" not in kwargs:
            # a compaction summary is written, not thought out: with the run config's thinking level
            # (xhigh here - OpenCode sends no effort on these requests) the model can burn the whole
            # output cap inside <think> and the summary never starts ("Compaction summary reached the
            # output token limit", seen repeatedly 2026-12-13). Thinking off unless the client
            # explicitly asked for an effort.  Written as the flag, that renders "off" into the head's
            # effort line and diverges at token ~9 from every checkpoint - a 62,800-token compaction
            # prompt then full-prefills from zero (seen live 2026-12-22).  Where the stable head applies,
            # carry the brief thinking through the decode budget instead and keep the head (and the
            # whole prefix cache) intact.
            if harness_stable_head() and not getattr(self.template, "deepseek", False) and \
                    not getattr(self.template, "minimax", False) and \
                    "Reasoning effort is set to" in (getattr(self.template, "source", "") or ""):
                prev = given.get("_think_req")
                given["_think_req"] = HARNESS_OFF_THINK if not isinstance(prev, int) or isinstance(prev, bool) \
                    or prev <= 0 else min(prev, HARNESS_OFF_THINK)
            else:
                kwargs["enable_thinking"] = False
        if harness_request(tools, {"_api": api}) and tool_continuation(asked) and \
                not self._compaction_turn(asked):
            # The thinking allowance belongs to the task, not to every tool step: a harness sends each tool result
            # back as its own request, so a budget per request let Pi think 5999 tokens again after every call
            # (think, tool, think, tool - a minute of reasoning per step).  The turn that starts the task still
            # thinks (up to the harness cap); a turn that follows a tool result thinks only briefly (the step
            # budget), then must act.  Brief-and-in-the-thinking-channel, not off: with thinking off the model
            # reasons in its answer text instead, unbounded, and never calls the tool.  MNTQ_HARNESS_STEP_THINK=N
            # sets the step budget; 0 turns thinking off on follow-ups.
            step = harness_step_think()
            if step is not None:
                if step > 0:
                    prev = given.get("_think_req")
                    given["_think_req"] = step if not isinstance(prev, int) or isinstance(prev, bool) \
                        or prev <= 0 else min(prev, step)
                    if force is None:
                        kwargs.pop("enable_thinking", None)   # (thinking on, briefly: a client's own "off" stands
                        # down here too - the step budget, not the client, bounds this turn's reasoning)
                else:
                    kwargs["enable_thinking"] = False
        if self.default_effort and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            kwargs = {**kwargs, **(deepseek_effort_kwargs(self.default_effort) if getattr(self.template, "deepseek", False)
                                  else effort_kwargs(self.default_effort))}   # the run config's thinking level
        prefill = ""
        if force is not None and tools:
            # GLM's form opens with the tool's name, Qwen's with <function=NAME>, DeepSeek's DSML with its calls block
            glm_calls = "<arg_key>" in self.template.source
            name = force
            if not name:
                # tool_choice required/any: opening the call with no name leaves a weak model inventing the
                # function name (seen live on qwen35moe: "Thinking about it." arrived as the name, which no
                # harness can run).  Open with the first declared tool's name instead - a valid name is then
                # already in the prompt and the model only writes parameters.
                name = next((t.get("name") or (t.get("function") or {}).get("name") for t in tools
                             if isinstance(t, dict) and (t.get("name") or (t.get("function") or {}).get("name"))), "")
            # The head-stable force above pops enable_thinking instead of setting it false, so the rendered
            # generation prompt still ends inside an OPEN <think>: the prefill must close it (in the template's
            # own words) or the whole call parses as reasoning - empty content, the call text in
            # reasoning_content, no tool_calls (the OpenCode ping_workspace failure, tool_choice=required).
            # The close rides in the prefill text itself, so the prompt prefix is untouched either way.
            if getattr(self.template, "deepseek", False):
                _opts = deepseek_effort_kwargs(kwargs.get("reasoning_effort"))
                _open = kwargs.get("enable_thinking") is not False and _opts.get("enable_thinking") is not False
                prefill = ("</think>" if _open else "") + "\n\n<｜DSML｜ calls>\n" + \
                    (f'<｜DSML｜ invoke name="{name}">\n' if name else "")
            elif getattr(self.template, "minimax", False):
                _open = kwargs.get("enable_thinking") is not False
                prefill = ("</mm:think>" if _open else "") + MINIMAX_NS + "<tool_call>\n" + \
                    (MINIMAX_NS + f'<invoke name="{name}">' if name else "")
            else:
                _open = kwargs.get("enable_thinking") is not False
                prefill = ("</think>\n\n" if _open else "") + CALL_START + \
                    (name if glm_calls else "\n" + (f"<function={name}>\n" if name else ""))
        given["_prefill"] = prefill
        given["_blocked"] = self._block_suffixes(blocked, tools, kwargs) if blocked and force is None else None
        if looping and tools and force is None:
            keep = self._keep_suffix(tools, kwargs)
            if keep is not None:                     # (+ what the model said before: stops_short's `seen`)
                given["_blocked"] = {**(given["_blocked"] or {}), "_keep": keep + (loop_guard.said_before(asked),)}
        ids = self.render_ids(messages, tools, kwargs, prefill)
        # the seam the engine's partial reuse checkpoints at (`open` in the GEN line): 0 with a forced prefill, whose
        # text the client will not re-send identically - the engine keeps its whole-prompt behaviour then
        given["_open"] = 0 if prefill else self.generation_open(ids, messages, tools, kwargs)
        self.embeddings.path = None
        media = media_of(messages)
        images = (deepseek_images(messages) if getattr(self.template, "deepseek", False)
                  else [src for kind, src in media if kind == "image"])
        if isinstance(self.vision, mm3_vision.Vision) and any(kind == "video" for kind, _ in media):
            raise ValueError("MiniMax-M3.1 reads pictures, not videos")
        if images and isinstance(self.vision, ENGINE_VISION):
            # DeepSeek: the engine encodes the pictures itself; each placeholder the template wrote (user text's are
            # plain text, see render_ids) becomes its picture's span, the resized pixels go in the GENI file
            pics = []
            for src in images:
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
                pics.append(self.vision.picture(src))
            if cancel is not None and cancel.is_set():
                raise ValueError("image preparation was cancelled")
            ids, starts = self.vision.expand(ids, pics)
            self.embeddings.path = self.vision.write(self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.dsi", pics,
                                                     starts)
        elif media:
            if self.vision is None:
                raise ValueError("this server was started without the vision encoder (run setup again and choose "
                                 "'vision'), so it cannot read images or videos")
            # the template's media markers: GLM-5.3 writes <|begin_of_image|><|image|><|end_of_image|> and
            # <|begin_of_video|><|video|><|end_of_video|>, Qwen <|vision_start|><|image_pad|><|vision_end|> and
            # <|vision_start|><|video_pad|><|vision_end|>
            glm = "<|begin_of_image|>" in self.template.source
            image_pad, image_start = ("<|image|>", "<|begin_of_image|>") if glm else (IMAGE_PAD, VISION_START)
            video_pad, video_start = ("<|video|>", "<|begin_of_video|>") if glm else ("<|video_pad|>", VISION_START)
            pad = self.tok.encode(image_pad, parse_special=True)[0]
            start = self.tok.encode(image_start, parse_special=True)[0]
            vp = self.tok.encode(video_pad, parse_special=True)[0]
            vstart = self.tok.encode(video_start, parse_special=True)[0]
            # every frame is an independent image: the image's own begin / end markers around its pads
            iend = self.tok.encode("<|end_of_image|>" if glm else "<|vision_end|>", parse_special=True)[0]
            frame = (start, pad, iend)
            # Encode only while the engine is idle: the engine and the image encoder (a separate process) must not
            # run on the GPU at the same time - an encode during a running request left that request stuck at
            # "reading the prompt" with CPU and GPU busy, for good (reproduced).  So encoding takes its turn in the
            # same FIFO as the requests.
            with self._turn([False, False], cancel, units=None):
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
                self.ensure_engine()                     # (the encoder borrows the engine's memory: it must run)
                with self.vision.active():
                    enc = []
                    for kind, src in media:
                        if cancel is not None and cancel.is_set():
                            raise ValueError("image preparation was cancelled")
                        enc.append((kind, self.vision.encode(src) if kind == "image"
                                    else self.vision.encode_video(src)))
                if cancel is not None and cancel.is_set():
                    raise ValueError("image preparation was cancelled")
            literal = self.tok.encode(image_pad, parse_special=False)
            encoded = [e for kind, e in enc if kind == "image"]
            # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
            # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
            # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == pad and j > 0 and ids[j - 1] == start and k < len(encoded):
                    out += [pad] * encoded[k][1]
                    k += 1
                elif t == pad:
                    out += literal
                else:
                    out.append(t)
            if k != len(encoded):
                raise ValueError("the prompt and its images do not match")
            ids = out
            # each <|video|> marker -> its frames, every frame an independent image wrapped in the image's own
            # markers (GLM-5.3 reads a video as a row of pictures; no timestamp text between the frames)
            videos = [e for kind, e in enc if kind == "video"]
            if videos:
                vliteral = self.tok.encode(video_pad, parse_special=False)
                out, k = [], 0
                for j, t in enumerate(ids):
                    if t == vp and j > 0 and ids[j - 1] == vstart and k < len(videos):
                        for n in videos[k][1]:
                            out += [frame[0]] + [pad] * n + [frame[2]]
                        k += 1
                    elif t == vp:
                        out += vliteral
                    else:
                        out.append(t)
                if k != len(videos):
                    raise ValueError("the prompt and its videos do not match")
                ids = out
            combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
            with open(combined, "wb") as f:
                for _, (path, _) in enc:
                    f.write(path.read_bytes())
            self.embeddings.path = combined
        if self.engine.max_context <= 0:   # (a reload / /models/load: the start has not reported its context yet)
            raise BadBody(503, "the model is starting; try again in a moment")
        room = self.engine.max_context - CTX_SLACK - len(ids)
        # A harness that reserves its own safety margin (Pi: 4096 tokens + 15% of the prompt) clamps max_tokens to
        # whatever little its own estimate leaves - 1, or a few hundred - once its window looks full, even while
        # this engine still has thousands of tokens free.  Honouring that literally returns a short completion that
        # stops on "length"; the harness reads it as a failed turn, discards it and asks the exact same thing again:
        # a loop that never ends.  Its compaction requests are clamped the same way, so the summary that would free
        # the space can never be written either.  A budget that small is never a real request against a prompt this
        # long: answer it out of the room this engine actually has instead of truncating.
        clamped = max_new is not None and 0 < max_new < 1024 and room >= 256 and (
            max_new <= 8 or len(ids) >= int(self.engine.max_context * 0.84))
        if clamped:
            real = int(min(room, 4096))
            print(f"[mntq] max_tokens={max_new} is a harness clamp (it thinks the window is full); this engine has "
                  f"{int(room)} tokens of room, answering with up to {real}", flush=True)
            max_new = real
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                raise ContextOverflow(f"maximum context length is {self.engine.max_context} tokens; prompt "
                                      f"({len(ids)} tokens) leaves no room to answer in the context; requests are "
                                      "never truncated")
            max_new = room
        elif max_new > room:
            if self.fit_max_tokens or (api != "web" and room >= 1024):
                # --fit-max-tokens, and the same for an API request whose prompt still fits with room to spare: the
                # client asked for more output than the context has left (OpenCode: max_tokens 16384 on a 17-21K
                # prompt in a 32768 context).  Rejecting it makes the harness compact and resend the same oversized
                # request - the compaction itself included - in a loop that never ends (OpenCode log, 2026-12-15:
                # rejected every minute, prompt growing).  The room is the physical limit either way: answer up to
                # it instead.  A prompt that itself nearly fills the context (room < 1024) still gets the honest 400.
                print(f"[mntq] max_tokens={max_new} + prompt ({len(ids)} tokens) exceeds the context "
                      f"({self.engine.max_context}); this engine has {int(room)} tokens of room, answering with up "
                      f"to {int(max(1, room))}", flush=True)
                max_new = max(1, room)
            else:
                raise ContextOverflow(f"maximum context length is {self.engine.max_context} tokens; prompt "
                                      f"({len(ids)} tokens) + max tokens ({max_new}) exceeds the context; requests "
                                      "are never truncated")
        thinking = kwargs.get("enable_thinking", True) is not False
        if thinking and self.think_end_id is not None:
            # (the engine ends at its EOS token: a marker the model quotes inside its thinking would end the turn
            # there - run() goes on from the quote with THINK_NOTE, if the template opens the next thinking)
            resume = self._keep_suffix(tools, kwargs, THINK_NOTE)
            if resume is not None and resume[1]:
                given["_think_resume"] = resume
        if tools and thinking and self.think_end_id is not None:
            # a harness request whose thinking is closed at its budget and that then stops without an answer or a tool
            # call gets one more call, told plainly to act (run() uses it on tool-bearing API requests only)
            act = self._keep_suffix(tools, {**kwargs, "enable_thinking": False}, HARNESS_ACT_NOTE)
            if act is not None and not act[1]:
                given["_act_suffix"] = act
        return ids, thinking, max_new

    def chat_prompt(self, req: dict):
        """A chat request's template messages, tools and kwargs as prepare() gets them (the run config's thinking
        level included), for measuring its prompt without running it."""
        messages, tools, kw = openai_to_messages(req, deepseek=getattr(self.template, "deepseek", False),
                                                 string_tool_args=getattr(self.template, "string_tool_args", False))
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_think_budget_req")}
        if req.get("strata_mcp") is True and self.mcp is not None:
            own = {t.get("name") for t in tools or []}
            tools = (tools or []) + self.mcp.template_tools(exclude=own) or None
        if self.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
            kw = {**kw, **(deepseek_effort_kwargs(self.default_effort) if getattr(self.template, "deepseek", False)
                                  else effort_kwargs(self.default_effort))}
        return messages, tools, kw

    def tokenize(self, req: dict) -> dict:
        """POST /tokenize (llama.cpp's and vLLM's): the ids of `content` (llama.cpp's name) or `prompt` (vLLM's), or
        of a chat request's whole prompt (`messages`, with its `tools`: chat_prompt, as /api/tokens counts it - a
        picture as its marker).  A special token's text in the text is that token unless parse_special is false;
        add_special (or add_special_tokens) puts the tokenizer's BOS first."""
        if "messages" in req:
            messages, tools, kw = self.chat_prompt(req)
            ids = self.render_ids(messages, tools, kw)
        else:
            text = req.get("content", req.get("prompt"))
            if not isinstance(text, str):
                raise ValueError("tokenize needs content (or prompt) as a string, or messages")
            ids = self.tok.encode(text, parse_special=req.get("parse_special", True) is not False)
            bos = (getattr(self.tok, "special_ids", None) or {}).get("bos")
            if (req.get("add_special") or req.get("add_special_tokens")) and bos is not None:
                ids = [bos] + ids
        return {"tokens": ids, "count": len(ids), "max_model_len": self.engine.max_context}

    def detokenize(self, req: dict) -> dict:
        """POST /detokenize: the text of `tokens`, as `content` (llama.cpp's name) and `prompt` (vLLM's)."""
        ids = req.get("tokens")
        if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
            raise ValueError("detokenize needs tokens as a list of token ids")
        text = self.tok.decode(ids)
        return {"content": text, "prompt": text}

    def count_tokens(self, req: dict) -> dict:
        """POST /api/tokens: how many tokens this chat request's prompt takes - the same template, thinking level,
        tools and tokenizer as prepare(), with nothing run (no image encoder: a picture or a video counts as its
        marker, so the count is approximate then).  The web app's context meter."""
        messages, tools, kw = self.chat_prompt(req)
        if getattr(self.template, "deepseek", False) or isinstance(self.vision, mm3_vision.Vision):
            # (DeepSeek, MiniMax: the engine's own vision tower - a picture's span is its resize's)
            sources = (deepseek_images(messages) if getattr(self.template, "deepseek", False)
                       else [src for kind, src in media_of(messages) if kind == "image"])
            n, approximate = len(self.render_ids(messages, tools, kw)), bool(sources)
            if sources and isinstance(self.vision, ENGINE_VISION):
                try:
                    n += sum(self.vision.picture(src).tokens - 1 for src in sources)
                    approximate = False
                except (ValueError, OSError):
                    pass
            return {"tokens": n, "images": len(sources), "approximate": approximate,
                    "max_context": self.engine.max_context}
        media = media_of(messages)
        return {"tokens": len(self.render_ids(messages, tools, kw)), "images": len(media),
                "approximate": bool(media), "max_context": self.engine.max_context}

    @staticmethod
    def _say_malformed(parser):
        """A tool call the parser could not read (it went out as text, or as an incomplete call: OutputParser): the
        whole body in the server window (#613)."""
        while parser.malformed:
            body = parser.malformed.pop(0)
            print(f"[mntq] a malformed tool call, sent on as written instead of failing the answer "
                  f"({len(body)} characters): {body!r}", flush=True)

    def _note(self, n, evs, stat):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            now = time.time()
            if stat.first_token is None:
                stat.first_token = now
                self.current_requests.add(stat)
            stat.note(now, n)                           # this request's window over the last RATE_WINDOW_S
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = (s["tail"] + (ev.text or ""))[-600:]

    def _log_tls_obj(self):
        tls = getattr(self, "_log_tls", None)
        if tls is None:
            tls = self._log_tls = threading.local()
        return tls

    def _take_slot(self, stat):
        """This request's log slot (1..fifo.capacity), taken under status_lock at its turn start and given
        back in the finally that discards its stat. 0 when every slot is taken (its lines stay [mntq])."""
        used = getattr(self, "_slots_used", None)
        if used is None:
            used = self._slots_used = set()
        cap = max(1, int(getattr(self.fifo, "capacity", 1) or 1)) if hasattr(self, "fifo") else 1
        slot = next((i for i in range(1, cap + 1) if i not in used), 0)
        if slot:
            used.add(slot)
        stat.slot = slot
        tls = self._log_tls_obj()
        tls.stat, tls.slot = stat, slot
        return slot

    def _release_slot(self, stat):
        used = getattr(self, "_slots_used", None)
        if used is not None and getattr(stat, "slot", 0):
            used.discard(stat.slot)
            stat.slot = 0
        tls = self._log_tls_obj()
        tls.stat, tls.slot = None, 0

    def _log_tag(self, stat=None):
        """[mntqN] for this request's lines while several run at once (parallel > 1), [mntq] otherwise."""
        slot = getattr(stat, "slot", 0) or getattr(self._log_tls_obj(), "slot", 0)
        cap = max(1, int(getattr(self.fifo, "capacity", 1) or 1)) if hasattr(self, "fifo") else 1
        return f"[mntq{slot}]" if slot and cap > 1 else "[mntq]"

    def _progress(self, last_print, every=1.0):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status)
            # (this thread's own request first: latest_request is whoever STARTED last, so following it
            # tags every line after that start with that request's slot/clock/max - the surviving
            # request's lines appeared under the newcomer's tag. The finished-latest case falls back
            # the same way: a current request, never the reading branch's stale status.)
            mine = getattr(self._log_tls_obj(), "stat", None)
            if mine is not None and mine in self.current_requests:
                r = mine
            elif self.latest_request in self.current_requests:
                r = self.latest_request
            elif self.current_requests:
                r = next(iter(self.current_requests))
            else:
                r = None
        el = now - s.get("started", now)
        pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens, reused, ms) from PP
        # The phase is what the engine is doing now, not what the request has done so far: a resumed call
        # (after the thinking budget closed, a forced segment) re-reads its prompt while its earlier tokens
        # already made it "current", and the old line kept printing that stale count with a decaying
        # cumulative rate for the whole re-read.  While PP says read < total the engine is prefilling.
        if r is None or _prompt_reading(pr):
            if pr and pr[1]:
                total = max(0, int(pr[1]))
                cached = min(total, max(0, int(pr[2]) if len(pr) > 2 else 0))
                fresh_total = total - cached
                fresh_done = max(0, min(fresh_total, int(pr[0]) - cached))
                done = (f"{fresh_done:,} of {fresh_total:,} tokens ({cached:,} cached)" if fresh_total
                        else f"0 tokens ({cached:,} cached)")
            else:
                # Use this request's own totals when it has them (the shared status holds the last
                # starter's); prompt_tokens is always set at request start, reused from the RESUME line
                total = (getattr(r, "prompt_tokens", 0) or 0) if r is not None else (s.get("prompt_tokens") or 0)
                cached = s.get("reused") or 0
                fresh_total = total - cached
                fresh_done = max(0, min(fresh_total, total - cached))
                done = (f"{fresh_done:,} of {fresh_total:,} tokens ({cached:,} cached)" if fresh_total
                        else f"0 tokens ({cached:,} cached)")
            # the prompt read's own clock when PP reports one (a resumed call's re-read starts long after the
            # request did: the request clock would charge the earlier generation to this read)
            pel = pr[3] / 1000.0 if pr and len(pr) > 3 and pr[3] else el
            print(f"{self._log_tag(r)} reading the prompt: {done}, {pel:.0f} s so far", flush=True)
        else:
            # the live decode rate over the recent window (RequestStat.tok_s, the Monitor's figure), not the
            # cumulative average since the first token: after a prompt re-read the cumulative figure decays
            # for tens of seconds while the engine decodes at full speed again.  The elapsed is the decode's
            # own, so the count, rate and seconds describe the same span.
            rate = r.tok_s(now) or s["generated"] / max(1e-6, now - r.first_token)
            gen_el = now - r.first_token
            if self.log_style == "llama":
                slot_log("I", "print_timing", r.task_id,
                         f"n_gen = {s['generated']:6d}, tg = {rate:6.2f} t/s, tg_3s = {rate:6.2f} t/s")
            else:
                print(self._log_tag(r) + " " + _progress_text(s["phase"], s["generated"],
                                                              (getattr(r, "max_tokens", 0) or 0) or s.get("max_tokens"),
                                                              s.get("think_budget") or 0,
                                                              getattr(self.engine, "max_context", 0) or 0, rate, gen_el),
                      flush=True)
        return now

    @contextlib.contextmanager
    def _turn(self, hold, cancel=None, units=1, priority=0):
        """The engine's turn for one request: the FIFO, given back at the end unless a fair slice already did.  The
        place is taken (and given up) inside the try: an exception while waiting - a FIFO that throws instead of
        waiting - left it in the line for ever, and every request behind it waited for a turn nothing would take."""
        place = None
        try:
            if hold[0]:
                pass                                    # (the turn taken already: _queue_wait's, with keep-alives)
            elif cancel is None:
                self.fifo.acquire(units=units, priority=priority)
                hold[0] = True
            else:
                place = self.fifo.enqueue(units=units, priority=priority)
                while not cancel.is_set():
                    if self.fifo.wait_turn(place, timeout=0.05):
                        hold[0] = True
                        break
            yield
        finally:
            if place is not None:
                self.fifo.leave(place)
            if hold[0]:
                hold[0] = False
                self.fifo.release(units=units)

    def _queue_wait(self, hold, cancel, units=1, priority=0) -> Iterator[tuple[str, object]]:
        """A request's wait in the FIFO for its first turn, as ("ping", None) every QUEUE_PING_S - the streams write
        them as SSE comments (": keep-alive"), which every client's parser ignores (#483: a request queued behind a
        long answer sent nothing at all, and a client with a stream-idle timeout gave up on a turn that was only
        waiting).  hold[0] is True once the turn is this request's (_turn then holds it and gives it back); a client
        that goes away meanwhile - the GeneratorExit at a ping - gives its place back here."""
        if cancel is None:                              # (no way to leave the line: _turn waits as before)
            return
        every = queue_ping_seconds()
        place = self.fifo.enqueue(units=units, priority=priority)
        try:
            last = time.monotonic()
            while not cancel.is_set():
                if self.fifo.wait_turn(place, timeout=0.05):
                    hold[0] = True
                    return
                if time.monotonic() - last >= every:
                    last = time.monotonic()
                    yield "ping", None
        finally:
            if not hold[0]:
                self.fifo.leave(place)

    @staticmethod
    def _resumed_sampling(sampling, produced):
        """The sampling for an engine call that goes on after `produced`: the thinking budget counts from where it got
        to (and is gone once the thinking was closed)."""
        tb = (sampling or {}).get("_think_budget")
        if not (isinstance(tb, int) and tb > 0):
            return sampling
        smp = dict(sampling)
        if (sampling or {}).get("_think_end") in produced:
            smp.pop("_think_budget", None)
            smp.pop("_think_end", None)
            smp.pop("_think_soft", None)
            smp.pop("_think_stops", None)
            smp.pop("_think_start_text", None)
            smp.pop("_think_end_text", None)
        else:
            smp["_think_budget"] = max(1, tb - len(produced))
            if isinstance(smp.get("_think_soft"), int):
                smp["_think_soft"] = max(1, smp["_think_soft"] - len(produced))
        return smp

    def _memory_guard(self, ledger, exclude_sid=None) -> int:
        """Before a request's prefill is admitted: enforce the checkpoint-metadata cap, and while free RAM is
        below the reserve, evict oldest idle (paused) sessions and collect garbage, re-checking after each
        batch.  In-flight sessions - the active agent's above all - are never evicted.  Returns how many
        sessions fell.  A request is never refused on memory alone: worst case the guard logged its evictions
        and the prefill proceeds (the engine's own context check still applies)."""
        if ledger is None:
            return 0
        dropped = 0
        cap_mb = int(getattr(self, "max_cache_ram_mb", 0) or 0)
        if cap_mb:
            dropped += ledger.enforce_ram_cap(cap_mb * 1024 * 1024)
        reserve = int(getattr(self, "ram_reserve_mb", 0) or 0)
        if reserve:
            avail = sessioncache.available_ram_mb()
            while avail is not None and avail < reserve:
                n = ledger.evict_oldest_idle(16, exclude_sid=exclude_sid)
                if not n:
                    break
                dropped += n
                gc.collect()
                avail = sessioncache.available_ram_mb(force=True)
            if dropped and avail is not None and avail < reserve:
                print(f"[mntq] RAM guard: free RAM {avail} MB is below the {reserve} MB reserve after evicting "
                      f"{dropped} paused session(s)", flush=True)
            elif dropped:
                print(f"[mntq] RAM guard: free RAM fell below the {reserve} MB reserve - evicted {dropped} "
                      "paused session checkpoint(s)", flush=True)
        return dropped

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's -
        except on tool-bearing API requests (harnesses), where it stays off unless the operator opted
        back in (loop_guard_api_setting): no prompt rewriting, no mid-generation slicing/penalties,
        exactly llama.cpp's faithful pipe. The web chat (no tools of its own, or _api == "web") keeps
        the server's setting."""
        own = (sampling or {}).get("loop_guard")
        if isinstance(own, bool):
            return own
        if (sampling or {}).get("tools") and (sampling or {}).get("_api") != "web":
            return bool(getattr(self, "loop_guard_api", False))
        return bool(self.loop_guard)

    def _guard_piece(self):
        """The text of a token for the loop guard's tool-call markers: incremental (a character split across tokens
        whole), and a tokenizer without bytes decodes the token alone (no decode of the whole answer a token)."""
        d = Detokenizer(self.tok)
        return d.push if d.inc is not None else (lambda t: self.tok.decode([t]))

    def _block_suffixes(self, blocked, tools, kwargs):
        """{(name, args): (ToolRepeat, ids, thinks)}: for each blocked call (loop_guard.tool_blocked) the prompt that
        follows the model's own `</tool_call>` when the server answers it itself - the template's call close, the tool
        result loop_guard.block_result, a user message loop_guard.block_note and the next assistant turn's opening
        (`thinks`: that opening is an open thinking block, which run() starts with loop_guard.block_steer).  None for
        a template that does not end a call with </tool_call> or does not render a turn as a prefix of the next."""
        out = {}
        for key, rep in blocked.items():
            call = {"id": "call_loop_guard", "type": "function",
                    "function": {"name": key[0], "arguments": json.loads(key[1])}}
            head = [{"role": "user", "content": "."}, {"role": "assistant", "content": "", "tool_calls": [call]}]
            tail = [{"role": "tool", "tool_call_id": "call_loop_guard", "content": loop_guard.block_result(rep)},
                    {"role": "user", "content": loop_guard.block_note(rep)}]
            try:
                p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
                f = self.template.render(head + tail, tools=tools, **kwargs)
            except Exception as e:                  # (a template that wants more than this: notes only)
                print(f"[mntq] loop guard: cannot block `{rep.name}` with this template ({e})", flush=True)
                return None
            if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
                f += "</think>"                     # (as render_ids)
            if not f.startswith(p) or CALL_END not in p:
                return None
            out[key] = (rep, self.tok.encode(p[p.rindex(CALL_END) + len(CALL_END):] + f[len(p):], parse_special=True),
                        f.rstrip().endswith("<think>"))
        return out

    def _keep_suffix(self, tools, kwargs, note=loop_guard.KEEP_NOTE):
        """(ids, thinks): the prompt that follows the model's own last words when it would end its turn short in a
        conversation that repeats itself (loop_guard.stops_short) - the template's turn end, a user message
        `note` (default loop_guard.KEEP_NOTE) and the next assistant turn's opening (`thinks`: an open thinking
        block).  None for a template that does not render a turn as a prefix of the next."""
        mark = "\u2063keep\u2063"                  # (the model's words, wherever the template puts them)
        head = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        try:
            p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
            f = self.template.render(head + [{"role": "user", "content": note}], tools=tools, **kwargs)
        except Exception:
            return None
        if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
            f += "</think>"
        if mark not in p or mark not in f:          # (the template keeps the assistant's words in the next turn)
            return None
        # what follows the model's own last words: the template's turn end, the note, the next assistant opening.
        # (Not "p's tail plus f past p": a template may render the assistant turn it ends differently from the one
        # before a user message - DeepSeek with no tools opens the current thinking with <think> and the earlier one
        # without, so p is not a prefix of f there; f's own copy of the words is the same position in both.)
        tail = f[f.rindex(mark) + len(mark):]
        if not tail:
            return None
        return (self.tok.encode(tail, parse_special=True), f.rstrip().endswith("<think>"))

    def _collapse(self, messages):
        """A conversation that carries a loop across turns (loop_guard.collapse): its prompt without what the model
        already wrote - only that prompt changes."""
        c = loop_guard.collapse(messages)
        if c is None:
            return messages
        print(f"[mntq] loop guard: the conversation repeats itself - left out of the prompt: {c.paragraphs} pieces "
              f"of the model's own text it had written before, {c.rounds} tool rounds that repeat earlier ones",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["collapsed"] += 1
        return c.messages

    def _scrub_degenerate(self, messages):
        """A prompt without degenerate assistant husks (loop_guard.scrub_degenerate): reasoning or answer text that
        is one token repeated - only that prompt changes, the client's conversation stays as it sent it."""
        out, cleared = loop_guard.scrub_degenerate(messages)
        if cleared:
            print(f"[mntq] loop guard: left out of the prompt: {cleared} degenerate repeated-token field(s) "
                  f"the model wrote before (e.g. \"N N N ...\")", flush=True)
            with self.status_lock:
                self.loop_guard_counts["collapsed"] += 1
        return out

    def _kept_going(self, kept, text):
        print(f"[mntq] loop guard: the model would end its turn with nothing ({' '.join(text.split())[:80]!r}): "
              f"kept going ({kept}. time in this answer)", flush=True)
        with self.status_lock:
            self.loop_guard_counts["kept_going"] += 1

    def _tool_blocked(self, rep, tries):
        print(f"[mntq] loop guard: `{rep.name}` again after {loop_guard.TOOL_NUDGES} notes ({rep.times} runs, the same "
              f"result): blocked ({tries}. time in this answer), not run - a note, the thinking steered away and on",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_blocked"] += 1

    def _tool_repeat(self, messages):
        """The loop guard across turns (loop_guard.tool_repeat): the request's last tool call, made again and again
        with the same arguments and the same result - a user message with loop_guard.tool_note() follows its result
        (inside the result GLM-5.3 ran the call again; as a message of its own it moved on).  Only this prompt changes:
        the client's conversation stays as it sent it (its next request matches the kept one up to that result, so
        only the tail is read again)."""
        rep = loop_guard.tool_repeat(messages)
        if rep is None:
            return messages
        print(f"[mntq] loop guard: `{rep.name}` {rep.times} times with the same arguments and result: a note after it",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_repeats"] += 1
        return messages + [{"role": "user", "content": loop_guard.tool_note(rep)}]

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[mntq] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1

    def _sliced(self, ids, max_new, sampling, cancel, emb, hold, stat, guard=None) -> Iterator[int | None]:
        """engine.generate(), in fair slices (STRATA_FAIR_SLICE_S): once this answer has been decoding that long and
        another request waits for the engine, the engine stops here, the FIFO goes to the next request and this one
        queues behind it.  Back in turn, it goes on with prompt + what it already wrote as the new prompt: the
        engine's conversation slots hold this prompt's state, so only the tokens written since are read again (a
        prompt read is ~30x a decode step's speed).  Concurrent chats then all move on instead of waiting behind the
        longest answer, and a short side request (an agent's title, a summary) no longer waits for a whole turn.
        The caller sees one stream of token ids (None: a heartbeat, also while queued again).  `hold[0]` says
        whether this request holds the FIFO now.  Not for image prompts: their state is never kept in a slot.

        With the loop guard (`guard`, serve/loop_guard.py) every id goes through it and the caller gets only what
        lies before the short tail it holds back (what could still be a loop's repeats, at most HOLD_MAX tokens).  A
        loop restarts the engine the same way, at once and still holding the FIFO: prompt + what is kept (the repeats
        not sent yet dropped; after a third loop in the thinking, the model's end-of-thinking token too) with a short repetition penalty, which a call
        of its own ends and the request's own sampling follows; or the answer ends there (LOOP_STOP).  Until then the
        engine calls and their sampling are the ones without it."""
        produced, cur, left, smp = [], list(ids), max_new, sampling
        segments = []                                   # each slice's DONE (engine.last), summed at the end
        sent = 0                                        # produced[:sent] went to the caller (the guard holds the rest)
        # the thinking budget closed at a sentence's or line's end (THINK_GRACE, #613): past `soft` tokens of
        # reasoning, the first token that ends one is followed by the end of the thinking - this call stops there and
        # the next goes on with it (the engine's own close, its think_budget, comes later, for reasoning with none)
        soft, think_end = (sampling or {}).get("_think_soft"), (sampling or {}).get("_think_end")
        _p = (sampling or {}).get("_priority")   # the handlers' service_tier stamp (FairLock's pick), as the caller reads it
        req_priority = _p if isinstance(_p, int) and not isinstance(_p, bool) else 0
        if not isinstance(think_end, int):
            think_end = self.think_end_id        # (no budget this request: the model's own end-of-thinking token)
        # the dashboard's "Skip thinking" (StreamJob.escape, a threading.Event): one-shot, cleared when it fires
        # or when the model closes the thinking itself; never sent to the engine (it picks named sampling keys,
        # but the Event is no key's value)
        escape = (sampling or {}).get("_escape_thinking")
        if not hasattr(escape, "is_set"):
            escape = None
        if escape is not None and sampling and "_escape_thinking" in sampling:
            sampling = {k: v for k, v in sampling.items() if k != "_escape_thinking"}
            smp = sampling
        soft_text = self._guard_piece() if isinstance(think_end, int) and \
            (isinstance(soft, int) or escape is not None) else None
        tail_text, escape_at, escaped = "", None, False
        while True:
            last0 = getattr(self.engine, "last", None)
            smp_call, n_call = guard.sampling(smp, len(produced), left) if guard is not None else (smp, left)
            gen = self.engine.generate(cur, n_call, smp_call, cancel, embeddings=emb) if emb else \
                self.engine.generate(cur, n_call, smp_call, cancel)
            slice_s, t0, cut, pausing = fair_slice_seconds(), None, False, False
            act, got, closed = None, 0, False           # the loop guard's action; this call's tokens; a soft close
            try:
                for t in gen:
                    if guard is None:
                        yield t
                    elif t is None:
                        yield None
                    if t is None:
                        continue
                    produced.append(t)
                    if soft_text is not None:
                        if t == think_end:
                            soft_text = None            # (closed: by the model, or the engine's budget)
                            if escape is not None:
                                escape.clear()          # (the skip is spent: it must not kill a later round's thinking)
                        else:
                            tail_text = (tail_text + (soft_text(t) or ""))[-16:]
                            if escape is not None and escape.is_set():
                                if escape_at is None:
                                    escape_at = len(produced)
                                if (think_boundary(tail_text) or len(produced) - escape_at >= ESCAPE_THINK_GRACE) \
                                        and len(produced) < max_new - 1:
                                    closed, escaped = True, True
                            elif isinstance(soft, int) and len(produced) >= soft and think_boundary(tail_text) \
                                    and len(produced) < max_new - 1:
                                closed = True
                    if guard is not None:
                        got += 1
                        act = guard.push(t, len(produced)) if not closed else None
                        if act is not None:
                            break                       # (gen.close(): STOP + drain, still holding the FIFO)
                        while sent < len(produced) - (guard.hold if not closed else 0):
                            sent += 1
                            yield produced[sent - 1]
                    if closed:
                        break                           # (gen.close(): STOP + drain, still holding the FIFO)
                    if t0 is None:
                        t0 = time.monotonic()
                    if slice_s > 0 and not pausing and not emb and not self.stopping and len(produced) < max_new \
                            and self.fifo.waiting() and time.monotonic() - t0 >= slice_s:
                        if getattr(self.engine, "can_pause", False):
                            # PAUSE: the engine keeps the state with what it wrote; the tokens it still writes
                            # before its DONE go to the client as usual, so the next prompt continues that state
                            self.engine.pause(keep=len(cur) == len(ids))   # its first slice
                            pausing = True
                        else:
                            cut = True
                            break
                if pausing:
                    done = getattr(self.engine, "last", None)
                    cut = len(produced) < max_new and (done is last0 or (done or {}).get("finish") == "cancel")
            finally:
                gen.close()                             # STOP + drain to this slice's DONE, still holding the FIFO
                fresh = getattr(self.engine, "last", None)
                if fresh is not None and fresh is not last0:
                    segments.append(fresh)
            if closed:                                  # the budget, at a sentence's or line's end: the thinking ends
                produced.append(think_end)
                sent = len(produced)
                soft_text = None
                yield think_end
                if guard is not None:
                    guard.thinking_closed(produced)
                if escaped:
                    escape.clear()
                    print(f"[mntq] thinking skipped from the dashboard after {len(produced) - 1} tokens: "
                          f"answering", flush=True)
                else:
                    print(f"[mntq] thinking reached its budget ({soft} tokens): closed at the end of a sentence "
                          f"or line, {len(produced) - 1 - soft} tokens later; answering", flush=True)
                if cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced)
                continue
            if act is not None:                         # a loop: what is kept, then on from there - or the end
                del produced[max(sent, len(produced) - act.drop):]   # (what was sent stays sent: only the held tail goes)
                if act.kind == loop_guard.CLOSE_THINKING:
                    produced.append(guard.think_end)
                guard.resume(produced, act)
                self._loop_noted(act, len(produced))
                if act.kind == loop_guard.STOP or len(produced) >= max_new or cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced)
                continue
            if not cut:
                if guard is not None and n_call < left and got >= n_call and produced[-1] not in self.stop_ids \
                        and not cancel.is_set() and not self.stopping:
                    # the guard's penalty ended that call: on with the request's own sampling, still holding the FIFO
                    cur, left = list(ids) + produced, max_new - len(produced)
                    smp = self._resumed_sampling(sampling, produced)
                    continue
                break
            with self.status_lock:
                mine = dict(self.status)
                stat.clear()                            # queued again: not decoding, so no part of the live rate
                self.active -= 1
                hold[1] = False
                self.status["busy"] = self.active > 0
                self.status["queued"] += 1
            waiting = self.fifo.waiting()
            place = self.fifo.enqueue(units=1, priority=req_priority)   # in line before letting go, at its priority
            hold[0] = False
            self.fifo.release(units=1)
            print(f"[mntq] fair slice: {len(produced)} tokens written, the engine goes to the next request "
                  f"({waiting} waiting); this one continues after it", flush=True)
            try:
                while not self.fifo.wait_turn(place, timeout=0.1):
                    if cancel.is_set() or self.stopping:
                        return
                    yield None                          # keeps the client's watchdog calm while queued again
                hold[0] = True
            finally:
                if not hold[0]:                         # the client went away while queued again
                    self.fifo.leave(place)
                with self.status_lock:
                    self.status["queued"] -= 1
            with self.status_lock:
                self.active += 1
                self.touch_telemetry()
                hold[1] = True
                self.status.update({k: mine[k] for k in ("busy", "phase", "prompt_tokens", "started", "tool", "tail",
                                                         "max_tokens") if k in mine},
                                   generated=len(produced))
            if self.stopping or cancel.is_set():
                break
            if hasattr(self.engine, "alive") and not self.engine.alive():   # it died in the request in between
                print("[mntq] the engine had stopped; starting it again (a minute or two) ...", flush=True)
                self.engine.restart()
            cur, left = list(ids) + produced, max_new - len(produced)
            smp = self._resumed_sampling(sampling, produced)   # (the thinking budget counts from where it got to)
        if len(segments) > 1:                           # the request's figures, over all its slices
            first, last = segments[0], segments[-1]
            merged = dict(last, prompt_tokens=first.get("prompt_tokens"), reused=first.get("reused"))
            for k in ("generated", "prompt_ms", "decode_ms", "drafts_accepted", "drafts_offered", "hits", "lookups"):
                if all(k in sg for sg in segments):
                    merged[k] = sum(sg[k] for sg in segments)
            self.engine.last = merged
        lastd = getattr(self.engine, "last", None)
        if isinstance(lastd, dict) and (lastd.get("prompt_tokens") or 0) > len(ids):
            self.engine.last = own_prompt_figures(lastd, len(ids))   # (the first call's DONE was not seen)
        if guard is not None and not cancel.is_set():   # the end: what the guard still held back
            while sent < len(produced):
                sent += 1
                yield produced[sent - 1]
            if guard.events and guard.events[-1].kind == loop_guard.STOP:
                yield LOOP_STOP                         # (run(): the answer ends here, finish "stop")

    def _log_timings(self, task: int, last: dict | None, n_prompt: int, n_gen: int, elapsed: float) -> None:
        """The request's timing block in llama-server's `slot print_timing` format (then its `release`)."""
        last = last or {}
        prompt_ms, decode_ms = last.get("prompt_ms"), last.get("decode_ms")
        if prompt_ms is not None:
            prompt_n = max(0, n_prompt - int(last.get("reused") or 0))
            gen = int(last.get("generated") or n_gen)
            slot_log("I", "print_timing", task, _timing_line("prompt eval time", float(prompt_ms), prompt_n))
            slot_log("I", "print_timing", task, _timing_line("       eval time", float(decode_ms or 0), gen))
            slot_log("I", "print_timing", task,
                     f"      total time = {float(prompt_ms) + float(decode_ms or 0):10.2f} ms / "
                     f"{prompt_n + gen:5d} tokens")
            if last.get("drafts_offered") is not None:
                offered, accepted = int(last["drafts_offered"]), int(last.get("drafts_accepted") or 0)
                rate = accepted / offered if offered else 0.0
                slot_log("I", "print_timing", task,
                         f"draft acceptance = {rate:.5f} ({accepted:5d} accepted / {offered:5d} generated)")
        else:
            slot_log("I", "print_timing", task, f"      total time = {elapsed * 1000:10.2f} ms / {n_gen:5d} tokens")
        slot_log("I", "release", task, f"stop processing: n_tokens = {n_prompt + n_gen}, truncated = 0")

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..})."""
        defaults = {**self.sampling_defaults, **self.shared}   # the config's, then the Chat settings shared with apps
        if defaults:                   # the request's own fields win (explicit 0 stays greedy)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **req_values}
        responses = (sampling or {}).get("_responses") is True
        # one call at most when the client asked for it, on whichever API it arrived: Chat/Responses
        # "parallel_tool_calls": false, Anthropic "disable_parallel_tool_use": true
        single_tool = (sampling or {}).get("parallel_tool_calls") is False or \
            (sampling or {}).get("disable_parallel_tool_use") is True
        def new_parser(in_thinking=None):
            # (in_thinking: the segment's prompt already closed the thinking - see keep, below - so its first token
            # is the answer's, not the reasoning's)
            return OutputParser(thinking=thinking if in_thinking is None else thinking and in_thinking, tools=tools,
                                stream_tools=True, dsml=getattr(self.template, "deepseek", False),
                                token_only_end=getattr(self.template, "deepseek", False) and self.think_end_id is not None,
                                minimax=getattr(self.template, "minimax", False),
                                strict_tools=responses, single_tool=single_tool)
        parser = new_parser()
        # calls the loop guard blocks in this answer (prepare, _block_suffixes): {(name, args): (ToolRepeat, ids)}.
        # While there are any, the answer's calls are held back (`pending`) until it ends; one that ends it alone
        # with a blocked call never goes out - the server answers it in the prompt and the model goes on, as often as
        # it takes (only max_tokens ends it, as any answer)
        blocked = dict((sampling or {}).get("_blocked") or {})
        keep = blocked.pop("_keep", None)           # (ids, thinks, seen): the answer may not end the turn short
        think_resume = (sampling or {}).get("_think_resume")   # (ids, thinks): a quoted marker inside the thinking
        act_suffix = (sampling or {}).get("_act_suffix")       # (ids, thinks): the harness "act now" note (prepare)
        act_tries = 0                               # times the harness was told to act after an empty end
        think_restarts = 0                          # times the thinking was resumed in this answer
        said = []                                   # this engine call's text for the user (stops_short)
        rep_guard = _RepeatGuard()                  # first content may not repeat the reasoning verbatim
        kept = 0                                    # times it was kept going in this answer
        called = False                              # it wrote a tool call (then its turn does not end here)
        pending, tries, sent_call = [], {}, False
        seg = {"prompt": ids, "ids": [], "next": None}   # this engine call's prompt and tokens; the next one's
        prefill = (sampling or {}).get("_prefill") or ""   # the call's opening, already in the prompt (prepare)
        pre_events = parser.feed(prefill) if prefill else []
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        reasoning_tokens = 0
        held = ""                                       # text that may be the start of a stop marker (stop_texts)
        # the client's own stop strings (OpenAI "stop", Anthropic "stop_sequences"): the answer ends before one.  They
        # apply to the answer, not inside the reasoning; the model's own end-of-turn markers apply everywhere
        client_stops = client_stop_strings(sampling)
        matched = None                                  # the client stop string that ended the answer
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (STRATA_DEBUG: dump raw model text)
        guards = []                                     # this request's loop guard (the Monitor's row says what it did)
        # logprobs (a request that asks): each token's entry waits in lp_wait until text goes out, then rides with the
        # first text event (content or reasoning) after it.  The tokens of a tool call and of the end of the thinking
        # (a feed that leaves the reasoning: what waits then and is not the reasoning's last text) are none of the text
        # and are dropped, as are those of a stop string that ends the answer with no text before it (with text before
        # it, they go with that text); the end-of-turn token is never one (it ends the answer before its entry)
        n_top, lp_wait = logprobs_asked(sampling), []

        def with_lp(evs, was):
            if n_top is not None:
                crossed = was == "reasoning" and parser.state != "reasoning"
                for ev in evs:
                    if ev.kind in ("content", "reasoning") and ev.text:
                        if crossed and ev.kind == "content":
                            lp_wait.clear()
                            crossed = False
                        ev.logprobs = list(lp_wait)
                        lp_wait.clear()
                    elif ev.kind in ("tool_start", "tool_args", "tool_call"):
                        lp_wait.clear()
                if crossed:
                    lp_wait.clear()
            return evs
        emb = getattr(self.embeddings, "path", None)
        # Identity token: only a DONE line replaces engine.last, so a request that died, errored or was
        # disconnected must not have the PREVIOUS request's decode figures recorded as its own.
        engine_last0 = getattr(self.engine, "last", None)
        counted, my_started, my_first, queued = False, time.time(), None, False
        # session accounting (serve/sessioncache.py): identity rides in the sampling dict as `_session`
        # (the handlers set it); the prediction is taken when the turn comes, scored at DONE in finally
        sess, predicted_reused = None, 0
        ledger = getattr(self, "sessions", None)
        outlen_bucket = sessioncache.outlen_bucket(sampling, thinking)
        _p = (sampling or {}).get("_priority")   # the handlers' service_tier stamp (FairLock's pick)
        req_priority = _p if isinstance(_p, int) and not isinstance(_p, bool) else 0
        stat = RequestStat()                            # this request's live figures
        stat.task_id = next(self._task_seq)
        stat.spec_off = request_spec_off(sampling)
        with self.status_lock:
            self.status["queued"] += 1
            queued = True                               # counted as waiting until its turn comes (below, or in finally)
        hold = [False, False]                           # holds the FIFO (fair slices let go of it); counts as active
        asked = time.monotonic()
        try:
            yield from self._queue_wait(hold, cancel, priority=req_priority)   # (#483: keep-alives while queued)
            with self._turn(hold, cancel):
                with self.status_lock:
                    self.status["queued"] -= 1
                    queued = False
                waited = time.monotonic() - asked
                if waited >= QUEUE_LOG_S:               # a long wait is worth a line: it is what a wedged FIFO looked like
                    print(f"{self._log_tag()} this request waited {waited:.0f} s for the engine "
                          f"({self.fifo.waiting()} request(s) behind it)", flush=True)
                if cancel.is_set():
                    yield "done", {"finish": "cancel", "completion_tokens": 0}
                    return
                if self.stopping:
                    raise ValueError("the server is stopping: send the request again once the model is back")
                if self.vision is not None and self.vision.owed:   # memory an encode borrowed, not back yet
                    self.vision.settle()
                self.ensure_engine()   # after an idle unload, or issue #27: it died in an earlier request
                with self.status_lock:
                    self.status.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                       started=time.time(), tool=None, tail="", max_tokens=max_new, think_budget=0)
                    self.latest_request = stat
                    stat.prompt_tokens, stat.max_tokens = len(ids), max_new
                    self._take_slot(stat)      # (its [mntqN] log tag while several run; released in the finally)
                    self.active += 1
                    self.touch_telemetry()
                    counted = hold[1] = True
                    my_started = self.status["started"]
                    sess = (sampling or {}).get("_session")
                    if ledger is not None:
                        self._memory_guard(ledger, exclude_sid=sess[0] if sess else None)
                        predicted_reused = ledger.begin(sess, ids)
                        if isinstance(sampling, dict):   # spare paused sessions' seam checkpoints (keep=)
                            sampling["_keep"] = ledger.keep_hashes(exclude_sid=sess[0] if sess else None)
                            sampling["_minreuse"] = sessioncache.min_reuse_tokens(
                                predicted_reused, self.fifo.waiting() > 0)
                    self.last_request_at = time.time()
                before = getattr(self.engine, "last", None)
                last_print = time.time()
                if self.log_style == "llama":
                    slot_log("I", "launch_slot_", stat.task_id, "processing task, is_child = 0")
                # the thinking budget goes to the engine with the request: a reasoning block still open after that many
                # tokens is closed there (its next token is </think>) and the answer follows in the same decode.
                # The budget is the smallest of the config's ("thinking_budget"), a client's numeric thinking budget
                # (Anthropic thinking.budget_tokens) and - on a harness request, a code agent's tool-bearing turn - the
                # harness cap: strictly under HARNESS_THINK_MAX tokens, past which the turn must be the answer (a file
                # written or edited, a tool call, the final words), not more reasoning.  max_new (or the context left)
                # lowers it only when that output limit is tiny, THINK_TINY_LIMIT (1024) tokens or fewer - a side
                # request such as a title, which must still get an answer: a reserve is kept for it (a quarter, with a
                # preferred floor of MNTQ_GLM_THINK_RESERVE, 1024, capped at half the limit).  A larger limit is the
                # client's cap on the whole output and leaves the budget alone: a chat client's max_tokens=4096 used to
                # cut the thinking to ~3K tokens and close it while the model was still reasoning.  The forced </think>
                # also consumes one token of max_new, so account for it.  The same clamp applies whenever the budget can
                # never trigger inside max_new at all (budget >= limit: e.g. the xhigh default 32768 against a client's
                # 8192 cap): the model would burn the whole cap inside <think> and the request ends mid-reasoning with no
                # answer or tool call - the compaction/retry loop this prevents.  The reserve keeps room for the answer
                # or tool call after the forced close.  (think_budget_plan has the arithmetic.)
                in_think = bool(thinking) and self.think_end_id is not None   # (tracked with no budget too, #786)
                think_budget, soft, harness = think_budget_plan(self.think_budget, max_new, tools, sampling, in_think)
                with self.status_lock:
                    self.status["think_budget"] = think_budget   # (the progress line's cap, not max_tokens)
                budgeted = in_think and think_budget > 0   # (0 = no budget: the end token is still tracked)
                if budgeted:
                    sampling = {**(sampling or {}), "_think_budget": think_budget, "_think_end": self.think_end_id}
                    # the same budget in the text form the llama lane forwards (its sampler counts from the
                    # <think> opener and forces the end tag at the budget - the hard close Strata gets natively)
                    if getattr(self.template, "minimax", False):
                        sampling["_think_end_text"] = "</mm:think>"
                    else:
                        sampling["_think_start_text"] = "<think>"
                        sampling["_think_end_text"] = "</think>"
                    if soft is not None:
                        sampling["_think_soft"] = soft
                        if getattr(self.template, "deepseek", False):
                            stops = getattr(self, "_think_stops", None)
                            if stops is None:
                                stops = self._think_stops = think_stop_tables(self.tok)
                            if stops:
                                sampling["_think_stops"] = stops
                # MNTQ_DS4_RESTORE_POINTS: where the DeepSeek engine keeps restore points for this prompt (never a
                # client's own `_restore`; not with pictures, whose spans the engine reads whole)
                if sampling and "_restore" in sampling:
                    sampling = {k: v for k, v in sampling.items() if k != "_restore"}
                on, tail = restore_point_settings()
                if on and not emb and getattr(self.template, "deepseek", False):
                    pts = deepseek_restore_points(ids, self.ds_user_id, self.ds_system_id, tail)
                    if pts:
                        sampling = {**(sampling or {}), "_restore": pts}

                def attempts(prompt, left):
                    """The engine's tokens.  When its numbers went non-finite (a NaN or an infinity in a route: the
                    engine's ERR says "non-finite") before the first token, the engine has dropped that conversation's
                    state and the request runs once more, its prompt read from token 0."""
                    for again in (False, True):
                        guard = loop_guard.ToolSafeGuard(self.think_end_id, parser.state == "reasoning",
                                                         piece=self._guard_piece()) \
                            if guard_on else None       # (serve/loop_guard.py; a fresh one for a run again; leaves tool calls alone)
                        guards[:] = [guard] if guard is not None else []
                        sliced, got = self._sliced(prompt, left, sampling, cancel, emb, hold, stat, guard), 0
                        try:
                            for t in sliced:
                                got += t is not None
                                yield t
                            return
                        except ValueError as e:
                            if again or got or NONFINITE not in str(e):
                                raise
                            print(f"[mntq] the engine's numbers went non-finite before the answer started ({e}): "
                                  "running the request again from token 0", flush=True)
                        finally:
                            sliced.close()
                def segments():
                    """attempts(), and after a blocked call (seg["next"]) the engine again on that prompt.  That prompt
                    also holds the server's own tokens (the call's result or KEEP_NOTE, a steer), which max_new - n
                    does not count: the context's room caps it too (with an unlimited max_new, prepare's room, the
                    engine rejected prompt + max_new + CTX_SLACK > context)."""
                    while True:
                        room = self.engine.max_context - CTX_SLACK - len(seg["prompt"])
                        yield from attempts(seg["prompt"], max(1, min(max_new - n, room)))
                        if seg["next"] is None or cancel.is_set() or self.stopping:
                            return
                        seg["prompt"], seg["next"], seg["ids"] = seg["next"], None, []

                def flush():
                    nonlocal sent_call, answered
                    for ev in pending:
                        sent_call = sent_call or ev.kind == "tool_call"
                        answered = answered or ev.kind != "reasoning"
                        yield "event", ev
                    pending.clear()

                def blocked_call():
                    """The key of the blocked call that alone ends what this engine call wrote, else None."""
                    calls = [ev for ev in pending if ev.kind == "tool_call"]
                    if sent_call or len(calls) != 1 or not calls[0].complete or \
                            any(ev.kind == "content" and ev.text.strip() for ev in pending):
                        return None
                    key = (calls[0].call.name, loop_guard.args_key(calls[0].call.arguments))
                    return key if key in blocked else None

                guard_on = self._loop_guard_on(sampling)
                gen = segments()
                answered = bool(pre_events)             # any answer (text or a call) went out yet
                for ev in pre_events:                   # a required call's opening (prepare put it in the prompt)
                    yield "event", ev
                try:
                    for t in gen:
                        if t is None:                   # heartbeat while the engine is quiet
                            last_print = self._progress(last_print)
                            pr = getattr(self.engine, "progress", None)   # (read, total, reuse, ms), the PP parse
                            yield "ping", ({"total": pr[1], "cache": pr[2], "processed": pr[0],
                                            "time_ms": round(pr[3])} if pr and len(pr) >= 4 else None)
                            continue
                        if t is LOOP_STOP:              # the loop guard ended the answer (a loop that persisted)
                            finish = "stop"
                            g = guards[0] if guards else None
                            if g is not None and g.events and g.events[-1].where == "tool call":
                                # a tool call it could not break (see loop_guard.ToolSafeGuard): the call is half
                                # written, so "length" - the client must not run the arguments, and asks again
                                finish = "length"
                            if held:
                                for ev in parser.feed(held):
                                    answered = answered or ev.kind != "reasoning"
                                    yield "event", ev
                                held = ""
                            if not answered:             # (a model with no end-of-thinking token, still thinking)
                                yield "event", Event("content", LOOP_STOP_NOTE)
                            break
                        n += 1
                        if my_first is None:
                            my_first = time.time()
                        raw_ids.append(t)
                        end_think = bool(in_think and t == self.think_end_id)
                        if end_think:
                            in_think = False
                            if think_budget > 0 and n == think_budget + 1:
                                print(f"[mntq] thinking reached its budget ({think_budget} tokens"
                                      f"{f', {soft} + {think_budget - soft} without a sentence end' if soft else ''})"
                                      ": closed, answering", flush=True)
                        text, stopped = detok.push(t), False
                        if end_think and parser.token_only_end:
                            text = ""            # (the token's own text: the reasoning ends at the token, the tag is no one's text)
                        if t in self.stop_ids and parser.state == "reasoning" and not answered and not called \
                                and not pending:
                            # a marker inside the thinking is the model's own text - it quotes the server's own markers
                            # while it works on them - not the turn's end: skip its token and go on.  At the engine's own
                            # EOS token the engine ends there, though: then the server goes on from the quote with a note
                            # as the server's (the thinking continues; the answer's own markers still end the turn, the
                            # answer's)
                            if t not in self.eos_ids:
                                continue
                            if think_resume is None or think_restarts >= THINK_RESTARTS:
                                finish = "stop"
                                break
                            think_restarts += 1
                            print(f"[mntq] thinking: an end-of-turn marker inside it is a quote - going on with the "
                                  f"thinking ({think_restarts}. of {THINK_RESTARTS})", flush=True)
                            ids_k, thinks = think_resume
                            steer = self.tok.encode(loop_guard.keep_steer(think_restarts)) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                            parser, detok, held, said[:] = new_parser(thinks), Detokenizer(self.tok), "", []
                            in_think = thinks and bool(thinking) and self.think_end_id is not None
                            continue
                        # a marker the model wrote as its answer's text - quoted, in a code fence, a tool call's body - is
                        # not the turn's end (the stream's own parser has the same rule for calls)
                        quoted = t in self.stop_ids and t not in self.eos_ids and (
                            parser.call_opened or CALL_START in held + text or parser.in_code_after(held + text))
                        if t in self.stop_ids and not quoted:
                            finish = "stop"
                            key = blocked_call() if blocked else None
                            if key is None and keep is not None and not called and kept < loop_guard.KEEP_MAX and \
                                    (not answered or loop_guard.stops_short("".join(said), keep[2])):
                                # it would end the turn in a conversation that repeats itself: with nothing at all,
                                # or with nothing new (talk about its loop, what it said before), it goes on - the
                                # note answered, never thought about: an answer that already went out keeps its
                                # reasoning closed (the continuation opens none: #640's thinking, retracted)
                                kept += 1
                                self._kept_going(kept, "".join(said))
                                ids_k, thinks, _ = keep
                                if answered and thinks and self.think_end_id is not None:
                                    ids_k, thinks = [*ids_k, self.think_end_id], False
                                    sampling = {k: v for k, v in (sampling or {}).items()
                                                if k not in ("_think_budget", "_think_soft", "_think_end", "_think_stops",
                                                             "_think_start_text", "_think_end_text")}
                                steer = self.tok.encode(loop_guard.keep_steer(kept)) if thinks else []
                                seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                                sampling = loop_guard.block_sampling(sampling, kept)
                                parser, detok, held, said[:] = new_parser(thinks), Detokenizer(self.tok), "", []
                                in_think = thinks and bool(thinking) and self.think_end_id is not None
                                continue
                            if key is None and act_tries == 0 and harness and budgeted and act_suffix is not None \
                                    and not answered and not called and not pending and n < max_new:
                                # a harness request spent its thinking budget and then ended the turn with nothing
                                # (no answer, no tool call): one more engine call on the same answer, after the
                                # server's note that tells it to act - write/edit the file, call the tool - with
                                # thinking closed, so its next words are the answer or the call (Service.prepare
                                # built the note's suffix into the prompt's template)
                                act_tries += 1
                                print("[mntq] harness: the thinking ended and the model stopped with no answer or tool "
                                      "call - one more call, told to act", flush=True)
                                ids_a = act_suffix[0]
                                seg["next"] = list(seg["prompt"]) + seg["ids"] + list(ids_a)
                                sampling = {k: v for k, v in (sampling or {}).items()
                                            if k not in ("_think_budget", "_think_soft", "_think_end", "_think_stops",
                                                         "_think_start_text", "_think_end_text", "_act_suffix")}
                                parser, detok, held, said[:] = new_parser(False), Detokenizer(self.tok), "", []
                                in_think = False
                                continue
                            if key is None:
                                break
                            rep, suffix, thinks = blocked[key]
                            pending.clear()             # the call never goes out
                            called = False
                            tries[key] = tries.get(key, 0) + 1
                            self._tool_blocked(rep, tries[key])
                            # the server answers it: the call's result and a note in the prompt, and the model's next
                            # thinking starts a step away from it (never the end: it goes on until it does something
                            # else; from the 2nd time a little hotter)
                            steer = self.tok.encode(loop_guard.block_steer(rep, key[1], tries[key])) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + suffix + steer
                            sampling = loop_guard.block_sampling(sampling, tries[key])
                            parser, detok, held, said[:] = new_parser(), Detokenizer(self.tok), "", []
                            in_think = bool(thinking) and self.think_end_id is not None
                            continue
                        seg["ids"].append(t)
                        if parser.state == "reasoning":
                            reasoning_tokens += 1
                        if n_top is not None:
                            e = logprob_entry(self.tok, t, n_top)
                            if e is not None:
                                lp_wait.append(e)
                        stops = (self.stop_texts + client_stops) if parser.state != "reasoning" else []
                        if quoted:
                            held = ""           # (its own token is a marker's whole text: not a marker's start)
                        elif stops:
                            held += text
                            hits = [(i, s) for s, i in ((s, held.find(s)) for s in stops) if i >= 0]
                            if hits:
                                cut, s = min(hits)
                                # a marker the model wrote as its text - quoted, in a code fence, a template's docs -
                                # is not the marker: an answer about this very server's markers would end the turn there
                                # (the stream's own parser has the same rule).  The scan keeps the text
                                # and looks for a real one, on the next piece.  A client's own stop string stops
                                # wherever it is, as the API says (a closing fence, a newline in code).
                                if s not in client_stops and (parser.in_code_after(held[:cut]) or parser.call_opened
                                                              or CALL_START in held[:cut]):
                                    text, held, stopped = held, "", False
                                else:
                                    text, held, stopped = held[:cut], "", True
                                if not text:
                                    lp_wait.clear()   # (the marker's own tokens: no text of the answer)
                                matched = s if s in client_stops and s not in self.stop_texts else None
                            else:               # keep back the longest tail that could still grow into a marker
                                k = max((j for s in stops for j in range(1, len(s))
                                         if held.endswith(s[:j])), default=0)
                                text, held = held[:len(held) - k], held[len(held) - k:]
                        was = parser.state
                        evs = with_lp(parser.close_reasoning() if end_think and parser.token_only_end
                                      else parser.feed(text), was)
                        if not blocked:
                            evs = rep_guard.feed(evs)
                        self._say_malformed(parser)
                        self._note(n, evs, stat)
                        last_print = self._progress(last_print)
                        for ev in evs:
                            if ev.kind == "content":
                                said.append(ev.text)
                            elif ev.kind == "tool_call":
                                called = True
                            if blocked and (pending or ev.kind.startswith("tool")):
                                pending.append(ev)      # (a call: held back until the answer ends)
                            else:
                                answered = answered or ev.kind != "reasoning"
                                yield "event", ev
                            if single_tool and ev.kind == "tool_call" and ev.complete:
                                stopped = True
                                break
                        if stopped:
                            finish = "stop"
                            break
                    for ev in rep_guard.flush():   # a held repeat never matched: drop it (see _RepeatGuard)
                        yield "event", ev
                    yield from flush()
                    if held:                    # the run ended on what only looked like a marker's start
                        was = parser.state
                        for ev in with_lp(parser.feed(held), was):
                            yield "event", ev
                        held = ""
                    if cancel.is_set():
                        finish = "cancel"
                except EngineDied as e:
                    finish = "error"
                    note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                    print(f"[mntq] {e}. {note} The next request starts the engine again."
                          f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                          flush=True)
                    raise
                except ValueError as e:                 # the engine's ERR line (it may have ended after it)
                    if NONFINITE in str(e) and n > 0:
                        # an answer already under way: it ends here (what was sent stands), and the engine has
                        # dropped the conversation's state, so the next turn reads it from token 0
                        finish = "length"
                        print(f"[mntq] the engine's numbers went non-finite after {n} tokens ({e}): the answer ends "
                              "there", flush=True)
                        yield from flush()
                        if held:
                            was = parser.state
                            for ev in with_lp(parser.feed(held), was):
                                yield "event", ev
                            held = ""
                    else:
                        finish = "error"
                        print(f"[mntq] the engine reported an error: {e}", flush=True)
                        if getattr(e, "body", None):                    # (a malformed tool call: the whole of it, #613)
                            print(f"[mntq] the malformed tool call, whole ({len(e.body)} characters): {e.body!r}", flush=True)
                        raise
                finally:
                    gen.close()                         # STOP+drain to THIS request's DONE while still holding the
                    #                                     fifo, so a stop-token break can't leave the shared engine
                    #                                     queue mid-drain for the next request to read as its own DONE
        except GeneratorExit:                           # the client disconnected mid-stream
            finish = "disconnect"
            raise
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
            book = None                                 # (the savings' count: after the lock, it writes a file)
            with self.status_lock:
                self.current_requests.discard(stat)   # (the slot is released below, after its done line)
                if counted:
                    # only this request's DONE counts: same object means no DONE arrived (death, error, disconnect)
                    last = dict(getattr(self.engine, "last", {}) or {}) \
                        if getattr(self.engine, "last", None) is not engine_last0 else {}
                    last = fold_pp_reuse(last, getattr(self.engine, "progress", None), len(ids))
                    started = my_started
                    loaded = str((getattr(self.engine, "info", {}) or {}).get("cvec", 0)) not in ("0", "", "None")
                    hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                    row = {
                        "projection": (sampling or {}).get("experimental_speed_projection") is not False
                        if loaded else None,
                        "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                        "api": (sampling or {}).get("_api"),
                        "prefill_tok_s": round((len(ids) - (last.get("reused") or 0)) / (last["prompt_ms"] / 1000), 1)
                        if last.get("prompt_ms") and len(ids) > (last.get("reused") or 0) else None,
                        "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                        "engine_generated": last.get("generated"),
                        "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                        "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                        if n and last.get("generated") and last.get("decode_ms") else None,
                        "hit_rate": hit_rate,
                        # the drafts offered and kept (the engine's DONE line; None: it reported none)
                        "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
                        "predicted_reused": predicted_reused, "outlen": outlen_bucket,
                        "session": sessioncache.short_id(sess[0] if sess else None),
                        "spec_off": stat.spec_off,
                        "loop_guard": guards[0].summary() if guards and guards[0].events else None}
                    self.history.append(row)
                    t = self.totals
                    self._note_peak(row["decode_tok_s"], n, started)
                    t["requests"] += 1
                    t["prompt_tokens"] += len(ids)
                    t["reused"] += last.get("reused") or 0
                    t["output_tokens"] += n
                    book = (len(ids), last.get("reused") or 0, n)
                    t["prompt_ms"] += last.get("prompt_ms") or 0.0
                    t["decode_ms"] += last.get("decode_ms") or 0.0
                    # outcome / outlen / TTFT totals (Prometheus below): a DONE is completed, a client
                    # gone before one is cancelled, anything else that was counted but never answered failed
                    _done = last.get("prompt_ms") is not None
                    _oc = t.setdefault("outcomes", {"completed": 0, "cancelled": 0, "failed": 0})
                    _oc["completed" if _done else "cancelled" if finish in ("cancel", "disconnect") else "failed"] += 1
                    _ol = t.setdefault("outlen", {"short": 0, "long": 0, "unknown": 0})
                    _ol[outlen_bucket] = _ol.get(outlen_bucket, 0) + 1
                    if _done and my_first and my_started:
                        _ttft = my_first - my_started
                        if _ttft >= 0:
                            _bk = t.setdefault("ttft_buckets", [0] * (len(TTFT_BUCKETS_S) + 1))
                            for _i, _edge in enumerate(TTFT_BUCKETS_S):
                                if _ttft <= _edge:
                                    _bk[_i] += 1
                                    break
                            else:
                                _bk[-1] += 1
                            t["ttft_sum_s"] = t.get("ttft_sum_s", 0.0) + _ttft
                            t["ttft_count"] = t.get("ttft_count", 0) + 1
                    fresh = getattr(self.engine, "last", None)
                    if fresh is not None and fresh is not before:      # the engine's clock for THIS request
                        timings = request_timings(len(ids), n, last)
                        self.last_timings = dict(timings, at=int(time.time())) if timings else None
                    self.last_request_at = time.time()
                    now = time.time()
                    el = now - my_started
                    ft = my_first
                    # the engine's decode clock when there is one (the Monitor's row); else the tokens after the first
                    # over the time since it - `n / span` read a one-token answer as thousands of tok/s
                    rate = last["generated"] / (last["decode_ms"] / 1000) if n and last.get("generated") and \
                        last.get("decode_ms") else (n - 1) / (now - ft) if ft and n > 1 and now > ft else 0.0
                    hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                    # the speculative drafts the engine offered and kept (DONE's fields; nothing when it reported none)
                    draft_msg = ""
                    if last.get("drafts_offered"):
                        off, acc = int(last["drafts_offered"]), int(last.get("drafts_accepted") or 0)
                        draft_msg = f", drafts {acc}/{off} accepted ({100 * acc / off:.0f}%)"
                    if self.log_style == "llama":
                        self._log_timings(stat.task_id, last, len(ids), n, el)
                    else:
                        print(f"{self._log_tag(stat)} done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                              f"({finish}, cancel={cancel.is_set()}){hit_msg}{draft_msg}", flush=True)
                    if os.environ.get("STRATA_DEBUG") and raw_ids:
                        print(f"{self._log_tag(stat)} raw: {self.tok.decode(raw_ids)!r}", flush=True)
                self._release_slot(stat)
                if queued:                              # never started (a cancel, an error while waiting): not waiting now
                    self.status["queued"] -= 1
                if hold[1]:
                    hold[1] = False
                    self.active -= 1
                self.status["busy"] = self.active > 0
            if book is not None and self.savings is not None:
                self.savings.add(*book)
            if book is not None and ledger is not None:   # outside the lock: the block hashing takes ms
                ledger.finish(sess, ids, last.get("reused"), n, last.get("prompt_ms") is not None, predicted_reused,
                              open_tokens=(sampling or {}).get("_open"))
        was = parser.state
        for ev in with_lp(parser.finish(), was):
            yield "event", ev
        self._say_malformed(parser)
        yield "done", {"finish": finish, "completion_tokens": n, "reasoning_tokens": reasoning_tokens,
                       "reused": (timings or {}).get("cache_n", 0),
                       "timings": timings, "stop_sequence": matched if finish == "stop" else None}


def own_prompt_figures(last: dict, n_prompt: int) -> dict:
    """A request's figures when its last engine call went on from what it had written (after the loop guard or a fair
    slice): that call's prompt was the request's prompt plus the tokens kept, all of them in the conversation cache,
    so its prompt_tokens and reused count those too - a guarded answer reported 5,919 cached tokens of a 246-token
    prompt.  The request's own: its prompt, and what the cache held of it (the call's reused less the kept tokens)."""
    extra = int(last.get("prompt_tokens") or 0) - n_prompt
    reused = max(0, min(n_prompt, int(last.get("reused") or 0) - max(0, extra)))
    return dict(last, prompt_tokens=n_prompt, reused=reused)


def fold_pp_reuse(last, progress, n_prompt):
    """Fold the prompt read's reuse figure into an engine DONE's figures: the PP lines report what the
    conversation cache already held when the mount happened, which is the mounted token count even when the
    DONE line's own reused field is absent or 0 (seen live: repeats answered in ~10-40 ms with usage still
    reporting cached_tokens 0).  The larger of the two, capped at this request's prompt, wins."""
    if last and progress and len(progress) > 2 and progress[2]:
        reused = max(int(last.get("reused") or 0), min(int(n_prompt), int(progress[2])))
        if reused:
            last["reused"] = reused
    return last


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # the speculative drafts, as llama.cpp names them (from PR #83, @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


# ------------------------------------------------------------------------------------------------ llama.cpp log
_LOG_T0 = time.time()


def _llama_stamp() -> str:
    """llama.cpp's console timestamp: minutes since start, seconds, milliseconds, microseconds."""
    el = time.time() - _LOG_T0
    us = int((el - int(el)) * 1_000_000)
    total = int(el)
    return f"{total // 60}.{total % 60:02d}.{us // 1000:03d}.{us % 1000:03d}"


def srv_log(level: str, func: str, msg: str) -> None:
    """A line as llama-server's SRV_* macros print it (`srv  <func>: <msg>`)."""
    print(f"{_llama_stamp()} {level} srv  {func:>12.12s}: {msg}", flush=True)


def slot_log(level: str, func: str, task: int, msg: str, slot_id: int = 0) -> None:
    """A line as llama-server's SLT_* macros print it (`slot <func>: id N | task N | <msg>`)."""
    print(f"{_llama_stamp()} {level} slot {func:>12.12s}: id {slot_id:2d} | task {task} | {msg}", flush=True)


def _timing_line(label: str, ms: float, n: int) -> str:
    per = ms / n if n else 0.0
    rate = n / (ms / 1000) if ms > 0 else 0.0
    return (f"{label} = {ms:10.2f} ms / {n:5d} tokens "
            f"({per:8.2f} ms per token, {rate:8.2f} tokens per second)")


def _debug_dump(kind, obj):
    """STRATA_DEBUG_PROMPT=1: append one JSON line per capture to $STRATA_DEBUG_PROMPT_FILE (default
    debug-prompt.jsonl in the cwd): the raw client request ("req") and each rendered prompt with its
    token ids' hash ("render") - for comparing this server's frontend conversion/rendering against
    llama.cpp's on the identical request. Off unless the env is set; failures to write are ignored."""
    path = os.environ.get("STRATA_DEBUG_PROMPT_FILE") or "debug-prompt.jsonl"
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": kind, "t": time.time(), **obj}, ensure_ascii=False) + "\n")
    except OSError:
        pass


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set STRATA_DEBUG=1 to enable."""
    if not os.environ.get("STRATA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[mntq] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names, search=False, search_keys=None):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's).

    `search`: this request also offered serve/web_search.py's `web_search` tool (the web app's toggle), executed
    here the same way - `hub` may be None then.  Its rounds are capped at web_search.MAX_TOOL_ROUNDS."""
    max_rounds = int(hub.settings["max_rounds"]) if hub is not None else web_search.MAX_TOOL_ROUNDS
    total, rounds, search_rounds, done = 0, 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if run_them and search and any(c.name == web_search.TOOL_NAME for c in calls):
            if search_rounds >= web_search.MAX_TOOL_ROUNDS:   # its own tighter cap: each round adds prompt text
                yield "mcp", {"event": "limit", "max_rounds": web_search.MAX_TOOL_ROUNDS}
                run_them = False
            else:
                search_rounds += 1
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            mine = search and c.name == web_search.TOOL_NAME
            if mine:
                server_name, tool = "web", web_search.TOOL_NAME
            elif hub is not None:
                s, tool = hub.routes().get(c.name, (None, c.name))
                server_name = s.name if s else None
            else:
                server_name, tool = None, c.name
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": server_name,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box, mine=mine):
                try:
                    box["r"] = web_search.call_tool(c.arguments, cancel, keys=search_keys) if mine \
                        else hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[mntq] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        deepseek = getattr(svc.template, "deepseek", False)
        messages.append({"role": "assistant", "content": "".join(text) if deepseek else "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning) if deepseek else "".join(reasoning).strip()}
                            if reasoning else {}),
                         "tool_calls": [{"id": c.id, "function": {"name": c.name, "arguments": c.arguments}}
                                        for c in calls]})
        messages += [{"role": "tool", "tool_call_id": c.id, "content": r} for c, r in zip(calls, results)]
        # a required tool call applies to the first answer only: after the tools ran, the model answers freely
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_prefill", "_blocked")}
        sampling = {k: v for k, v in (sampling or {}).items() if k != "_prefill"}
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, guard=svc._loop_guard_on(sampling),
                                             api=sampling.get("_api"))
        sampling["_blocked"] = kw.get("_blocked")
        sampling["_think_resume"] = kw.get("_think_resume")
        sampling["_open"] = kw.get("_open")
        sampling["_think_req"] = kw.get("_think_req")
        sampling["_act_suffix"] = kw.get("_act_suffix")
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


def run_with_web_search(svc: Service, req: dict, messages, tools, kw, max_new, max_req, cancel, hub, mcp_names,
                        search_keys=None, expose_tool=True):
    """The web app's Web Search toggle (`"web_search": true`), as a run generator for openai_chunks: announces
    the search ("Searching the web…" in the page, as a running web_search tool block), searches on a worker
    thread while heartbeats flow, injects the capped snippets into the latest user message, prepares that
    prompt and hands over to run_with_mcp - which also executes any web_search call the model then writes
    itself.  So a model with native tool calling gets the tool, and every model gets the prefetch below as the
    universal fallback.  A failed search injects nothing and the answer runs as it would have without it."""
    query = web_search.query_from_messages(messages)
    sid = "web_search_" + uuid.uuid4().hex[:12]
    yield "mcp", {"event": "searching", "id": sid, "name": web_search.TOOL_NAME, "server": "web",
                  "tool": web_search.TOOL_NAME, "arguments": {"query": query} if query else {}}
    started, results, truncated = time.monotonic(), [], False
    if query and not cancel.is_set():
        box = {}

        def work():
            try:
                box["results"] = web_search.search(query, keys=search_keys)
            except Exception:                                # noqa: BLE001 - search() never raises by contract; belt and braces
                box["results"] = []

        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                worker.join(1.0)
                if cancel.is_set():
                    break                                    # (abandoned: the daemon search finishes unseen)
                if worker.is_alive():
                    yield "ping", None
        except GeneratorExit:
            cancel.set()                                     # the client is gone: stop before preparing anything
            raise
        results = box.get("results") or []
    ms = int((time.monotonic() - started) * 1000)
    if cancel.is_set():
        yield "mcp", {"event": "result", "id": sid, "ok": False, "text": "error: stopped", "chars": 0,
                      "truncated": False, "ms": ms}
        yield "done", {"finish": "cancel", "completion_tokens": 0, "prompt_tokens": 0}
        return
    if results:
        text, truncated = web_search.format_results(results, query)
        ok = True
    elif query:
        text, ok = "error: web search found nothing (offline, or every provider failed)", False
    else:
        text, ok = "error: there is no text in the latest message to search for", False
    print(f"[mntq] web search for {query[:80]!r}: {'ok' if ok else 'no results'}, {len(results)} result(s) in "
          f"{ms / 1000:.1f} s", flush=True)
    yield "mcp", {"event": "result", "id": sid, "ok": ok, "text": text, "chars": len(text),
                  "truncated": truncated, "ms": ms}
    injected = web_search.inject(messages, results, query)
    ids, thinking, max_new = svc.prepare(injected, tools, kw, max_new, guard=svc._loop_guard_on(req),
                                         api=req.get("_api"))
    if kw.get("_prefill"):                                 # a required call starts the answer (as _openai does)
        req["_prefill"] = kw["_prefill"]
    req["_blocked"], req["_think_resume"] = kw.get("_blocked"), kw.get("_think_resume")
    req["_open"], req["_think_req"], req["_act_suffix"] = kw.get("_open"), kw.get("_think_req"), kw.get("_act_suffix")
    _debug_req("openai", req, injected, tools, max_new, thinking, len(ids))
    yield from run_with_mcp(svc, hub, injected, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                            mcp_names, search=expose_tool, search_keys=search_keys)


# ------------------------------------------------------------------------------------------------ OpenAI
def json_from_text(text: str) -> str:
    """The JSON in an answer that was asked for JSON: the answer itself when it parses, else the inside of its first
    code fence, else the first object or array in it; the text as it was when none parses."""
    s = text.strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    for c in candidates:
        try:
            json.loads(c)
            return c
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", s):
        try:
            _, end = dec.raw_decode(s, m.start())
            return s[m.start():end]
        except ValueError:
            continue
    return text


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `strata_mcp` field, which only the web app reads."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
    # the model as the client named it (llama.cpp echoes the requested alias; a harness configured with
    # its own model id should not see a different one stamped on every chunk)
    model = req.get("model") if isinstance(req.get("model"), str) and req.get("model") else svc.model

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "system_fingerprint": SYSTEM_FINGERPRINT,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    incomplete = False                             # a streamed call the parser marked incomplete (malformed): its
    #                                              # arguments went out truncated, so the finish must say "length"
    # response_format json_object / json_schema: the answer is held and its JSON sent alone at the end (Strata #762)
    rf = req.get("response_format")
    json_mode = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    held, held_lp = [], []
    # logprobs (a request that asks): a text chunk's choice carries its tokens' entries - OpenAI's `content` for the
    # answer, and `reasoning_content` (as the delta's field of that name) for the reasoning
    want_lp = logprobs_asked(req) is not None

    def text_chunk(delta, entries, key="content"):
        c = chunk(delta)
        if want_lp:
            lp = {"content": [], "refusal": None}
            lp[key] = list(entries or [])
            c["choices"][0]["logprobs"] = lp
        return c

    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel):
        # ^ kind "ping": x carries the prompt's progress (total, cache, processed, time_ms) while the engine reads,
        #   or None while this request just waits (queued again, an MCP round's engine work)
        if kind == "ping":
            if req.get("return_progress") and req.get("stream") and isinstance(x, dict):
                c = chunk({})
                c["prompt_progress"] = x          # llama.cpp's field: the prompt read's progress, for a client's bar
                yield c
            else:
                yield None
        elif kind == "mcp":
            c = chunk({})
            c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                # llama.cpp's delta shape: both keys present, the inactive one empty - strict delta
                # accumulators in harnesses should not have to default a missing key
                yield text_chunk({"content": "", "reasoning_content": ev.text}, ev.logprobs, "reasoning_content")
            elif ev.kind == "content" and ev.text:
                if json_mode:
                    held.append(ev.text)
                    held_lp += ev.logprobs or []
                    continue
                yield text_chunk({"content": ev.text, "reasoning_content": ""}, ev.logprobs)
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                call = ev.call.to_openai(arguments="")      # llama.cpp sends the name first, arguments after -
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], **call}]})   # as "" here, not absent
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                incomplete = incomplete or not ev.complete
                continue
            elif ev.kind == "tool_call":
                incomplete = incomplete or not ev.complete
                yield chunk({"tool_calls": [{"index": calls, **ev.call.to_openai()}]})
                calls += 1
        else:
            if held:
                yield text_chunk({"content": json_from_text("".join(held))}, held_lp)
            finish = "length" if incomplete else ("tool_calls" if calls and x["finish"] == "stop"
                                                  else {"cancel": "stop"}.get(x["finish"], x["finish"]))
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            usage = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                     "total_tokens": pt + x["completion_tokens"],
                     # the part of the prompt the conversation cache already held (OpenAI's field)
                     "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0},
                     # the thinking share of the completion (OpenAI's field; the Responses surface had it, Chat did not)
                     "completion_tokens_details": {"reasoning_tokens": x.get("reasoning_tokens") or 0}}
            # llama.cpp: usage goes in a last chunk with an empty `choices`, and only when the client asks for it
            # (stream_options.include_usage).  Without that ask the web app still gets it on the finish chunk.
            if (req.get("stream_options") or {}).get("include_usage"):
                yield last
                last = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "system_fingerprint": SYSTEM_FINGERPRINT, "choices": [], "usage": usage}
            else:
                last["usage"] = usage
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            yield last


def carry_embeddings(local, path, chunks):
    """`Service.embeddings` is thread-local (the request thread prepares the prompt and sets the image embeddings
    file).  A strata_resume answer runs its chunks on the job thread, which would see no file: the image's place
    in the prompt then went to the engine as plain pad tokens and the model answered about a black / blank picture."""
    local.path = path                                  # runs on the thread that first pulls from the generator
    yield from chunks


ACTIVE_CANCELS = set()
ACTIVE_CANCELS_LOCK = threading.Lock()


def watch_client(handler, cancel: threading.Event, every: float = 0.1) -> None:
    """A request's client watched on its own thread (#314): an API request writes nothing while it waits in the queue,
    and a non-streamed one nothing until its answer is done, so a client that timed out or went away was only noticed
    at its first write - queued requests nobody waited for any more piled up for hours, and each then ran its whole
    answer.  A connection the client closed (or reset) reads as end-of-file: `cancel` is set, the request leaves the
    queue (or its engine work stops).  Data the client sent meanwhile (its next request on a kept-alive connection) is
    not an end.  The watch ends with the request's cancel, the connection, or the next request on that connection
    (one watch a connection)."""
    import select
    import socket
    conn, token = handler.connection, object()
    handler._client_watch = token
    with ACTIVE_CANCELS_LOCK:
        ACTIVE_CANCELS.add(cancel)

    def watch():
        try:
            while not cancel.wait(every) and getattr(handler, "_client_watch", None) is token:
                try:
                    ready, _, _ = select.select([conn], [], [], 0)
                    if ready and conn.recv(1, socket.MSG_PEEK) == b"":
                        cancel.set()
                        return
                except ConnectionError:                     # (reset by the client: gone)
                    cancel.set()
                    return
                except OSError:
                    # Windows/closed/reset sockets can raise OSError instead of ConnectionError.  Any socket error here
                    # means we cannot confirm the client is still listening; cancel instead of letting the engine run.
                    cancel.set()
                    return
                except ValueError:                          # (closed by this server: the request is done)
                    return
        finally:
            with ACTIVE_CANCELS_LOCK:
                ACTIVE_CANCELS.discard(cancel)
    threading.Thread(target=watch, name="client-watch", daemon=True).start()


class StreamJob:
    """A web-app answer that outlives its connection (the request's `strata_resume`): a thread runs its chunks into
    `items` and any reader streams them from an index (GET /v1/strata/stream?id=&from=), so a phone whose screen
    sleeps mid-answer reconnects and carries on instead of losing it.  Only POST /v1/strata/cancel (the app's Stop)
    cancels it - a dropped connection does not.  POST /v1/strata/escape-thinking sets `escape`: the generation
    closes the thinking at its next sentence or line end and answers (Service._sliced)."""

    ORPHAN_S = 300   # a running answer nobody has read for this long (the page was closed) is cancelled

    def __init__(self, jid: str, chunks, cancel: threading.Event, escape: threading.Event = None):
        self.id, self.cancel = jid, cancel
        self.escape = escape if escape is not None else threading.Event()
        self.items: list = []
        self.done, self.ended = False, None
        self.readers, self.unread_since = 0, time.time()
        self.cv = threading.Condition()
        threading.Thread(target=self._run, args=(chunks,), daemon=True, name="strata-job").start()
        threading.Thread(target=self._watch, daemon=True, name="strata-job-watch").start()

    def reader(self, on: bool):
        with self.cv:
            self.readers += 1 if on else -1
            if self.readers == 0:
                self.unread_since = time.time()

    def _watch(self):
        while not self.done:
            time.sleep(5)
            with self.cv:
                orphan = not self.done and self.readers == 0 and time.time() - self.unread_since > self.ORPHAN_S
            if orphan:
                print(f"[mntq] nobody read answer {self.id} for {self.ORPHAN_S} s: stopped", flush=True)
                self.cancel.set()
                return

    def _add(self, c):
        with self.cv:
            self.items.append(c)
            self.cv.notify_all()

    def _run(self, chunks):
        try:
            for c in chunks:
                if c is not None:                      # heartbeats: each reader writes its own
                    self._add(c)
        except EngineDied as e:
            self._add({"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}})
        except Exception as e:  # noqa: BLE001 - the engine's ERR after the stream started, or anything else
            self._add({"error": {"type": "server_error", "message": str(e)}})
        finally:
            with self.cv:
                self.done, self.ended = True, time.time()
                self.cv.notify_all()

    def wait(self, n: int, timeout: float):
        """The items from index n (waiting up to `timeout` for one) and whether the answer is complete."""
        with self.cv:
            if len(self.items) <= n and not self.done:
                self.cv.wait(timeout)
            return self.items[n:], self.done


JOBS: dict[str, StreamJob] = {}
JOBS_LOCK = threading.Lock()


def jobs_put(job: StreamJob) -> None:
    """Keeps the live answers and the finished ones of the last 15 minutes (at most 8)."""
    with JOBS_LOCK:
        now = time.time()
        for j in JOBS.values():                    # a new answer: one still running with nobody reading it goes
            if not j.done and j.readers == 0:
                j.cancel.set()
        for k in [k for k, j in JOBS.items() if j.done and now - (j.ended or now) > 900]:
            del JOBS[k]
        while len(JOBS) >= 8:
            old = min(JOBS.values(), key=lambda j: (not j.done, j.ended or now))
            del JOBS[old.id]
        JOBS[job.id] = job


def openai_collect(chunks, logprobs: bool = False) -> dict:
    """The chunks as one chat.completion; `logprobs` (the request asked): the choice's logprobs, every text chunk's
    entries in order - OpenAI's `content`, and `reasoning_content` when there was reasoning."""
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    lp_content, lp_reasoning = [], []
    usage = timings = None
    for c in chunks:
        if c is None or c.get("prompt_progress"):  # a heartbeat, a prompt-progress chunk: not answer content
            continue
        if c.get("strata_mcp"):
            mcp.append(c["strata_mcp"])
        if c.get("usage"):
            usage = c["usage"]                       # llama.cpp's separate usage chunk (choices: [])
        if c.get("timings"):
            timings = c["timings"]
        choices = c.get("choices") or []
        if not choices:
            continue
        lp = choices[0].get("logprobs") or {}
        lp_content += lp.get("content") or []
        lp_reasoning += lp.get("reasoning_content") or []
        d = choices[0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            if tc.get("namespace") is not None:
                cur["namespace"] = tc["namespace"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    # llama.cpp's non-streaming shape: content is "" (not null) for a tool-call-only answer, and
    # reasoning_content is present (possibly empty) rather than omitted
    msg = {"role": "assistant", "content": "".join(content), "reasoning_content": "".join(reasoning)}
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "system_fingerprint": SYSTEM_FINGERPRINT,
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": usage or last["usage"]}
    if logprobs:
        out["choices"][0]["logprobs"] = {"content": lp_content, "refusal": None,
                                         **({"reasoning_content": lp_reasoning} if lp_reasoning else {})}
    if timings:
        out["timings"] = timings
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    mid = "msg_" + uuid.uuid4().hex[:24]
    model = req.get("model") if isinstance(req.get("model"), str) and req.get("model") else svc.model
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    def close_events():
        # a thinking block ends with its signature delta before the stop (Anthropic's event order;
        # the signature itself is empty - this server has no Anthropic signature to send)
        if open_kind == "thinking":
            yield ("content_block_delta", {"type": "content_block_delta", "index": index,
                                           "delta": {"type": "signature_delta", "signature": ""}})
        yield close()

    streamed = set()
    incomplete = False                             # a streamed call marked incomplete: stop_reason must not be tool_use
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                incomplete = incomplete or not ev.complete
                continue
            if ev.kind == "tool_incomplete":      # a call cut off before even its name (strict parsing)
                incomplete = True
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield from close_events()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                incomplete = incomplete or not ev.complete
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield from close_events()
            stop = "max_tokens" if incomplete else ("tool_use" if used_tool and x["finish"] == "stop" else \
                "stop_sequence" if x.get("stop_sequence") else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}.get(x["finish"], "end_turn"))
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt)
            reused = min(x.get("reused") or 0, len(ids))
            yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                                                       "stop_sequence": x.get("stop_sequence")},
                                    "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                                              "output_tokens": x["completion_tokens"]}}
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            elif d["type"] == "signature_delta":
                b["signature"] = d.get("signature", "")   # the block's closing signature: kept, not JSON
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def _backlog() -> int:
    try:
        return max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))
    except ValueError:
        return 256


def _http_concurrency() -> int:
    """Bounded handler threads: at most this many requests run at once (the rest wait in the listen backlog,
    not as blocked threads).  MNTQ_HTTP_CONCURRENCY (STRATA_ likewise); default 16, clamped 1..64.  The engine
    FIFO already bounds the work itself; this bounds the thread population a retry storm can create."""
    v = os.environ.get("STRATA_HTTP_CONCURRENCY", os.environ.get("MNTQ_HTTP_CONCURRENCY"))
    try:
        return max(1, min(64, int(v))) if v else 16
    except (TypeError, ValueError):
        return 16


def request_timeout() -> float:
    """Seconds one socket read or write may wait (a client that sends half a request and nothing more must not hold a
    thread for ever): 300 by default, STRATA_REQUEST_TIMEOUT_S changes it.  Per operation: a long answer that writes
    nothing while it thinks is not cut."""
    try:
        s = float(os.environ.get("STRATA_REQUEST_TIMEOUT_S", "0"))
    except ValueError:
        s = 0.0
    return s if s > 0 else 300.0


def body_limit() -> int:
    """The most a request body may hold, in bytes (it is read into memory): 256 MiB, a million-token conversation with
    room to spare; STRATA_MAX_BODY_MIB changes it.  A larger one is answered 413 before it is read (Strata #893)."""
    try:
        mib = int(os.environ.get("STRATA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return (mib if mib > 0 else 256) << 20


class BadBody(Exception):
    """A request body that cannot be read (a bad Content-Length, a malformed or oversized chunked body)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def key_list(value) -> list[str]:
    """The API keys the server accepts (Strata #1344): llama.cpp's form, several separated by commas ("k1,k2"), or a
    list in the config ("api_key": ["k1", "k2"], for a key that contains a comma)."""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def parse_cors_origins(value) -> list[str]:
    """The config's "cors_origins": a list of page origins such as "http://127.0.0.1:8090" (or ["*"]) -> the list
    without trailing slashes; missing or empty = none (no CORS headers at all).  A ValueError says what is wrong."""
    if value is None or value == "":
        return []
    if not isinstance(value, list) or not all(isinstance(o, str) and o.strip() for o in value):
        raise ValueError('"cors_origins" must be a list of origins like "http://127.0.0.1:8090" (or ["*"])')
    return [o.strip().rstrip("/") for o in value]


def _sse_closing(c) -> bool:
    """An OpenAI stream chunk that closes the answer: the finish chunk (a choice with finish_reason)
    or the trailing usage-only chunk (choices: [] + usage, stream_options.include_usage). The chat
    stream loop holds these and writes them together with `data: [DONE]` in one write (#10915)."""
    if not isinstance(c, dict):
        return False
    choices = c.get("choices")
    if "usage" in c and not choices:
        return True
    return any(isinstance(ch, dict) and ch.get("finish_reason") for ch in choices or [])


def make_handler(svc: Service):
    class Handler(BaseHTTPRequestHandler):
        # strata-relic v0.3.0 / upstream #10915 (MIT/VitalyAnkh): TCP_NODELAY on every accepted
        # connection, so small SSE token frames never wait behind Nagle for a delayed ACK.
        disable_nagle_algorithm = True
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        answer_started = False                              # a malformed request's 400 only replaces an answer not begun
        timeout = request_timeout()

        def log_message(self, fmt, *args):
            pass

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _body(self) -> bytes:
            """The request body: Content-Length checked first (a bad one is a 400, one over body_limit() a 413 before
            anything is read), or a Transfer-Encoding: chunked one from a relay that does not buffer it."""
            limit = body_limit()
            te = self.headers.get("Transfer-Encoding", "") or ""
            if te.split(",")[-1].strip().lower() == "chunked":
                parts, total = [], 0
                while True:
                    line = self.rfile.readline(1025)
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunked request body") from None
                    if size < 0 or not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    if size == 0:
                        for _ in range(64):                  # the trailers, up to the blank line
                            if self.rfile.readline(8193).strip() == b"":
                                break
                        return b"".join(parts)
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                           "(STRATA_MAX_BODY_MIB raises the limit)")
                    piece = self.rfile.read(size)
                    if len(piece) != size or self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
                    parts.append(piece)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True                 # not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(STRATA_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _audio_transcriptions(self):
            """POST /v1/audio/transcriptions (OpenAI-compatible): multipart file -> whisper.cpp on the CPU
            in a short-lived subprocess (serve/stt.py).  Runs on this handler's thread, so a transcription
            never blocks the engine; response_format json (default) or text."""
            body = self._body()
            try:
                fields, files = whisper_stt.parse_multipart(body, self.headers.get("Content-Type", ""))
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            up = files.get("file")
            if not up:
                self._json(400, {"error": {"type": "invalid_request_error",
                                           "message": "missing form field 'file' (a WAV audio file)"}})
                return
            try:
                out = whisper_stt.transcribe(up[1], fields.get("model"), fields.get("language"))
            except FileNotFoundError as e:
                self._json(503, {"error": {"type": "server_error", "message": str(e)}})
                return
            except TimeoutError as e:
                self._json(504, {"error": {"type": "server_error", "message": str(e)}})
                return
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            except RuntimeError as e:
                self._json(500, {"error": {"type": "server_error", "message": str(e)}})
                return
            if (fields.get("response_format") or "") == "text":
                raw = out["text"].encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._json(200, {"text": out["text"], "language": out["language"],
                             "duration": out["duration"], "model": out["model"]})

        def _llamacpp_model(self, op: str):
            """llama.cpp's /models/load and /models/unload: Open WebUI's Models page (load / switch)."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": {"message": "model management is off (remove \"model_management\": false, or "
                                                      "MNTQ_MODEL_MANAGEMENT=1, turns it on)"}})
                return
            try:
                body = json.loads(self._body().decode() or "{}")
            except Exception:  # noqa: BLE001 - no body: the running model
                body = {}
            name = (body or {}).get("model") or svc.model
            if name != svc.model:
                other = model_api.find_config(svc.models_root(), name)
                if op == "load" and other is not None:    # another installed model: the swap (a load on request)
                    self._mapi_target(name)
                    return
                self._json(404, {"error": {"message": "model not found"}})
                return
            if op == "unload":
                state = svc.unload()
                if state == "busy":
                    self._json(409, {"error": {"message": "a request is running or waiting; unload when idle"}})
                elif state == "unsupported":
                    self._json(400, {"error": {"message": "this engine cannot unload"}})
                else:
                    self._json(200, {"model": name, "status": {"value": "unloaded"}})
                return
            if hasattr(svc.engine, "alive") and svc.engine.alive():
                self._json(200, {"model": name, "status": {"value": "loaded"}})
                return
            if not svc.fifo.acquire(blocking=True):
                self._json(503, {"error": {"message": "the engine has no free place to start"}})
                return
            try:
                svc._load_cancelled = False              # (an explicit Load: the cancel's hold is released)
                svc.ensure_engine()
            except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                self._json(503, {"error": {"message": f"the engine did not start: {e}"}})
                return
            finally:
                svc.fifo.release()
            self._json(200, {"model": name, "status": {"value": "loaded"}})

        # ------------------------------------------------------------ the model API (serve/model_api.py)
        def _mapi_gate(self, manage: bool = False) -> bool:
            """Model management on, the API key given when one is set; `manage` (pull, delete, swap): without a key only
            from this PC - nobody else on the network may download or delete models."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": "model management is off (remove \"model_management\": false, or "
                                          "MNTQ_MODEL_MANAGEMENT=1, turns it on)"})
                return False
            if manage and not svc.api_key:
                ip = self.client_address[0] if self.client_address else ""
                if ip not in ("127.0.0.1", "::1", "::ffff:127.0.0.1"):
                    self._json(403, {"error": "set an API key to download, delete or switch models over the network"})
                    return False
            return True

        def _mapi_json(self) -> dict:
            req = json.loads(self._body() or b"{}")
            if not isinstance(req, dict):
                raise ValueError("the request body must be a JSON object")
            return req

        def _mapi_ps(self) -> dict:
            loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
            out = []
            run = next((m for m in svc.model_listing() if m["running"]), None)
            lock = getattr(svc, "_engine_start", None)
            starting = run is not None and loaded and lock is not None and lock.locked()   # (the weights are loading)
            if run is not None and loaded and not starting:
                out.append(model_api.ps_entry(run, svc.expires_at(), 0))
            res = {"models": out}
            restart = getattr(svc, "model_restart", None)
            if restart:
                res["loading"] = {"model": model_api.public_name(Path(restart["to"])) + ":latest", "since": restart["started"]}
            elif starting:
                res["loading"] = {"model": model_api.public_name(Path(run["file"])) + ":latest", "since": time.time()}
            elif run is not None and not loaded:
                res["unloaded"] = model_api.public_name(Path(run["file"])) + ":latest"
            return res

        def _mapi_get(self, path: str):
            if not self._mapi_gate():
                return
            if path == "/api/version":
                self._json(200, {"version": "0.0.0-mntq"})
            elif path == "/api/tags":
                self._json(200, {"models": [model_api.tags_entry(m) for m in svc.model_listing()]})
            elif path == "/api/ps":
                self._json(200, self._mapi_ps())
            elif path == "/api/catalog":
                self._json(200, {"models": model_pull.catalog(svc.models_root()), "pull": svc.pull_slot().snapshot(),
                                 "restarts": bool(os.environ.get("MNTQ_RESTART_ON_UPDATE"))})
            elif path == "/api/pull/status":
                self._json(200, {"pull": svc.pull_slot().snapshot()})

        def _mapi_post(self, path: str):
            try:
                req = self._mapi_json()
                if path == "/api/show":
                    name = req.get("model") or req.get("name")
                    p = model_api.find_config(svc.models_root(), name)
                    if p is None:
                        self._json(404, {"error": f"model '{name}' not found"})
                        return
                    d = models.describe(p, svc.config_path)
                    plan = models.delete_plan(svc.models_root(), p) if req.get("verbose") else None
                    self._json(200, model_api.show_entry(d, plan))
                elif path == "/api/pull":
                    if self._mapi_gate(manage=True):
                        self._pull(req)
                elif path == "/api/pull/cancel":
                    if self._mapi_gate(manage=True):
                        self._json(200, {"cancelled": svc.pull_slot().cancel()})
                elif path == "/api/delete":
                    if self._mapi_gate(manage=True):
                        self._mapi_delete(req)
                elif path in ("/api/chat", "/api/generate"):
                    self._mapi_chat(path.rsplit("/", 1)[1], req)
            except ValueError as e:
                if self.answer_started:
                    raise
                self._json(400, {"error": str(e)})

        def _mapi_delete(self, req: dict):
            name = req.get("model") or req.get("name")
            try:
                out = svc.delete_installed(name)
            except KeyError:
                self._json(404, {"error": f"model '{name}' not found"})
                return
            except (ValueError, OSError) as e:
                self._json(409, {"error": str(e)})
                return
            self._json(200, {"status": "success", "freed": out["freed"]})

        def _pull(self, req: dict):
            name = req.get("model") or req.get("name")
            slot = svc.pull_slot()
            try:
                pull = slot.current if slot.busy() and str(name or "").removesuffix(":latest").lower() == slot.current.id \
                    else slot.start(name, models.read(Path(svc.config_path)) if svc.config_path else None)
            except ValueError as e:
                self._json(409 if slot.busy() else 400, {"error": str(e)})
                return
            if req.get("detach"):                            # (the Models page: starts it, then polls /api/pull/status)
                self._json(202, {"pull": pull.snapshot()})
                return
            if req.get("stream") is False:
                last = None
                for last in model_pull.ndjson_events(pull, 1.0):
                    pass
                self._json(200 if last and "error" not in last else 500, last or {"status": "success"})
                return
            self._ndjson_start()
            try:
                for ev in model_pull.ndjson_events(pull, 1.0):
                    self.wfile.write((json.dumps(ev) + "\n").encode())
                    self.wfile.flush()
            except OSError:
                pass                                         # (the download goes on without the client)

        def _ndjson_start(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.answer_started = True

        def _mapi_target(self, name) -> bool:
            """The model a chat / generate names: True when it is the one running (or none named); otherwise the answer
            is sent - 404, or the swap to that installed model (Mantiq starts again with it: a 503 + Retry-After says so)."""
            run = next((m for m in svc.model_listing() if m["running"]), None)
            if not name or run is None:
                return True
            p = model_api.find_config(svc.models_root(), name)
            if p is None:
                self._json(404, {"error": f"model '{name}' not found, try pulling it first"})
                return False
            if p.name == run["file"]:
                return True
            if not self._mapi_gate(manage=True):
                return False
            if not getattr(svc, "model_restart", None):
                if not os.environ.get("MNTQ_RESTART_ON_UPDATE"):
                    self._json(409, {"error": f"{p.name} is installed, but this server was not started by mntq.sh or "
                                              "START-MNTQ.bat, so it cannot switch models itself: start it with that model"})
                    return False
                try:
                    svc.switch_model(p.name)
                except ValueError as e:
                    self._json(409, {"error": str(e)})
                    return False
            body = json.dumps({"error": f"loading model {model_api.public_name(p)}: Mantiq starts again with it (a big model "
                                        "takes minutes); retry this request, GET /api/ps shows when it is loaded",
                               "loading": model_api.public_name(p) + ":latest"}).encode()
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "30")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return False

        def _mapi_chat(self, kind: str, req: dict):
            """/api/chat and /api/generate through the same pipeline as /v1/chat/completions."""
            if not self._mapi_gate():
                return
            if not self._mapi_target(req.get("model")):
                return
            ka = model_api.parse_keep_alive(req.get("keep_alive"))
            name = model_api.public_name(Path(svc.config_path)) + ":latest" if svc.config_path else svc.model
            empty = not (req.get("messages") if kind == "chat" else (req.get("prompt") or req.get("images")))
            if empty:                                          # the preload (load) and its unload (keep_alive 0)
                if ka == 0:
                    if svc.unload() == "busy":
                        self._json(409, {"error": "a request is running or waiting; unload when idle"})
                        return
                    reason = "unload"
                else:
                    svc.keep_alive_s = ka
                    svc.fifo.acquire(blocking=True)
                    try:
                        svc.ensure_engine()
                    except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                        self._json(503, {"error": f"the engine did not start: {e}"})
                        return
                    finally:
                        svc.fifo.release()
                    reason = "load"
                o = {"model": name, "created_at": model_api._iso(time.time()), "done": True, "done_reason": reason}
                o.update({"message": {"role": "assistant", "content": ""}} if kind == "chat" else {"response": ""})
                self._json(200, o)
                return
            oreq = model_api.chat_to_openai(req) if kind == "chat" else model_api.generate_to_openai(req)
            svc.keep_alive_s = ka                               # (the model stays loaded that long after this request)
            oreq = svc.with_shared(oreq, "openai")
            oreq["_api"] = "openai"
            oreq["_session"] = svc.session_identity(self.headers, oreq)
            oreq["_priority"] = sessioncache.tier_priority(oreq.get("service_tier"))
            svc.check_request(oreq)
            messages, tools, kw = openai_to_messages(oreq, deepseek=getattr(svc.template, "deepseek", False),
                                                     string_tool_args=getattr(svc.template, "string_tool_args", False))
            max_new = int(oreq.get("max_tokens") or 0)
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, guard=svc._loop_guard_on(oreq),
                                                 api=oreq.get("_api"))
            if kw.get("_prefill"):
                oreq = {**oreq, "_prefill": kw["_prefill"]}
            oreq = {**oreq, "_blocked": kw.get("_blocked"), "_think_resume": kw.get("_think_resume"),
                    "_open": kw.get("_open"), "_think_req": kw.get("_think_req"),
                    "_act_suffix": kw.get("_act_suffix")}
            cancel = threading.Event()
            watch_client(self, cancel)
            chunks = openai_chunks(svc, oreq, ids, thinking, tools, max_new, cancel)
            tr = model_api.Translator(name, kind)

            def line(ev):
                self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode())
            try:
                if not oreq.get("stream"):
                    pieces = [ev for c in chunks for ev in tr.feed(c)]
                    calls = [c for ev in tr.finish_calls() for c in ev["message"]["tool_calls"]]
                    last = tr.done()
                    if kind == "chat":
                        msg = {"role": "assistant", "content": "".join(p["message"]["content"] for p in pieces)}
                        think = "".join(p["message"].get("thinking", "") for p in pieces)
                        if think:
                            msg["thinking"] = think
                        if calls:
                            msg["tool_calls"] = calls
                        last["message"] = msg
                    else:
                        last["response"] = "".join(p["response"] for p in pieces)
                    self._json(200, last)
                else:
                    self._ndjson_start()
                    for c in chunks:
                        for ev in tr.feed(c):
                            line(ev)
                            self.wfile.flush()
                    for ev in tr.finish_calls() + [tr.done()]:
                        line(ev)
                    self.wfile.flush()
            except OSError:
                cancel.set()
                chunks.close()
            except EngineDied as e:
                if self.answer_started:
                    line({"error": f"{e}; the next request restarts it"})
                else:
                    self._json(503, {"error": f"{e}; the next request restarts it"})
            finally:
                if ka == 0:                                      # keep_alive 0: out of memory as soon as it is idle
                    threading.Thread(target=svc.unload, daemon=True).start()

        def _models_sse(self):
            """llama.cpp's /models/sse: the Models page's live state, a snapshot every few seconds."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": {"message": "model management is off (remove \"model_management\": false, or "
                                                      "MNTQ_MODEL_MANAGEMENT=1, turns it on)"}})
                return
            if not self._authorized():
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    alive = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    value = "loaded" if alive else ("unloaded" if svc.unloaded else "loading")
                    payload = {"object": "list", "data": [{"id": svc.model, "status": {"value": value}}]}
                    self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(5)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _cors_allow(self):
            """The Access-Control-Allow-Origin value for this request, or None: only /v1/* paths and only an origin the
            config's cors_origins lists (or "*")."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return None
            if "*" in svc.cors_origins:
                return "*"
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return origin if origin and origin in svc.cors_origins else None

        def end_headers(self):
            # every answer (JSON, a stream, an error) to an allowed page carries the CORS header - one place for all
            allow = self._cors_allow()
            if allow:
                self.send_header("Access-Control-Allow-Origin", allow)
                if allow != "*":
                    self.send_header("Vary", "Origin")
            super().end_headers()

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; granted only for cors_origins
            allow = self._cors_allow()
            self.send_response(204 if allow else 403)
            if allow:
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                asked = self.headers.get("Access-Control-Request-Headers")
                self.send_header("Access-Control-Allow-Headers", asked or "Content-Type, Authorization, x-api-key")
                self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authorized(self) -> bool:
            if not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if given and any(hmac.compare_digest(given.encode(), k.encode()) for k in key_list(svc.api_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _response_owner(self):
            if not svc.api_key:
                return "public"
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            return hashlib.sha256(given.encode()).hexdigest()

        def _response_lookup(self, owner, response_id):
            try:
                return svc.response_jobs.get(owner, response_id)
            except KeyError:
                return svc.responses.get(owner, response_id)

        def _background_stream(self, owner, response_id, after=-1):
            try:
                svc.response_jobs.check_cursor(owner, response_id, after)
            except KeyError:
                raise JobError(409, "background event history is no longer retained") from None
            with svc.response_jobs.reader(owner, response_id, after) as events:
                self._write_background_stream(events, after)

        def _write_background_stream(self, events, after):
            self.connection.settimeout(svc.response_limits["STREAM_TIMEOUT_S"])
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, payload = item
                        after = payload["sequence_number"]
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except (JobError, KeyError) as exc:
                payload = {"type": "error", "code": "event_history_unavailable", "param": None,
                           "message": str(exc), "sequence_number": after + 1}
                try:
                    self.wfile.write(b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n")
                except OSError:
                    pass
            except OSError:
                pass
            finally:
                events.close()

        def _response_resource(self, delete=False):
            if not self._authorized():
                return
            parts = self.path.split("?")[0].rstrip("/").removeprefix("/v1/responses/").split("/")
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            if len(parts) > 2 or (len(parts) == 2 and (parts[1] != "input_items" or delete)):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                owner = self._response_owner()
                if delete:
                    if query:
                        raise ValueError("response deletion does not support query options")
                    removed = False
                    for store in (svc.response_jobs, svc.responses):
                        try:
                            store.delete(owner, parts[0])
                            removed = True
                        except KeyError:
                            pass
                    if not removed:
                        raise KeyError(parts[0])
                    return self._json(200, {"id": parts[0], "object": "response.deleted", "deleted": True})
                stored = self._response_lookup(owner, parts[0])
                if len(parts) == 1 and query:
                    if (set(query) - {"stream", "starting_after"} or query.get("stream") != ["true"] or
                            any(len(value) != 1 for value in query.values())):
                        raise ValueError("retrieve accepts stream=true and optional starting_after")
                    after = int(query["starting_after"][0]) if "starting_after" in query else -1
                    if "starting_after" in query and after < 0:
                        raise ValueError("starting_after must be nonnegative")
                    return self._background_stream(owner, parts[0], after)
                result = input_page(stored["input"], query) if len(parts) == 2 else stored["response"]
                self._json(200, result)
            except KeyError:
                self._json(404, {"error": {"type": "invalid_request_error", "message": "stored response not found"}})
            except (JobError, StoreBusy) as exc:
                self._json(getattr(exc, "status", 503), {"error": {"type": "server_error", "message": str(exc)}})
            except ValueError as exc:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})

        def _response_cancel(self, path):
            parts = path.removeprefix("/v1/responses/").split("/")
            if len(parts) != 2 or parts[1] != "cancel" or "?" in self.path:
                return self._json(404, {"error": {"message": "not found"}})
            owner = self._response_owner()
            try:
                out = svc.response_jobs.cancel(owner, parts[0])
            except KeyError:
                try:
                    out = self._response_lookup(owner, parts[0])["response"]
                except KeyError:
                    return self._json(404, {"error": {"message": "background response not found"}})
                if not out.get("background"):
                    raise ValueError("only background responses can be cancelled")
            self._json(200, out)

        def do_DELETE(self):
            if self._foreign_page():
                return
            if self.path.split("?")[0].startswith("/v1/responses/"):
                self._response_resource(delete=True)
            elif self.path.split("?")[0].rstrip("/") == "/api/delete":
                if self._authorized():
                    self._mapi_post("/api/delete")
            elif self._authorized():
                self._json(404, {"error": {"message": "not found"}})

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/models/sse":
                self._models_sse()
                return
            if path in ("/api/tags", "/api/ps", "/api/version", "/api/catalog", "/api/pull/status"):
                if self._authorized():
                    self._mapi_get(path)
                return
            if path.startswith("/v1/responses/"):
                self._response_resource()
                return
            if path.startswith("/fonts/"):
                # the web app's font (Outfit, OFL: serve/web/fonts); the page falls back to the system font
                name = path[len("/fonts/"):]
                f = ROOT / "serve" / "web" / "fonts" / name
                if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "font/woff2")
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/web":
                # a home-screen icon saved with the manifest's old start_url (/web/): the page is one level up. Relative,
                # so it still works behind a path-prefixed proxy
                raw = self.path.split("?")[0]
                query = self.path[len(raw):]
                self.send_response(302)
                self.send_header("Location", ("../" if raw.endswith("/") else "./") + query)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path.startswith("/web/"):
                # the web app's own files (serve/web): styles, script, icon sprite - same origin, no CDN
                # (icon.svg is the tab's icon; icon-1024.png the one the manifest and iOS ask for)
                name = path[len("/web/"):]
                types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png", ".webmanifest": "application/manifest+json"}
                f = ROOT / "serve" / "web" / name
                ext = os.path.splitext(name)[1]
                if "/" in name or "\\" in name or ext not in types or not f.is_file():
                    self._json(404, {"error": {"message": "not found"}})
                    return
                body = f.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", types[ext])
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all", issue #35)
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/settings":
                if self._authorized():
                    self._json(200, {"shared": bool(svc.shared), "defaults": svc.shared})
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "":
                body = (ROOT / "serve" / "web" / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")   # (a start shows the page shipped with it: never a cached one)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/health":
                # the run config's recommended settings: the web app's Chat defaults until its user picks their own
                rec = {k: v for k, v in svc.sampling_defaults.items() if k in ("temperature", "top_p", "top_k", "min_p")}
                if svc.default_effort:   # (MiniMax's by its own five names, CYBER-FROST's by Qwen's three)
                    rec["reasoning_effort"] = (effort_name if getattr(svc.template, "minimax", False) else effort_level)(
                        svc.default_effort) or svc.default_effort
                    if getattr(svc.template, "forced_thinking", False):
                        rec["reasoning_effort"] = QWEN_EFFORT.get(rec["reasoning_effort"], rec["reasoning_effort"])
                load = svc.load_info()
                fast_mode = False   # (the run config's --tree-verify / MNTQ_TREE_VERIFY: the UI locks temperature=0 to it)
                try:
                    if svc.config_path:
                        _cfg = json.load(open(svc.config_path, encoding="utf-8-sig"))
                        _a = [str(a) for a in _cfg.get("args") or []]
                        _e = _cfg.get("env") or {}
                        fast_mode = "--tree-verify" in _a or str(_e.get("MNTQ_TREE_VERIFY", "")) not in ("", "0")
                except Exception:
                    fast_mode = False
                self._json(200, {"status": "updating" if svc.updater.busy() else
                                           "reloading" if svc.reloading() else
                                           "loading" if load and load["state"] == "loading" else "ok",
                                 "load": load,     # (the load bar's snapshot, while the model (re)loads)
                                 "max_context": svc.engine.max_context, "model": svc.model,
                                 "has_model": bool(svc.config_path or svc.model or svc.model_label),
                                 "max_text_file": text_file_limit(svc.engine.max_context),
                                 "model_label": svc.model_label,   # (the model first: "GLM-5.3 · Mantiq-S24")
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key), "defaults": rec,
                                 "version": MNTQ_VERSION, "mcp_tools": bool(svc.mcp), "web_search": True,
                                 "fast_mode": fast_mode, "unloaded": svc.unloaded})
            elif path == "/api/context":
                # the dashboard's Context size: the range, the measured cost of the current size, a reload's state
                if self._authorized():
                    self._json(200, svc.context_limits())
            elif path == "/api/thinking-budget":
                if self._authorized():
                    self._json(200, svc.think_budget_info())
            elif path == "/api/web-search":
                # Settings > Tools > Web Search: the search provider settings (saved into the run config)
                if self._authorized():
                    self._json(200, svc.web_search_info())
            elif path == "/api/port":
                # the dashboard's Port: where the server listens, and whether a new one applies at once
                if self._authorized():
                    self._json(200, svc.port_info())
            elif path == "/api/turbo":
                # the Turbo button (Settings > Chat defaults): on or off, and what it would change in the engine
                if self._authorized():
                    self._json(200, svc.turbo_info())
            elif path == "/api/models":
                # the Models page: the configs the setup wrote, the running one, each one's engine settings
                if self._authorized():
                    self._json(200, svc.models_info())
            elif path == "/api/stt/status":
                # the Models page's Speech card: whisper binary, its models, any download running
                if self._authorized():
                    self._json(200, svc.stt_info())
            elif path == "/api/models/add-local/status":
                # the Models page's "Add Local Model": the add running now, or the last one
                if self._authorized():
                    self._json(200, {"add": svc.add_slot().snapshot()})
            elif path == "/api/models/mtp/status":
                # the Models page's MTP picker: the external-MTP build running now, or the last one
                if self._authorized():
                    self._json(200, {"mtp": svc.mtp_snapshot()})
            elif path == "/api/models/vision/status":
                # the Models page's Images picker: the image-encoder change running now, or the last one
                if self._authorized():
                    self._json(200, {"vision": svc.vision_snapshot()})
            elif path == "/api/models/dflash/status":
                # the Models page's Draft picker: the DFlash2-drafter change running now, or the last one
                if self._authorized():
                    self._json(200, {"dflash": svc.dflash_snapshot()})
            elif path == "/api/connect/status":
                # the Connect page: each harness's saved config, its audit, and the snippet to copy
                if self._authorized():
                    self._connect_status()
            elif path == "/api/savings":
                # the sidebar's Saved: what the model's own API would have charged for the same tokens, per model
                if self._authorized():
                    self._json(200, svc.savings.report() if svc.savings is not None else {"usd": None, "models": []})
            elif path == "/api/update":
                # About > Updates: the latest release (GitHub, cached six hours; ?force=1 asks now) and whether this
                # folder can update itself
                if self._authorized():
                    self._json(200, svc.updater.check(force="force=1" in self.path))
            elif path == "/api/report":
                # the dashboard's Copy report: what an issue needs (the run config's secrets left out)
                if self._authorized():
                    body = svc.report().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
            elif path == "/status":
                if not self._authorized():   # (it carries `tail`: the last 600 characters written)
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                    answering = svc.latest_request in svc.current_requests
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if answering:
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                s.pop("started", None)
                s["active_threads"] = threading.active_count()   # thread-lifecycle watchdog (baselines after a turn)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    model = {"id": svc.model, "object": "model",
                             "status": {"value": "loaded" if loaded else "unloaded"},
                             "meta": {"n_ctx": svc.engine.max_context},
                             # (the same capacity under the name generic OpenAI-compatible
                             # clients read on a model listing: DeepSeek Harness's pi-ai discovery,
                             # open-webui, llama.cpp's server clients, ... - n_ctx stays above;
                             # no max_output_tokens: a client asking for the whole context as output gets a 400)
                             "context_length": svc.engine.max_context,
                             # (videos: the llama.cpp encoder's - GLM's; DeepSeek's encoder reads pictures only)
                             "architecture": {"input_modalities": ["text"] if svc.vision is None else
                                              ["text", "image", "video"] if isinstance(svc.vision, Vision) else
                                              ["text", "image"],
                                              "output_modalities": ["text"]}}
                    # the model is listed even while it (re)starts - llama.cpp lists it throughout, and a
                    # harness doing discovery at startup must not conclude there are no models at all
                    self._json(200, {"object": "list", "data": [model]})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                    n_slots = max(1, int(getattr(svc.engine, "multi", 0) or 0))
                    with svc.status_lock:
                        active = svc.active
                    slots = [{"id": i, "n_ctx": svc.engine.max_context,
                              "is_processing": busy if n_slots == 1 else i < active} for i in range(n_slots)]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path == "/v1/strata/stream":
                if self._authorized():
                    self._job_get()
            else:
                self._json(404, {"error": {"message": "not found"}})

        def _foreign_page(self) -> bool:
            """A browser page on another site (its Origin neither this server nor in cors_origins): it can post a
            text/plain body with no CORS preflight (CSRF), so it is refused before anything runs.  curl and the SDKs
            send no Origin."""
            origin = self.headers.get("Origin")
            if not origin or origin.split("://", 1)[-1] == self.headers.get("Host", "") or self._cors_allow():
                return False
            self._json(403, {"error": {"type": "permission_error", "message": "requests from other web pages are "
                                       "refused (the config's cors_origins lists the pages allowed)"}})
            return True

        def _fail(self, code, kind, message):
            """An error as JSON, while nothing was sent; once an answer has begun (a stream), only the log has it."""
            if self.answer_started:
                print(f"[mntq] request failed mid-answer: {message}", file=sys.stderr, flush=True)
                self.close_connection = True
                return
            self._json(code, {"error": {"type": kind, "message": message}})

        def do_POST(self):
            if not self._authorized() or self._foreign_page():
                return
            path = self.path.split("?")[0].rstrip("/")   # issue #55: Claude Code posts /v1/messages?beta=true
            if getattr(svc, "log_style", "llama") == "llama" and \
                    path in ("/v1/chat/completions", "/v1/responses", "/v1/messages", "/v1/completions"):
                srv_log("I", "log_server_request", f"request:  POST {path} {self.client_address[0]}")
            try:
                if path in ("/models/load", "/models/unload"):
                    self._llamacpp_model(path.rsplit("/", 1)[1])
                    return
                if path.startswith("/v1/responses/") and path.endswith("/cancel"):
                    self._response_cancel(path)
                    return
                if path in ("/api/show", "/api/pull", "/api/pull/cancel", "/api/delete", "/api/chat", "/api/generate"):
                    self._mapi_post(path)
                    return
                if path == "/settings":
                    self._settings()
                    return
                if path == "/v1/strata/cancel":
                    self._job_cancel()
                    return
                if path == "/v1/strata/escape-thinking":
                    self._job_escape_thinking()
                    return
                if path == "/v1/cancel":
                    self._cancel_all()
                    return
                if path == "/api/context":
                    self._context()
                    return
                if path == "/api/port":
                    self._port()
                    return
                if path == "/api/thinking-budget":
                    body = self._body()
                    if not self._own_page("the thinking budget can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        out = svc.set_think_budget(req.get("budget") if isinstance(req, dict) else None)
                    except (TypeError, ValueError, OSError) as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(200, out)
                    return
                if path == "/api/web-search":
                    body = self._body()
                    if not self._own_page("the web search settings can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        out = svc.set_web_search(req if isinstance(req, dict) else None)
                    except (TypeError, ValueError, OSError) as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(200, out)
                    return
                if path == "/api/update":
                    self._update()
                    return
                if path == "/api/turbo":
                    self._turbo()
                    return
                if path in ("/api/models/settings", "/api/models/switch", "/api/models/delete", "/api/models/leftovers"):
                    self._models(path.rsplit("/", 1)[1])
                    return
                if path == "/api/models/add-local":
                    self._models_add()
                    return
                if path == "/api/models/add-local/cancel":
                    self._body()
                    if not self._own_page("an add can be cancelled"):
                        return
                    slot = svc.add_slot()
                    self._json(200, {"cancelled": slot.cancel(), "add": slot.snapshot()})
                    return
                if path == "/api/models/switch/cancel":
                    self._body()
                    if not self._own_page("a switch can be cancelled"):
                        return
                    self._json(200, svc.cancel_restart())
                    return
                if path == "/api/models/load/cancel":
                    self._body()
                    if not self._own_page("a load can be cancelled"):
                        return
                    self._json(200, svc.cancel_load())
                    return
                if path == "/api/stt/download":
                    body = self._body()
                    if not self._own_page("a speech model can be downloaded"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        snap = svc.stt_slot().start(req.get("model") if isinstance(req, dict) else None)
                    except ValueError as e:
                        self._json(409, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(202, {"download": snap, "stt": svc.stt_info()})
                    return
                if path == "/api/models/mtp":
                    self._models_mtp()
                    return
                if path == "/api/models/vision":
                    self._models_vision()
                    return
                if path == "/api/models/dflash":
                    self._models_dflash()
                    return
                if path in ("/api/connect/apply", "/api/connect/check"):
                    self._connect(path.rsplit("/", 1)[1])
                    return
                if path == "/api/savings/reset":
                    # it clears every model's count: the app's own page only
                    self._body()
                    if not self._own_page("the savings can be reset"):
                        return
                    if svc.savings is None:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": "nothing is counted here"}})
                        return
                    svc.savings.reset()
                    self._json(200, svc.savings.report())
                    return
                if path == "/api/savings/prices":
                    # Settings > Savings: a model's API prices ({"model", "price": {input, cached, output} or null:
                    # the built-in ones}); every total is counted again with them - the app's own page only
                    body = self._body()
                    if not self._own_page("the prices can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        if svc.savings is None:
                            raise ValueError("nothing is counted here")
                        if not isinstance(req, dict):
                            raise ValueError("the request body must be a JSON object")
                        svc.savings.set_price(req.get("model"), req.get("price"))
                    except (TypeError, ValueError) as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(200, svc.savings.report())
                    return
                if path == "/v1/audio/transcriptions":
                    self._audio_transcriptions()
                    return
                req = json.loads(self._body() or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if path == "/api/tokens":                    # the context meter: a prompt's size, nothing run
                    self._json(200, svc.count_tokens(req))
                    return
                if path == "/tokenize":                      # llama.cpp's and vLLM's: a text's or a prompt's ids
                    self._json(200, svc.tokenize(req))
                    return
                if path == "/detokenize":
                    self._json(200, svc.detokenize(req))
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and (svc.reloading() or svc.updater.busy()):
                    # a context change is reloading the model, or Mantiq is updating: say so, and when to try again
                    why = ("Mantiq is updating and starts again in a few minutes" if svc.updater.busy() else
                           "the model is reloading with a new context size; try again in a minute")
                    body = json.dumps({"error": {"type": "overloaded_error", "message": why}}).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "30")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path == "/v1/chat/completions":
                    self._openai(req)
                    if getattr(svc, "log_style", "llama") == "llama":
                        srv_log("I", "log_server_request", f"done request: POST {path} {self.client_address[0]} 200")
                elif path == "/v1/responses":
                    self._responses(req)
                    if getattr(svc, "log_style", "llama") == "llama":
                        srv_log("I", "log_server_request", f"done request: POST {path} {self.client_address[0]} 200")
                elif path == "/v1/messages":
                    self._anthropic(req)
                    if getattr(svc, "log_style", "llama") == "llama":
                        srv_log("I", "log_server_request", f"done request: POST {path} {self.client_address[0]} 200")
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except BadBody as e:
                self._fail(e.status, "invalid_request_error", str(e))
            except (JobError, StoreBusy) as e:
                self._fail(getattr(e, "status", 503), "server_error", str(e))
            except ValueError as e:                          # (a ContextOverflow with its code: #432)
                if self.answer_started:
                    self._fail(400, "invalid_request_error", str(e))
                else:
                    self._json(400, error_body(e))
            except EngineDied as e:
                self._fail(503, "server_error", f"{e}; the next request restarts it")
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                # a field of the wrong shape (Strata: a 400 with the traceback in the log, not a dropped connection)
                traceback.print_exc()
                self._fail(400, "invalid_request_error", f"malformed request ({type(e).__name__}: {e})")
            except OSError as e:
                # a disk/pipe/network fault mid-request (e.g. a full disk on write, or a helper's pipe): log it
                # and answer 500 rather than let it escape and drop the connection without a reply
                traceback.print_exc()
                try:
                    self._fail(500, "server_error", f"{type(e).__name__}: {e}")
                except OSError:
                    self.close_connection = True   # the peer is gone; nothing more can be sent
            except Exception as e:   # noqa: BLE001 - anything else a request can raise (a template's contract, a harness's odd field): answer 500, never drop the connection - Mantiq stays up
                traceback.print_exc()
                try:
                    self._fail(500, "server_error", f"{type(e).__name__}: {e}")
                except OSError:
                    self.close_connection = True

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive() and not svc.unloaded:
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = {**svc.sampling_defaults, **svc.shared}
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            # llama.cpp's /props always carries the full sampler defaults (its built-in floor under the
            # GGUF's generation config); fill the same fields here so a harness reading props sees the
            # same shape - values a config or the Chat settings named still win, penalties off by default
            for k, v in (("temperature", 0.8), ("top_p", 0.95), ("top_k", 40), ("min_p", 0.05),
                         ("repeat_penalty", 1.0), ("repeat_last_n", 64),
                         ("presence_penalty", 0.0), ("frequency_penalty", 0.0)):
                params.setdefault(k, v)
            params["n_predict"] = svc.shared.get("max_tokens", -1)
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "multi", 0) or 0)), "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Strata " + str(version)
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server grants only to the config's cors_origins and only on /v1/*) and no foreign Origin: a web page
            elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
                self._json(403, {"error": {"message": f"{what} only from Mantiq's own page"}})
                return False
            return True

        def _context(self):
            # It reloads the model for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the context size can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("max_context")) if isinstance(req, dict) else 0
                reload = svc.set_context(n)
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"reload": reload})

        def _port(self):
            # It moves the server for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the port can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("port")) if isinstance(req, dict) else 0
                out = svc.set_port(n)
            except (TypeError, ValueError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, out)

        def _connect_cfg(self) -> dict:
            """The running server as a resolve_target config dict (model, listen host/port, context, key)."""
            listen = getattr(svc, "listen", None) or (None, None)
            ctx = getattr(getattr(svc, "engine", None), "max_context", 0)
            return {"model_name": getattr(svc, "model", "") or None, "host": listen[0], "port": listen[1],
                    "args": ["--max-context", str(ctx)] if ctx else [],
                    "api_key": getattr(svc, "api_key", "") or None}

        def _connect_card(self, harness: str, target) -> dict:
            path = config_path_for(harness)
            audit, saved = audit_config(harness, path, target.model)
            shown = saved or target
            state = "not-configured"
            if saved is not None:
                state = ("connected" if (saved.base_url, saved.model, saved.context) ==
                         (target.base_url, target.model, target.context) else "needs-update")
            return {"harness": harness, "path": str(path), "exists": path.is_file(),
                    "configured": saved is not None, "state": state, "detail": audit.detail,
                    "target": {"base_url": shown.base_url, "model": shown.model, "context": shown.context,
                               "input_limit": shown.input_limit, "output_cap": shown.output_cap},
                    "snippet": provider_config(harness, target)}

        def _connect_status(self):
            target = resolve_target(None, [self._connect_cfg()])
            self._json(200, {"harnesses": {h: self._connect_card(h, target) for h in SUPPORTED_HARNESSES},
                              "target": {"base_url": target.base_url, "model": target.model,
                                         "context": target.context, "input_limit": target.input_limit,
                                         "output_cap": target.output_cap}})

        def _connect(self, what: str):
            # Writing a harness config on this machine / probing with a real tool call: only the app's own page
            body = self._body()
            if not self._own_page("a harness can be connected"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                harness = req.get("harness")
                if harness not in SUPPORTED_HARNESSES:
                    raise ValueError(f"harness must be one of {', '.join(SUPPORTED_HARNESSES)}")
                url = req.get("url") or None
                if url is not None and not isinstance(url, str):
                    raise ValueError("url must be a string")
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            target = resolve_target(url, [self._connect_cfg()])
            if what == "apply":
                try:
                    result = write_connect_config(harness, target)
                except (TypeError, ValueError, OSError, RuntimeError) as e:   # RuntimeError: Hermes YAML w/o PyYAML
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                    return
                audit, _saved = audit_config(harness, result.path)
                self._json(200, {"ok": True, "harness": harness, "action": result.action,
                                  "path": str(result.path),
                                  "backup_path": str(result.backup) if result.backup else None,
                                  "audit": {"configured": audit.ok, "detail": audit.detail}})
                return
            # check: audit the saved config, then probe the server it names (else the resolved target)
            started = time.monotonic()
            audit, saved = audit_config(harness, config_path_for(harness))
            probe_target = saved or target
            server = probe_server(probe_target)
            if server.ok:
                tool = probe_tool_call(harness, probe_target)
            else:
                tool = CheckResult("tool call", False, "not attempted: the server did not answer")
            steps = [{"name": "Config", "ok": audit.ok, "detail": audit.detail},
                     {"name": "Server", "ok": server.ok, "detail": server.detail},
                     {"name": "Tool call", "ok": tool.ok, "detail": tool.detail}]
            self._json(200, {"ok": all(s["ok"] for s in steps), "harness": harness, "steps": steps,
                              "elapsed_ms": int((time.monotonic() - started) * 1000)})

        def _models(self, what: str):
            # They change which model runs, or how, for every client: only the app's own page
            body = self._body()
            if not self._own_page("models can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if what == "switch":
                    out = svc.switch_model(req.get("file"))
                elif what == "delete":
                    out = svc.delete_model(req.get("file"), bool(req.get("files")), bool(req.get("dry_run")),
                                           req.get("then"))
                elif what == "leftovers":
                    out = svc.delete_leftover(req.get("path"))
                else:
                    out = svc.model_settings(req.get("file"), req.get("settings") or {}, bool(req.get("dry_run")))
            except (TypeError, ValueError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(200 if what in ("delete", "leftovers") and not out.get("deleting")
                       or (what == "settings" and req.get("dry_run")) else 202, out)

        def _models_add(self):
            # The Models page's "Add Local Model": without a path, this PC's own file dialog picks a .gguf (the page
            # then confirms and posts the chosen path); with a path, the setup's own flow adds it (its pack, its MTP
            # drafter, its config) as a child process the page watches by /api/models/add-local/status.  Only the
            # app's own page may ask for it.
            body = self._body()
            if not self._own_page("a model can be added"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            path = req.get("path")
            if not path:
                try:
                    self._json(200, {"path": model_add.pick_gguf()})
                except (ValueError, OSError) as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            slot = svc.add_slot()
            try:
                add = slot.current if slot.busy() and str(path) == slot.current.path else slot.start(path)
            except (ValueError, OSError) as e:
                self._json(409 if slot.busy() else 400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"add": add.snapshot()})

        def _models_mtp(self):
            # The Models page's MTP picker (a card's Draft chip): without a path, this PC's file dialog picks
            # the external MTP GGUF (the page then confirms and posts it); with `revert`, the model's in-file
            # block is built again.  Applying stops the running model, builds the drafter, and loads it again
            # (Service.set_model_mtp) - the page follows it by /api/models/mtp/status.  Only the app's own page.
            body = self._body()
            if not self._own_page("the MTP drafter can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            if not req.get("path") and not req.get("revert"):
                try:
                    self._json(200, {"path": model_add.pick_gguf(title="Choose an external MTP drafter (GGUF)")})
                except (ValueError, OSError) as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            try:
                out = svc.set_model_mtp(req.get("file"), None if req.get("revert") else req.get("path"))
            except (TypeError, ValueError, OSError) as e:
                self._json(409 if "being built" in str(e) else 400,
                           {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"mtp": out})

        def _models_vision(self):
            # The Models page's Images picker (a card's Images chip): without a path, this PC's file dialog picks
            # the image encoder (mmproj) GGUF (the page then confirms and posts it); with `off`, the encoder is
            # taken off (text only).  Applying stops the running model, writes the config's "vision", and loads it
            # again (Service.set_model_vision) - the page follows it by /api/models/vision/status.  Only the app's
            # own page.
            body = self._body()
            if not self._own_page("the image encoder can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            if not req.get("path") and not req.get("off"):
                try:
                    self._json(200, {"path": model_add.pick_gguf(title="Choose an image encoder (mmproj GGUF)")})
                except (ValueError, OSError) as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            try:
                out = svc.set_model_vision(req.get("file"), None if req.get("off") else req.get("path"))
            except (TypeError, ValueError, OSError) as e:
                self._json(409 if "being set" in str(e) else 400,
                           {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"vision": out})

        def _models_dflash(self):
            # The Models page's Draft picker (a card's Draft chip): without a path, this PC's file dialog picks the
            # DFlash2 drafter (.pack preferred, .gguf legacy; the page then confirms and posts it); with `off`, the
            # choice is dropped (the file found beside the model is used).  Applying stops the running model, writes
            # --draft dflash2 / --dflash (alone, no MTP), and loads it again (Service.set_model_dflash) - the page
            # follows it by /api/models/dflash/status.  Only the app's own page.
            body = self._body()
            if not self._own_page("the DFlash2 drafter can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            if not req.get("path") and not req.get("off"):
                try:
                    self._json(200, {"path": model_add.pick_gguf(
                        title="Choose a DFlash2 drafter (.pack or GGUF)",
                        filetypes=[("DFlash2 drafter (.pack or .gguf)", "*.pack *.gguf"),
                                   ("DF2P pack (.pack)", "*.pack"),
                                   ("DFlash2 GGUF (.gguf)", "*.gguf"),
                                   ("All files", "*.*")])})
                except (ValueError, OSError) as e:
                    self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            try:
                out = svc.set_model_dflash(req.get("file"), None if req.get("off") else req.get("path"))
            except (TypeError, ValueError, OSError) as e:
                self._json(409 if "being set" in str(e) else 400,
                           {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"dflash": out})

        def _turbo(self):
            # It changes the engine's settings (and restarts it) for every client: only the app's own page
            body = self._body()
            if not self._own_page("Turbo can be switched"):
                return
            try:
                req = json.loads(body or b"{}")
                if not isinstance(req, dict) or not isinstance(req.get("on"), bool):
                    raise ValueError('send {"on": true} or {"on": false}')
                out = svc.set_turbo(req["on"])
            except (TypeError, ValueError, OSError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202 if out.get("restarting_now") else 200, out)

        def _update(self):
            # It replaces the server's files and restarts it for every client: only the app's own page
            self._body()
            if not self._own_page("an update can be started"):
                return
            try:
                state = svc.updater.start(svc)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"update": state})

        def _settings(self):
            # They change what every client gets, so only the app's own page may set them
            body = self._body()
            if not self._own_page("settings can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                shared = svc.set_shared(req.get("defaults") if isinstance(req, dict) else None)
            except ValueError as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            print("[mntq] other apps now use the Chat settings: " + ", ".join(f"{k}={v}" for k, v in shared.items())
                  if shared else "[mntq] other apps use their own settings again", flush=True)
            self._json(200, {"shared": bool(shared), "defaults": shared})

        def _sse(self):
            # token frames are small and flushed as they come; Nagle would otherwise hold one
            # for the peer's delayed ACK (~40 ms) on its way to the client.
            try:
                import socket
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _responses(self, req):
            owner = self._response_owner()
            try:
                previous = req.get("previous_response_id")
                if previous is not None:
                    if not isinstance(previous, str) or not previous:
                        raise ValueError("previous_response_id must be a nonempty string")
                    stored = self._response_lookup(owner, previous)
                    if stored["response"]["status"] not in ("completed", "incomplete"):
                        raise JobError(409, "previous response is not a completed or incomplete generation")
                    added = req.get("input", [])
                    if isinstance(added, str):
                        added = [{"role": "user", "content": added}]
                    if not isinstance(added, list):
                        raise ValueError("input must be a string or array of input items")
                    req = {**req, "input": stored["input"] + stored["response"]["output"] + added}
            except KeyError:
                return self._json(404, {"error": {"type": "invalid_request_error",
                                                 "message": "previous_response_id: stored response not found"}})
            sampling = normalize_request(req)
            validation = sampling.pop("_response_validation")
            history = input_items(req["input"]) if req.get("store") else None
            sampling = svc.with_shared(sampling, "openai")
            sampling["_api"] = "openai"
            sampling["_responses"] = True
            sampling["_session"] = svc.session_identity(self.headers, req)
            # service_tier as a queue priority (priority > auto > flex): stamped here, server-side, so a
            # client cannot claim more than its tier; background jobs dispatch on it (response_jobs.py)
            sampling["_priority"] = sessioncache.tier_priority(req.get("service_tier") or sampling.get("service_tier"))
            svc.check_request(sampling)
            if req.get("background"):
                initial = new_response(svc.model, req, status="queued")
                work = lambda cancel, rid: self._response_work(req, sampling, history, validation, owner, cancel, rid, False)
                svc.response_jobs.store = svc.responses
                out = svc.response_jobs.submit(owner, initial, history, work, priority=sampling.get("_priority", 0))
                if req.get("stream"):
                    return self._background_stream(owner, out["id"])
                return self._json(200, out)
            cancel = threading.Event()
            watch_client(self, cancel)
            events = self._response_work(req, sampling, history, validation, owner, cancel)
            try:
                if not req.get("stream"):
                    out = response_collect(events)
                    return self._json(500 if out["status"] == "failed" else 200, out)
                first = next(events)
                self._sse()
                for item in itertools.chain([first], events):
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, data = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(data, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                if not self.answer_started:
                    self._json(500, {"error": {"type": "server_error", "message": "could not prepare the response"}})
            finally:
                events.close()

        def _response_work(self, req, sampling, history, validation, owner, cancel, response_id=None, persist=True):
            sampling = dict(sampling)
            # Shared thinking defaults must be resolved by the same normalizer as request values.
            messages, tools, kw = openai_to_messages(sampling,
                                                     string_tool_args=getattr(svc.template, "string_tool_args", False))
            max_new = int(sampling.get("max_completion_tokens") or sampling.get("max_tokens") or 0)
            events = None
            svc.embeddings.path = None
            try:
                if cancel.is_set():
                    raise ValueError("generation was cancelled before preparation")
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                     guard=svc._loop_guard_on(sampling), api=sampling.get("_api"))
                if kw.get("_prefill"):
                    sampling["_prefill"] = kw["_prefill"]
                sampling["_blocked"] = kw.get("_blocked")
                sampling["_think_resume"] = kw.get("_think_resume")
                sampling["_open"] = kw.get("_open")
                sampling["_think_req"] = kw.get("_think_req")
                sampling["_act_suffix"] = kw.get("_act_suffix")
                effective = {**svc.sampling_defaults, **svc.shared, **sampling}
                config = {**req, **{k: effective[k] for k in ("temperature", "top_p") if k in effective}}
                run = svc.run(ids, thinking, tools, max_new, sampling, cancel)
                save = (lambda out: svc.responses.put(owner, out, history)) if req.get("store") and persist else None
                events = response_events(req.get("model") if isinstance(req.get("model"), str) and req.get("model")
                                         else svc.model, config, run, len(ids), persist=save, response_id=response_id,
                                         validation=validation, cancel=cancel)
                yield from events
            finally:
                if events is not None:
                    events.close()
                # A disconnect before the generator starts, or failed preparation, cannot run Service.run's cleanup.
                emb = getattr(svc.embeddings, "path", None)
                if emb:
                    Path(emb).unlink(missing_ok=True)

        def _openai(self, req):
            req = svc.with_shared(req, "openai")
            req["_api"] = "web" if req.get("strata_resume") is True else "openai"   # the Monitor's request table
            req["_session"] = svc.session_identity(self.headers, req)
            req["_priority"] = sessioncache.tier_priority(req.get("service_tier"))
            svc.check_request(req)                             # a bad sampling field or logit_bias: a 400, now
            if os.environ.get("STRATA_DEBUG_PROMPT"):
                _debug_dump("req", {"req": req})
            messages, tools, kw = openai_to_messages(req, deepseek=getattr(svc.template, "deepseek", False),
                                                     string_tool_args=getattr(svc.template, "string_tool_args", False))
            max_req = max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            use_mcp = req.get("strata_mcp") is True and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            extra = []
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            # the web app's Web Search toggle (serve/web_search.py): a client's own web_search tool wins its name
            # (the client runs that one itself, so no prefetch either); otherwise the toggle offers the native
            # tool to the model and run_with_web_search prefetches results into the latest user message.  Off -
            # the default - is exactly the path below: no search, no extra tool, nothing in the prompt.
            use_search = req.get("web_search") is True and web_search.TOOL_NAME not in own
            expose_tool = use_search and req.get("tool_choice") != "none"   # "none" offers no tools, this one included
            if use_search:
                if not self._own_page("web search can be used"):   # the server reaches out with the user's prompt
                    return
                if expose_tool:
                    tools = (tools or []) + [web_search.tool_template()]
            cancel = threading.Event()
            escape_thinking = threading.Event() if req.get("strata_resume") is True else None
            if escape_thinking is not None:   # (the web app's "Skip thinking": its job holds this same Event)
                req["_escape_thinking"] = escape_thinking
            if not (req.get("stream") and req.get("strata_resume") is True):   # (the web app's runs on, by design)
                watch_client(self, cancel)
            if use_search:
                # prepare() waits until the search lands (run_with_web_search): the page sees "Searching the
                # web…" before a token is generated, and the prompt it prepares already holds the snippets.
                loop_names = {t["name"] for t in extra} | ({web_search.TOOL_NAME} if expose_tool else set())
                run = run_with_web_search(svc, req, messages, tools, kw, max_new, max_req, cancel, svc.mcp,
                                          loop_names, search_keys=getattr(svc, "web_search_keys", None),
                                          expose_tool=expose_tool)
                chunks = openai_chunks(svc, req, [], False, tools, max_new, cancel, run=run)
            else:
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, guard=svc._loop_guard_on(req),
                                                     api=req.get("_api"))
                if kw.get("_prefill"):                             # a required tool call starts the answer
                    req = {**req, "_prefill": kw["_prefill"]}
                req = {**req, "_blocked": kw.get("_blocked")}      # calls the loop guard blocks (Service.prepare)
                req = {**req, "_think_resume": kw.get("_think_resume")}
                req = {**req, "_open": kw.get("_open")}             # the partial-reuse seam (Service.generation_open)
                req = {**req, "_think_req": kw.get("_think_req"),   # a client's numeric thinking budget
                       "_act_suffix": kw.get("_act_suffix")}        # the harness "act now" note (Service.prepare)
                _debug_req("openai", req, messages, tools, max_new, thinking, len(ids))
                run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req, cancel,
                                   {t["name"] for t in extra}) if use_mcp else None
                chunks = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
            if not req.get("stream"):
                return self._json(200, openai_collect(chunks, logprobs=logprobs_asked(req) is not None))
            if req.get("strata_resume") is True:
                # the web app: the answer runs on if the connection drops; the page reconnects to it by id
                first = next(chunks)
                job = StreamJob(first["id"], itertools.chain(
                    [first], carry_embeddings(svc.embeddings, getattr(svc.embeddings, "path", None), chunks)), cancel,
                    escape_thinking)
                jobs_put(job)
                self._sse()
                self._stream_job(job, 0)
                return
            self._sse()
            try:
                # strata-relic v0.3.0 / upstream #10915 (MIT/VitalyAnkh): the closing finish/usage
                # chunk(s) are held and written with `data: [DONE]` in ONE write (3 -> 1 writes with
                # include_usage), while every content chunk still flushes immediately.
                pending = b""
                for c in chunks:
                    if c is None:
                        if pending:
                            self.wfile.write(pending)
                            pending = b""
                        self.wfile.write(b": keep-alive\n\n")      # an SSE comment: clients ignore it
                    else:
                        frame = b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n"
                        if _sse_closing(c):
                            pending += frame
                            continue
                        if pending:
                            self.wfile.write(pending)
                            pending = b""
                        self.wfile.write(frame)
                    self.wfile.flush()
                self.wfile.write(pending + b"data: [DONE]\n\n")
            except OSError:
                cancel.set()                                 # client went away: stop the engine
                chunks.close()
            except EngineDied as e:                          # mid-stream: say so, then end the stream properly
                err = {"error": {"type": "server_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started: the
                err = {"error": {"type": "server_error", "message": str(e)}}   # headers are sent, so no 400 now
                self.wfile.write(b"data: " + json.dumps(err).encode() + b"\n\ndata: [DONE]\n\n")

        def _stream_job(self, job: StreamJob, n: int):
            """A StreamJob's chunks from index n as SSE until it completes; a reader that goes away leaves it running."""
            job.reader(True)
            try:
                while True:
                    items, done = job.wait(n, 10.0)
                    if not items and not done:
                        self.wfile.write(b": keep-alive\n\n")
                    for c in items:
                        self.wfile.write(b"data: " + json.dumps(c, ensure_ascii=False).encode() + b"\n\n")
                    n += len(items)
                    self.wfile.flush()
                    if done and n >= len(job.items):
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        return
            except OSError:
                return
            finally:
                job.reader(False)

        def _job_get(self):
            q = parse_qs(urlsplit(self.path).query)
            job = JOBS.get(q.get("id", [""])[0])
            if job is None:
                self._json(404, {"error": {"message": "no such answer (finished more than 15 minutes ago?)"}})
                return
            try:
                start = max(0, int(q.get("from", ["0"])[0]))
            except ValueError:
                start = 0
            self._sse()
            self._stream_job(job, start)

        def _job_cancel(self):
            body = self._body()
            if not self._own_page("answers can be stopped"):
                return
            try:
                jid = (json.loads(body or b"{}") or {}).get("id", "")
            except ValueError:
                jid = ""
            job = JOBS.get(jid)
            if job is not None:
                job.cancel.set()
            self._json(200, {"cancelled": job is not None})

        def _job_escape_thinking(self):
            """POST /v1/strata/escape-thinking {"id": job}: the dashboard's "Skip thinking" - the generation
            closes its thinking at the next sentence or line end (Service._sliced) and goes on with the answer.
            `supported` says whether this model has an end-of-thinking token to close with at all."""
            body = self._body()
            if not self._own_page("the thinking can be skipped"):
                return
            try:
                jid = (json.loads(body or b"{}") or {}).get("id", "")
            except ValueError:
                jid = ""
            job = JOBS.get(jid)
            skipped = job is not None and not job.done
            if skipped:
                job.escape.set()
            self._json(200, {"skipped": skipped, "supported": svc.think_end_id is not None})

        def _cancel_all(self):
            """POST /v1/cancel: cancel every active model request, for OpenCode/session.interrupt integration."""
            body = self._body()                         # consume and ignore; no id required
            with ACTIVE_CANCELS_LOCK:
                active = list(ACTIVE_CANCELS)
            for cancel in active:
                cancel.set()
            with JOBS_LOCK:
                jobs = [j for j in JOBS.values() if not j.done]
            for job in jobs:
                job.cancel.set()
            self._json(200, {"cancelled": len(active) + len(jobs)})

        def _anthropic(self, req):
            req = svc.with_shared(req, "anthropic")
            req["_api"] = "anthropic"
            req["_session"] = svc.session_identity(self.headers, req)
            svc.check_request(req)                             # a bad sampling field: a 400, now
            messages, tools, kw = anthropic_to_messages(req, deepseek=getattr(svc.template, "deepseek", False),
                                                        string_tool_args=getattr(svc.template, "string_tool_args", False))
            max_new = int(req.get("max_tokens") or 0)                  # 0/-1: the rest of the context
            ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, guard=svc._loop_guard_on(req),
                                                 api=req.get("_api"))
            if kw.get("_prefill"):                             # a required tool call starts the answer
                req = {**req, "_prefill": kw["_prefill"]}
            req = {**req, "_blocked": kw.get("_blocked")}      # calls the loop guard blocks (Service.prepare)
            req = {**req, "_think_resume": kw.get("_think_resume")}
            req = {**req, "_open": kw.get("_open")}             # the partial-reuse seam (Service.generation_open)
            req = {**req, "_think_req": kw.get("_think_req"),   # a client's numeric thinking budget (thinking.budget_tokens)
                   "_act_suffix": kw.get("_act_suffix")}        # the harness "act now" note (Service.prepare)
            _debug_req("anthropic", req, messages, tools, max_new, thinking, len(ids))
            cancel = threading.Event()
            watch_client(self, cancel)
            events = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
            if not req.get("stream"):
                return self._json(200, anthropic_collect(events))
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, e = item
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(e, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except OSError:
                cancel.set()
                events.close()
            except EngineDied as e:                          # mid-stream: Anthropic's error event
                err = {"type": "error", "error": {"type": "api_error", "message": f"{e}; the next request restarts it"}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")
            except ValueError as e:                          # the engine's ERR after the stream started
                err = {"type": "error", "error": {"type": "api_error", "message": str(e)}}
                self.wfile.write(b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n")

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True          # handler threads never keep a stopping server alive

    def __init__(self, *args, **kwargs):
        self._request_slots = threading.BoundedSemaphore(_http_concurrency())
        super().__init__(*args, **kwargs)

    def process_request(self, request, client_address):
        # bounded concurrency: the acceptor waits here when every slot is taken, so excess connections sit in
        # the listen backlog instead of becoming blocked handler threads a retry storm can pile up unboundedly
        self._request_slots.acquire()
        try:
            super().process_request(request, client_address)
        except Exception:
            self._request_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._request_slots.release()
    # socketserver listens with a backlog of 5: an agent or a load of clients opening 30-40 connections at once got
    # "connection reset by peer" on the first ones (Strata 0.1.41); the requests wait in the server's queue instead
    # (STRATA_HTTP_BACKLOG overrides it)
    request_queue_size = _backlog()

    def server_close(self):
        service = getattr(self, "response_service", None)
        try:
            if service is not None:
                service.response_jobs.close()
        finally:
            super().server_close()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)


SERVER_ENV = ("STRATA_ENGINE_STALL_S", "STRATA_REQUEST_QUIET_S", "STRATA_DRAIN_S", "STRATA_HTTP_BACKLOG",
              "STRATA_MAX_BODY_MIB", "STRATA_FAIR_SLICE_S", "STRATA_DS4_KEEP_THINKING",
              "STRATA_SERVER_LOG", "STRATA_GLM_THINK_RESERVE", "STRATA_LOOP_GUARD", "STRATA_QUEUE_PING_S",
              "STRATA_UPDATE_CHECK", "STRATA_PACK_TEMPLATE") + RESPONSE_ENV_KEYS + \
    tuple(mntq_names.read_as(k) for k in ("MNTQ_DS4_RESTORE_POINTS", "MNTQ_DS4_RESTORE_TAIL"))


def apply_server_env(cfg: dict) -> None:
    """The config's "env" entries this server reads itself (`--env` puts every setting there; the rest go to the
    engine): in effect before it starts."""
    global ENGINE_STALL_S, REQUEST_QUIET_S, DRAIN_S
    for k in SERVER_ENV:
        v = (cfg.get("env") or {}).get(k)
        if v is not None:
            mntq_names.export_env(os.environ, {k: v})      # (under both names: the server reads some by MNTQ_ alone)
    ENGINE_STALL_S = _stall_seconds()
    REQUEST_QUIET_S = _quiet_seconds()
    DRAIN_S = _drain_seconds()
    Server.request_queue_size = _backlog()


def warn_tight_ram(arena_mib) -> None:
    """The model's experts live in RAM (INFO arena_mib, engine 0.1.10+).  With less than ~6 GB left beside them for the
    system, the engine and this server, Linux ends the engine mid-answer when memory runs out (issue #27) and Windows
    pages to disk; say so at start instead of after a lost answer."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(f"[mntq] WARNING: RAM is tight - the model's experts take {arena_mib / 1024:.1f} GB of this PC's "
              f"{total / 2**30:.0f} GB, leaving {left:.1f} GB for everything else. "
              + ("Linux may stop the engine in the middle of an answer. " if os.name != "nt" else
                 "Windows will slow down (paging to disk). ")
              + "Close other programs, or run START-HERE --setup and pick a smaller size (Q2_0 / IQ2_XS).", flush=True)


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=8095) -> ThreadingHTTPServer:
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    svc.listen = (host, httpd.server_address[1])         # (the dashboard's Port setting starts from it)
    httpd.response_service = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


SHARED_KEYS = ("reasoning_effort", "temperature", "top_p", "top_k", "seed", "max_tokens", "experimental_speed_projection",
               "repetition_penalty", "frequency_penalty", "presence_penalty")


def clean_shared_defaults(d) -> dict:
    """The Chat settings other apps get (POST /settings): only known keys, each checked; ValueError names a bad one."""
    if d is None:
        return {}
    if not isinstance(d, dict):
        raise ValueError("defaults must be an object")
    out = {}
    for key, value in d.items():
        if value is None or value == "":
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "reasoning_effort":   # (kept by its own name: medium / xhigh are MiniMax's, GLM's High / Max else)
            if effort_level(value) is None:
                raise ValueError(f"reasoning_effort: {EFFORT_WORDS}")
            value = effort_name(value)
        elif key == "temperature":
            if not number or not 0 <= value <= 2:
                raise ValueError("temperature: 0..2")
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise ValueError("top_p: 0 < top_p <= 1")
        elif key == "min_p":                            # the Chat's Min-p (the Creative preset's 0.05)
            if not number or not 0 <= value < 1:
                raise ValueError("min_p: 0 <= min_p < 1")
        elif key == "top_k":
            if not number or value != int(value) or not 0 <= value <= 64:   # (0: no top-k cut - the page's "off")
                raise ValueError("top_k: an integer 0..64")
            value = int(value)
        elif key in ("seed", "max_tokens"):
            if not number or value != int(value) or value <= 0:
                raise ValueError(f"{key}: a positive integer")
            value = int(value)
        elif key == "repetition_penalty":               # (the Chat's penalties: only those its user set)
            if not number or not 0 < value <= 10:
                raise ValueError("repetition_penalty: above 0, at most 10 (1 = off)")
        elif key in ("frequency_penalty", "presence_penalty"):
            if not number or not -2 <= value <= 2:
                raise ValueError(f"{key}: -2..2 (0 = off)")
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise ValueError("experimental_speed_projection: true or false")
        else:
            raise ValueError(f"unknown setting {key!r}")
        out[key] = float(value) if key in ("temperature", "top_p", "min_p") or key.endswith("_penalty") else value
    return out


def chat_template_path(tpath) -> Path:
    """The template a model renders with (main): its tokenizer's chat_template.jinja (the pack's copy: MiniMax's and
    DeepSeek's are tools/mm3's and tools/ds4's - DeepSeek's rendered by its pinned encoder, serve/ds41_encoding.py -
    CYBER-FROST's its own, verbatim), a GLM-5 pack's swapped for serve/glm5_chat_template.jinja (MNTQ_PACK_TEMPLATE=1
    keeps the pack's), and serve/chat_template.jinja when the tokenizer has none."""
    tpl = Path(tpath) / "chat_template.jinja"
    tpl = tpl if tpl.exists() else ROOT / "serve/chat_template.jinja"
    glm5 = ROOT / "serve/glm5_chat_template.jinja"
    if glm5.exists() and os.environ.get("MNTQ_PACK_TEMPLATE") != "1" and tpl != glm5:
        head = tpl.read_text(encoding="utf-8", errors="replace")
        if head.startswith("[gMASK]<sop>") and "reasoning_effort in ['low', 'high']" in head:
            tpl = glm5
    return tpl


def sampling_defaults_from_config(cfg: dict) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored. The model's own defaults (mntq_quants.model_defaults, its publisher's
    generation config - the same values llama.cpp seeds from the GGUF) sit underneath: a sampling block that
    names only some fields, or an empty one, no longer drops the rest to bare engine defaults."""
    out = dict(mntq_quants.model_defaults(cfg)[0])
    for key, value in (cfg.get("sampling") or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[mntq] config sampling.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[mntq] config sampling.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[mntq] config sampling.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 1 <= value <= 64:
                raise SystemExit(f"[mntq] config sampling.top_k={value!r}: the sampled path takes an integer 1..64")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[mntq] config sampling.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[mntq] config sampling.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[mntq] config sampling.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < -1:
                raise SystemExit(f"[mntq] config sampling.penalty_last_n={value!r}: expected an integer >= -1 (0 = no "
                                 "penalties, -1 = the whole context)")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[mntq] config sampling.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "experimental_speed_projection":
            if not isinstance(value, bool):
                raise SystemExit(f"[mntq] config sampling.experimental_speed_projection={value!r}: expected true or "
                                 "false (the default for requests that leave it out, when the engine has the vector)")
            out[key] = value
        else:
            print(f"[mntq] config sampling.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def request_stop(stop: threading.Event, why: str) -> None:
    """The server's stop, once: main() wraps up the request in progress and ends the engine."""
    if not stop.is_set():
        stop.set()
        print(f"[mntq] stopping ({why}): the engine ends", flush=True)


def stop_signals(stop: threading.Event) -> None:
    """SIGTERM, SIGINT (Ctrl+C), SIGHUP (the terminal closed) and Windows' SIGBREAK (Ctrl+Break) stop the server
    (request_stop).  A later one is ignored while it stops - but a second Ctrl+C raises KeyboardInterrupt: at once.  A
    signal that is ignored (nohup) stays ignored."""
    import signal

    def on(signum, frame):
        if stop.is_set():
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            return
        request_stop(stop, signal.Signals(signum).name)
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, on)
        except (OSError, RuntimeError, ValueError):
            pass


def watch_parent(stop, stdin=None, getppid=None, poll: float = 1.0) -> None:
    """--parent-pipe: stdin is a pipe from the program that started the server (mntq.py), which writes nothing and
    holds it open while it runs.  Its end - however that program ended: a crash, SIGKILL, Task Manager - closes it,
    and the EOF stops the server (`stop(why)`) as Ctrl+C does.  On POSIX a new parent process does too (the parent
    ended and init or a subreaper took the server).  Both watch from threads of their own."""
    src = stdin if stdin is not None else getattr(sys.stdin, "buffer", None)

    def closed_polling():
        # Windows: the CRT keeps a descriptor's lock for a whole blocking read(), and the first `import numpy` (a
        # picture, in a request's thread) waits on stdin's: the server froze (#444).  Polling the pipe holds no lock.
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = wintypes.HANDLE(msvcrt.get_osfhandle(src.fileno()))
        avail = wintypes.DWORD()
        while k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):
            if avail.value:
                src.read1(avail.value)
            time.sleep(0.25)
        return ctypes.get_last_error() == 109      # ERROR_BROKEN_PIPE: the parent's end is closed

    def eof():
        try:
            if not (os.name == "nt" and stdin is None and closed_polling()):
                while src.read(1 << 12):
                    pass
        except (OSError, ValueError, AttributeError):
            pass
        stop("the program that started it ended")
    if src is not None:
        threading.Thread(target=eof, name="parent-pipe", daemon=True).start()
    if os.name == "nt" and getppid is None:
        return
    getppid = getppid or os.getppid
    first = getppid()

    def orphan():
        while getppid() == first:
            time.sleep(poll)
        stop("its parent process ended")
    threading.Thread(target=orphan, name="parent-pid", daemon=True).start()


class ServerLogTee:
    """stdout as it was, and the same text appended to the run's log (where the engine already writes its own lines).
    This server only printed to the terminal, so a run whose window was closed - or that was started by a script - left
    no record of what it did: a request that waited minutes for its turn, an engine restarted mid-session, a queue that
    stopped moving.  That record is what a report of a stuck server needs."""

    def __init__(self, stream, handle, lock=None):
        self.stream, self.handle = stream, handle
        self.lock = lock or threading.Lock()

    def write(self, text):
        with self.lock:
            try:
                self.handle.write(text)
            except (OSError, ValueError):                # the log went away: the terminal still gets the line
                pass
        return self.stream.write(text)

    def flush(self):
        try:
            self.stream.flush()
        except (OSError, ValueError):
            pass
        with self.lock:
            try:
                self.handle.flush()
            except (OSError, ValueError):
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


class StampedStdout:
    """stdout with a local `HH:MM:SS ` before each of this server's own lines (`[mntq] ...`, #783); the engine's lines and
    any other text pass through as they are.  A line is stamped when it starts, whatever pieces print() writes it in."""

    def __init__(self, stream):
        self.stream, self.at_start, self.lock = stream, True, threading.Lock()

    def write(self, text):
        with self.lock:
            out = []
            for seg in text.splitlines(keepends=True):
                if self.at_start and seg.startswith("[mntq]"):
                    out.append(time.strftime("%H:%M:%S "))
                out.append(seg)
                self.at_start = seg.endswith(chr(10)) or seg.endswith(chr(13))
            if out:
                self.stream.write("".join(out))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


_LOG_WRITERS: dict[str, tuple[object, "threading.Lock"]] = {}
_LOG_WRITERS_LOCK = threading.Lock()


def _shared_log(path: str):
    """One handle and one lock per log path.  The engine's stderr pump and the server's stdout tee must not
    append to the same file through two independent handles: a line split across writes came out torn."""
    key = os.path.abspath(path)
    with _LOG_WRITERS_LOCK:
        entry = _LOG_WRITERS.get(key)
        if entry is None:
            entry = (open(key, "a", encoding="utf-8", buffering=1), threading.Lock())
            _LOG_WRITERS[key] = entry
        return entry


class SharedLogSink:
    """A file-like sink used for the engine's stderr; routes every write through the shared log lock."""

    def __init__(self, path: str):
        self.handle, self.lock = _shared_log(path)

    def write(self, text):
        with self.lock:
            try:
                self.handle.write(text)
            except (OSError, ValueError):
                pass
        return len(text)

    def flush(self):
        with self.lock:
            try:
                self.handle.flush()
            except (OSError, ValueError):
                pass


def tee_server_log(path: str) -> None:
    """This server's own lines (`[mntq] ...`) go to `path` as well as this terminal (STRATA_SERVER_LOG=0: terminal
    only).  The engine's stderr goes through the same handle and lock, so the file tells both sides of a request."""
    path = os.path.abspath(path)
    if not path or isinstance(sys.stdout, ServerLogTee):
        return
    try:
        handle, lock = _shared_log(path)
    except OSError as e:
        print(f"[mntq] this server's lines cannot also go to {path} ({e}): they stay on this terminal", flush=True)
        return
    print(f"[mntq] this server's lines go to {path} too", flush=True)
    sys.stdout = ServerLogTee(sys.stdout, handle, lock)


def validate_server_config(config_path, engine: str = "mock") -> tuple[list[str], list[str]]:
    """Check a run config without starting anything (llm-d EPP's --validate-config, one-machine sized):
    the file parses, the fields the server consumes at startup have the types it expects, and the paths
    it would open (engine exe for a real engine, tokenizer, vision mmproj) are there. Returns
    (errors, warnings); unknown top-level keys are not flagged - setup writes metadata beside the
    fields this server reads (installer, port, ...)."""
    errors: list[str] = []
    warnings: list[str] = []
    if not config_path:
        return ["--validate-config needs --config <file>"], warnings
    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    except OSError as e:
        return [f"cannot read the config ({e})"], warnings
    except ValueError as e:
        return [f"the config is not valid JSON ({e})"], warnings
    if not isinstance(cfg, dict):
        return [f"the config must be a JSON object, not {type(cfg).__name__}"], warnings

    def bad(key, what):
        errors.append(f"{key}: expected {what}, got {cfg.get(key)!r}")

    if (v := cfg.get("exe")) is not None:
        if not isinstance(v, str) or not v:
            bad("exe", "a path string")
        elif engine in ("mntq", "llama") and not Path(v).exists():
            errors.append(f"exe: no such file ({v}) - the engine would not start")
    if (v := cfg.get("args")) is not None and not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
        bad("args", "a list of strings")
    if (v := cfg.get("cwd")) is not None:
        if not isinstance(v, str):
            bad("cwd", "a path string")
        elif v and not Path(v).is_dir():
            errors.append(f"cwd: no such directory ({v})")
    if (v := cfg.get("tokenizer")) is not None:
        if not isinstance(v, str):
            bad("tokenizer", "a path string")
        elif not Path(v).is_dir():
            errors.append(f"tokenizer: no such directory ({v})")
        elif not (Path(v) / "vocab.json").exists():
            (errors if engine in ("mntq", "llama") else warnings).append(
                f"tokenizer: no vocab.json in {v} (the server would fail or fall back to a byte tokenizer)")
    for key in ("model_name", "host", "log"):
        if cfg.get(key) is not None and not isinstance(cfg.get(key), str):
            bad(key, "a string")
    if (v := cfg.get("port")) is not None and (isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 65535):
        bad("port", "an integer in 1..65535")
    if cfg.get("gpu") is not None:
        try:
            _gpus = gpu_list(cfg)   # the shapes the server accepts: 2, [0, 2] or "0,2"
            if any(g < 0 for g in _gpus):
                raise ValueError
        except (TypeError, ValueError):
            bad("gpu", "a GPU number, [0, 2] or \"0,2\"")
    if (v := cfg.get("backend")) is not None:
        if not isinstance(v, str):
            bad("backend", "a string")
        elif v and v not in ("cuda", "hip", "metal", "cpu", "vulkan"):
            warnings.append(f"backend: {v!r} is not a known backend (the server treats it as CUDA)")
    if (v := cfg.get("env")) is not None and not (
            isinstance(v, dict) and all(isinstance(k, str) and isinstance(x, (str, int, float, bool))
                                         for k, x in v.items())):
        bad("env", "an object of string to string/number/bool")
    if (v := cfg.get("lib_dirs")) is not None:
        if not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            bad("lib_dirs", "a list of path strings")
        else:
            for d in v:
                if not Path(d).is_dir():
                    warnings.append(f"lib_dirs: no such directory ({d}) - it would be skipped")
    if (v := cfg.get("sampling")) is not None and not (
            isinstance(v, dict) and all(isinstance(x, (int, float, bool, str, type(None))) for x in v.values())):
        bad("sampling", "an object of numbers/strings")
    if (v := cfg.get("reasoning_effort")) is not None:
        if isinstance(v, bool) or not isinstance(v, (str, int)):
            bad("reasoning_effort", "a level name or a number 0..100")
        elif isinstance(v, int) and not 0 <= v <= 100:
            bad("reasoning_effort", "a number in 0..100")
        elif isinstance(v, str):
            try:
                effort_kwargs(v)
            except ValueError:
                try:
                    deepseek_effort_kwargs(v)
                except ValueError:
                    errors.append(f"reasoning_effort: {v!r} is not a known level")
    if (v := cfg.get("thinking_budget")) is not None and (
            isinstance(v, bool) or not isinstance(v, int) or v < 0):
        bad("thinking_budget", "a non-negative integer")
    if (v := cfg.get("idle_unload_s")) is not None and (
            isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0):
        bad("idle_unload_s", "a non-negative number of seconds")
    if cfg.get("fit_max_tokens") is not None and not isinstance(cfg.get("fit_max_tokens"), bool):
        bad("fit_max_tokens", "true or false")
    if (v := cfg.get("cors_origins")) is not None and not (
            isinstance(v, list) and all(isinstance(x, str) for x in v)):
        bad("cors_origins", "a list of origin strings")
    if (v := cfg.get("vision")) is not None:
        if not isinstance(v, dict):
            bad("vision", "an object")
        elif v.get("mmproj") is not None and not Path(str(v["mmproj"])).exists():
            errors.append(f"vision.mmproj: no such file ({v['mmproj']})")
    if (v := cfg.get("log")) is not None and isinstance(v, str) and v and not Path(v).parent.exists():
        warnings.append(f"log: the directory for {v} does not exist (the run log would not be written)")
    return errors, warnings


def dashboard_profile(exe) -> Path:
    """The stable per-browser profile directory the dashboard window runs in: its IndexedDB/localStorage
    hold the chats and settings between starts, in place (never copied per start; `_seed_dashboard_profile`
    only fills in storage an earlier throwaway profile still holds when this one has none yet).
    `MNTQ_DASHBOARD_PROFILE` overrides the location."""
    override = os.environ.get("MNTQ_DASHBOARD_PROFILE", "").strip()
    if override:
        return Path(override).expanduser()
    browser = "edge" if Path(exe).name.lower().startswith("msedge") else "chrome"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "Mantiq" / "dashboard-profiles" / browser
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Mantiq" / "dashboard-profiles" / browser
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "mntq" / "dashboard-profiles" / browser


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _seed_dashboard_profile(url: str, profile: Path, sources: list) -> None:
    """Carry this origin's chats/settings storage into `profile` from the newest earlier one that holds
    it, when `profile` has none for this origin yet (a first start, or the recovery of chats a throwaway
    profile from a brief fresh-profile start still holds).  It never overwrites storage already there -
    the stable profile's own chats are the ones that count.  Best effort only: callers close the browsers
    holding these profiles first, and a copy that cannot be read or completed is removed again (a partial
    LevelDB must never be left for a browser to open as an empty/corrupt database)."""
    try:
        parts = urlsplit(url)
        origin = (f"{parts.scheme}_{parts.hostname}_"
                  f"{parts.port or (443 if parts.scheme == 'https' else 80)}.indexeddb.leveldb")
    except ValueError:
        return
    dst_db = profile / "Default" / "IndexedDB" / origin
    if dst_db.is_dir():
        return
    here = [s for s in sources if s != profile
            and (s / "Default" / "IndexedDB" / origin).is_dir()]
    if not here:
        return
    cand = max(here, key=lambda s: _mtime(s / "Default" / "IndexedDB" / origin))
    try:
        dst_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cand / "Default" / "IndexedDB" / origin, dst_db, dirs_exist_ok=True)
        src_ls = cand / "Default" / "Local Storage" / "leveldb"
        if src_ls.is_dir():
            shutil.copytree(src_ls, profile / "Default" / "Local Storage" / "leveldb", dirs_exist_ok=True)
    except OSError:
        shutil.rmtree(dst_db, ignore_errors=True)       # (no partial database left behind)
        return
    print(f"[mntq] dashboard chats carried over from {cand} into {profile}", flush=True)


def _process_cmdlines(names: tuple) -> dict:
    """{pid: command line} for running processes whose image name is in `names` (Windows, 64-bit:
    Toolhelp snapshot + each process's PEB.  No subprocess - spawning PowerShell to enumerate other
    processes' command lines is refused outright by some endpoint protection).  Raises OSError where
    the platform/toolbox cannot do it, so the caller can fall back."""
    import ctypes
    from ctypes import wintypes
    if sys.maxsize <= 2 ** 32:
        raise OSError("only the 64-bit PEB layout is handled")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll")

    class ENTRY(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_void_p),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", ctypes.c_wchar * 260)]

    class PBI(ctypes.Structure):
        _fields_ = [("Reserved1", ctypes.c_void_p), ("PebAddress", ctypes.c_void_p),
                    ("Reserved2", ctypes.c_void_p * 2), ("UniqueId", ctypes.c_void_p),
                    ("InheritedId", ctypes.c_void_p)]

    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ENTRY)]
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(ENTRY)]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                           ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    ntdll.NtQueryInformationProcess.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p,
                                                wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]

    def read_mem(handle, addr, size):
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t()
        if not kernel32.ReadProcessMemory(handle, ctypes.c_void_p(addr), buf, size, ctypes.byref(got)):
            return None
        return buf.raw[:got.value]

    snap = kernel32.CreateToolhelp32Snapshot(0x2, 0)      # TH32CS_SNAPPROCESS
    if not snap or snap == ctypes.c_void_p(-1).value:
        raise OSError("process snapshot failed")
    want = {n.lower() for n in names}
    out = {}
    try:
        entry = ENTRY()
        entry.dwSize = ctypes.sizeof(entry)
        if not kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            return out
        while True:
            if (entry.szExeFile or "").lower() in want:
                pid = int(entry.th32ProcessID)
                handle = kernel32.OpenProcess(0x1410, False, pid)   # QUERY_INFORMATION | VM_READ
                if handle:
                    try:
                        pbi = PBI()
                        if ntdll.NtQueryInformationProcess(handle, 0, ctypes.byref(pbi),
                                                           ctypes.sizeof(pbi), None) == 0 and pbi.PebAddress:
                            raw = read_mem(handle, pbi.PebAddress + 0x20, 8)          # ProcessParameters
                            if raw:
                                params = ctypes.c_void_p.from_buffer_copy(raw).value
                                uni = read_mem(handle, params + 0x70, 16)             # CommandLine (x64)
                                if uni:
                                    length = int.from_bytes(uni[0:2], "little")
                                    buf_addr = ctypes.c_void_p.from_buffer_copy(uni[8:16]).value
                                    data = read_mem(handle, buf_addr, length) if buf_addr and length else b""
                                    if data:
                                        out[pid] = data.decode("utf-16-le", "replace")
                    finally:
                        kernel32.CloseHandle(handle)
            if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                break
    finally:
        kernel32.CloseHandle(snap)
    return out


def _dashboard_pids(profiles: list, names: tuple = ("chrome.exe", "msedge.exe")) -> list:
    """PIDs of Chrome/Edge processes running on one of these --user-data-dir profiles (Windows; the
    dashboard's own dedicated-profile windows only - matched by their command line)."""
    hints = [str(p) for p in profiles if p]
    if not hints or sys.platform != "win32":
        return []
    try:
        cmds = _process_cmdlines(names)
    except Exception:  # noqa: BLE001 - no enumeration this way: the PowerShell fallback below
        cmds = None
    if cmds is not None:
        return [pid for pid, cmd in cmds.items() if any(h in cmd for h in hints)]
    names_ps = " -or ".join(f"$_.Name -eq '{n}'" for n in names)
    script = ("$hints = $env:MANTIQ_DASHBOARD_PROFILES -split ';'; "
              "Get-CimInstance Win32_Process | "
              f"Where-Object {{ {names_ps} }} | "
              "ForEach-Object { $cmd = $_.CommandLine; $procId = $_.ProcessId; "
              "foreach ($h in $hints) { if ($cmd -like ('*' + $h + '*')) { $procId } } }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                             text=True, timeout=20,
                             env=dict(os.environ, MANTIQ_DASHBOARD_PROFILES=";".join(hints)))
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [int(x) for x in (out.stdout or "").split() if x.strip().isdigit()]


def _close_dashboard_browsers(profiles: list) -> None:
    """Close Mantiq's own previous dashboard window(s) on these profiles, gracefully first (taskkill
    without /F: Chrome/Edge shut down and flush their storage), then forced if one ignores it.  A new
    start must open its own window: launched against a profile whose browser is still running, Chrome
    hands the launch to that process - the old window comes (or doesn't) forward with the previous
    start's tab, cache and page state, and no fresh window opens."""
    pids = _dashboard_pids(profiles)
    if not pids:
        return
    for pid in pids:
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T"], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
    for _ in range(10):                                  # (up to ~5 s to exit gracefully)
        time.sleep(0.5)
        pids = _dashboard_pids(profiles)
        if not pids:
            return
    for pid in pids:                                     # (this profile exists only for the dashboard)
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            pass
    time.sleep(1)


def _clear_dashboard_cache(profile: Path) -> None:
    """Remove the profile's HTTP/code caches, its saved session and any service worker registered on
    the dashboard's origin (its IndexedDB chats and Local Storage settings stay): with the browser
    closed, the next launch must fetch this start's page and scripts from the server - served
    no-store/no-cache - never a previous start's cached copy, and must not restore the previous
    start's tabs into the new window.  The service worker matters because a llama-server lane (an
    earlier direct start on the same origin) registers a workbox PWA worker that keeps intercepting
    navigations for its origin even after Mantiq is the server on the port, answering the new
    ?fresh= URL with llama-server's own 404 page."""
    dflt = profile / "Default"
    for rel in ("Cache", "Code Cache", "GPUCache", "Sessions", os.path.join("Network", "Cache"),
                "Service Worker", "CacheStorage", "Session Storage"):
        shutil.rmtree(dflt / rel, ignore_errors=True)
    for rel in ("Current Session", "Current Tabs", "Last Session", "Last Tabs"):
        try:
            (dflt / rel).unlink()
        except OSError:
            pass


def _fresh_url(url: str) -> str:
    """The dashboard address with a per-start ?fresh= query: a URL no earlier window, tab or cache entry
    is keyed to, so the document (and, in a reused profile, its subresources' revalidation) is read from
    the server this start shipped, never from the previous start's cache."""
    try:
        parts = urlsplit(url)
        query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "fresh"]
        query.append(("fresh", str(time.time_ns())))
        return urlunsplit(parts._replace(query=urlencode(query)))
    except ValueError:
        return url


def open_dashboard(url: str) -> None:
    """Open the dashboard in a browser, in its own window - Mantiq's default opening behaviour.  On Windows,
    Chrome or Edge gets a window on Mantiq's own stable profile (`dashboard_profile`, or
    `MNTQ_DASHBOARD_PROFILE`): the chats and settings the page keeps in that profile's IndexedDB/localStorage
    are never copied anywhere - they simply stay there between starts.  What makes the window fresh is
    everything around them: a still-open dashboard window of the previous start on this profile is closed
    first (launched against a running profile, Chrome hands the new launch to that process - the old
    window/tab, cache and page state come back instead of a fresh window), the profile's HTTP/code caches
    are cleared (the page is also served `no-store`, its scripts/styles `no-cache`, and the address carries
    a per-start ?fresh=), so every start reads the code it shipped.  Storage an earlier start left in a
    throwaway profile is carried over only when this profile has none for the origin yet.  Neither
    browser: the default one, a new window.  The first browser found is used and the call returns at once -
    nothing here waits for it to close."""
    if sys.platform == "win32":
        exe = next((p for p in (
            r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
            r"%LocalAppData%\Google\Chrome\Application\chrome.exe",
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
            r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe",
        ) if Path(os.path.expandvars(p)).is_file()), None)
        if exe is not None:
            throwaways = [p for p in Path(tempfile.gettempdir()).glob("mantiq-dashboard-*") if p.is_dir()]
            override = os.environ.get("MNTQ_DASHBOARD_PROFILE", "").strip()
            profile = Path(override).expanduser() if override else dashboard_profile(exe)
            _close_dashboard_browsers([profile, *throwaways])
            _seed_dashboard_profile(url, profile, throwaways)
            profile.mkdir(parents=True, exist_ok=True)
            _clear_dashboard_cache(profile)
            for old in throwaways:
                try:                                    # (a profile a browser left behind a day ago: nothing uses it now)
                    if old != profile and time.time() - _mtime(old) > 86400:
                        shutil.rmtree(old, ignore_errors=True)
                except OSError:
                    pass
            try:
                subprocess.Popen([os.path.expandvars(exe), f"--user-data-dir={profile}", "--new-window", "--no-first-run",
                                  "--no-default-browser-check", _fresh_url(url)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return
            except OSError:
                pass                                     # (no permission, a broken install: the default browser below)
    import webbrowser
    webbrowser.open_new(_fresh_url(url))


def sync_harness_context(svc: Service) -> None:
    """Keep an already-connected harness's context limit in step with the engine running now.

    A harness config written for a 131072-token engine that is now talking to a 98304-token one asks for more
    output than the context holds (the server clamps that, see the max_tokens note in prepare) and lets its
    prompt grow past the engine, where the request is refused with a 400 - the compaction loop the clamp exists
    to avoid.  Only a harness that is already connected *to this server* is rewritten: a machine that never ran
    --connect keeps no config, and one pointed somewhere else is left alone.  Writes only when the context
    differs, and never raises (a read-only or missing config directory must not stop the server)."""
    listen = getattr(svc, "listen", None) or (None, None)
    context = int(getattr(getattr(svc, "engine", None), "max_context", 0) or 0)
    model = getattr(svc, "model", "") or ""
    if not (context and model):
        return
    cfg = {"model_name": model, "host": listen[0], "port": listen[1],
           "args": ["--max-context", str(context)], "api_key": getattr(svc, "api_key", "") or None}
    target = resolve_target(None, [cfg])
    for harness in SUPPORTED_HARNESSES:
        try:
            path = config_path_for(harness)
            _audit, saved = audit_config(harness, path, target.model)
            if saved is None or saved.base_url != target.base_url or saved.context == target.context:
                continue                                 # not connected here, or already in step
            result = write_connect_config(harness, target)
        except (OSError, ValueError) as e:
            print(f"[mntq] could not update the {harness} context limit: {e}", flush=True)
            continue
        if result.action != "unchanged":
            print(f"[mntq] {harness}: context limit is {context} tokens now, updated {result.path}"
                  + (f" (backup: {result.backup})" if result.backup else ""), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["mock", "mntq", "strata", "llama"], default="mock")   # (strata: the old name, kept for older scripts; llama: the bundled llama-server behind this server)
    ap.add_argument("--harness-anti-loop", action=argparse.BooleanOptionalAction, default=None,
                    help="steer tool-bearing API requests out of probe loops (default: on when edit/write tools "
                         "are declared; env MNTQ_HARNESS_ANTI_LOOP, config \"harness_anti_loop\")")
    ap.add_argument("--max-probe-loops", type=int, default=None,
                    help="consecutive probe calls before the harness anti-loop guard steers (default 3; "
                         "env MNTQ_MAX_PROBE_LOOPS, config \"max_probe_loops\")")
    ap.add_argument("--ram-reserve-mb", type=int, default=None,
                    help="free RAM (MB) the memory guard keeps in reserve on Windows, evicting paused session "
                         "checkpoints below it (default 4096 on Windows, 0 off; env MNTQ_RAM_RESERVE_MB)")
    ap.add_argument("--max-cache-ram-mb", type=int, default=None,
                    help="cap (MB) on the session ledger's checkpoint-metadata footprint (default: 25%% of free "
                         "RAM; env MNTQ_MAX_CACHE_RAM_MB; 0 = no cap)")
    ap.add_argument("--config", help="mntq engine config (JSON: exe, args, cwd, tokenizer, model_name), "
                                     "written by setup.py")
    ap.add_argument("--validate-config", action="store_true",
                    help="check the --config file (parses, field types, paths the server would open) and exit "
                         "0/1 without starting the engine")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", default=str(ROOT / "pack/full/tokenizer"),
                    help="pack tokenizer directory (falls back to a byte tokenizer if absent)")
    ap.add_argument("--open", action="store_true", help="open the local page in the browser once the model is ready")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help='unload the model after this many seconds without requests, so other programs can use the GPU '
                         'memory and the RAM; the next request loads it again (also "idle_unload_s" in the config; '
                         '0: never)')
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key", default=os.environ.get("STRATA_API_KEY", ""),
                    help="require this key on /v1/* (Authorization: Bearer ... or x-api-key); several separated by "
                         "commas; also $STRATA_API_KEY")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); the web app's chat can use their tools (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--parent-pipe", action="store_true",
                    help="stdin is a pipe from the program that started this server (mntq.py), open while it runs: "
                         "when it closes - that program ended, however it ended - the server stops as on Ctrl+C "
                         "(on Linux also when its parent process ends)")
    a = ap.parse_args()
    if a.engine == "strata":
        a.engine = "mntq"
    if a.validate_config:   # before anything is loaded: a bad config is reported here, not mid-startup
        _errors, _warnings = validate_server_config(a.config, a.engine)
        for _w in _warnings:
            print(f"[mntq] config warning: {_w}", flush=True)
        if _errors:
            for _e in _errors:
                print(f"[mntq] config error: {_e}", file=sys.stderr, flush=True)
            return 1
        print(f"[mntq] config OK ({a.config})", flush=True)
        return 0
    mntq_names.alias_env(os.environ)   # (MNTQ_* settings under the names the code and the engine read)
    cfg = mntq_names.env_in(json.loads(Path(a.config).read_text(encoding="utf-8-sig"))) if a.config else {}   # (a BOM: Notepad)
    if cfg and a.engine == "llama" and not str(cfg.get("model_name") or "").strip():
        lm = models.llama_model_of(cfg)
        cfg["model_name"] = lm.stem if lm else (Path(a.config).stem.removeprefix("mntq-") if a.config else "")
    apply_server_env(cfg)
    if not isinstance(sys.stdout, StampedStdout):       # (#783: a time before each [mntq] line, in the log too)
        sys.stdout = StampedStdout(sys.stdout)
    # the server's own lines go to the run's log as well (the engine writes its stderr there): a run whose terminal
    # was closed leaves the record a stuck queue needs (STRATA_SERVER_LOG=0 keeps them on the terminal only)
    _srv_log = os.environ.get("STRATA_SERVER_LOG")
    if _srv_log is None:
        _srv_log = str(cfg.get("log") or "")
    if _srv_log.strip().lower() not in ("", "0", "off", "no", "false", "none"):
        tee_server_log(_srv_log)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # issue #26: the run scripts pass no --host, the config can
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        ap.error(f"port {a.port} is already in use - is Mantiq (or another server) already running? "
                 f"Close it, or start this one with a different --port")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    tok = ByteTokenizer()
    tpath = Path(a.tokenizer)
    if a.engine in ("mntq", "llama") and a.config and not (tpath / "vocab.json").exists():
        ap.error(f"the model's tokenizer is missing ({tpath / 'vocab.json'}); run setup again")
    if (tpath / "vocab.json").exists():
        import strata_tokenizer as ST
        tok = ST.Tokenizer.from_dir(tpath)              # with the pack's own pre-tokenizer (GLM: glm4, #27)
    hub = hub_from_config(cfg, a.mcp_config)            # before the minutes of loading: a bad entry stops here
    svc = httpd = engine = vision = None
    if cfg and a.engine in ("mntq", "llama"):
        # The dashboard is up before the minutes of loading (a switch's load included): its bar follows the
        # engine's own stages from /health as they happen, instead of the page sitting dead until the model
        # is ready.  The engine object is a placeholder the real __init__ then fills (restart() does the
        # same); _engine_start is held across it, so a request meanwhile waits for this one start.
        engine = _placeholder_engine(StrataEngine if a.engine == "mntq" else LlamaServerEngine)
        svc = Service(engine, tok, ChatTemplate(chat_template_path(tpath)),
                      model_name=cfg.get("model_name", "qwen3.8-flash-next") if a.config else "", vision=None,
                      sampling_defaults={},
                      fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
        svc._engine_start.acquire()
        httpd = serve(svc, host=a.host, port=a.port)
        frm = os.environ.pop("MNTQ_SWITCH_FROM", None)   # (mntq.py: this start is a switch from that config -
        if frm:                                          #  a Cancel while loading goes back to it)
            svc.switch_from = frm
        if a.config:
            svc.config_path = str(Path(a.config).resolve())
    # no run config: no model is set up yet - the dashboard still runs (its Models page adds one, Add Local Model); the
    # engine is the mock one, as for --engine mock
    if a.engine == "mntq" and cfg:
        vision = None
        env = child_env(cfg)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if "sampling" not in cfg:                       # (a config without them: the model's own, not none)
            sampling_defaults = mntq_quants.model_defaults(cfg)[0]
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[mntq] sampling defaults from the {'config' if 'sampling' in cfg else 'model'}: {pretty}",
                  flush=True)
        vcfg = cfg.get("vision") or None
        vlog = (open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None) if vcfg else None
        venv = dict(env)
        if vcfg and vcfg.get("gpu") and gpu_list(cfg) and cfg.get("backend") not in ("hip", "metal", "cpu", "vulkan"):
            venv["CUDA_VISIBLE_DEVICES"] = str(gpu_list(cfg)[0])   # the encoder on the first GPU only
        # the GLM engine lends the encoder the tail of its expert cache while it encodes, sized by what the encoder
        # measured on this GPU ("resident": true keeps the encoder running beside the model, holding its VRAM)
        # (Metal: one memory shared with the engine, which answers ERR to VLEND / VRECLAIM: the encoder stays resident)
        on_demand = bool(vcfg) and vcfg.get("gpu") and not vcfg.get("resident") and cfg.get("backend") not in ("metal", "cpu", "vulkan")
        engine_env = env
        if on_demand:
            fp = vision_footprint(vcfg, venv, Path(a.config).resolve().with_name("vision-memory.json"),
                                  (gpu_list(cfg) or [0])[0])
            if fp is None:
                print("[mntq] images: the vision encoder could not be measured on the GPU - it runs on the CPU",
                      flush=True)
                vcfg, on_demand = dict(vcfg, gpu=False), False
            else:
                vcfg = dict(vcfg, max_tokens=fp[0])
                engine_env = dict(env, STRATA_GLM_VISION_LEND_MB=str((fp[1] >> 20) + 1))
                print(f"[mntq] images: the vision encoder needs {fp[1] / 2**30:.2f} GB on this GPU at up to {fp[0]} "
                      "image tokens", flush=True)
        if vcfg and not on_demand:
            print("loading the vision encoder ...", flush=True)
            if svc is not None:
                engine.load_progress.update(label="Loading the vision encoder…")
            vision = vision_start_safe(vcfg, log=vlog, env=venv)
        print("loading the model (the first start takes a minute or two) ...", flush=True)
        if len(gpu_list(cfg)) > 1:
            print(f"[mntq] layer split across GPUs {gpu_list(cfg)} ({cfg.get('layer_split') or 'auto'})", flush=True)
        t0 = time.time()
        if svc is None:
            engine = StrataEngine(cfg["exe"], engine_args(cfg), cwd=cfg.get("cwd"), log=cfg.get("log"), env=engine_env,
                                  required=False)
        else:   # (the early dashboard's placeholder: filled in place, the held _engine_start released after)
            try:
                engine.__init__(cfg["exe"], engine_args(cfg), cwd=cfg.get("cwd"), log=cfg.get("log"), env=engine_env,
                                required=False)
            finally:
                svc._engine_start.release()
        engine.load_s = round(time.time() - t0, 1)      # (the dashboard's estimate of a reload: this start's time)
        if getattr(engine, "start_error", None):
            print(f"[mntq] ERROR: {engine.start_error}. The dashboard stays up - fix the settings (for a long "
                  "context: KV streaming, or a smaller context) and load the model again; every attempt retries "
                  "the start. The engine's own lines are in its log.", flush=True)
        warn_tight_ram(engine.info.get("arena_mib"))
        if vision is None and not vcfg and engine.info.get("vision") == "ds4":
            # DeepSeek-V4.1: the engine's own vision tower (the checkpoint's); the server resizes the pictures
            vision = ds4_vision.Vision(ds4_vision.Geometry.from_info(engine.info),
                                       Path(tempfile.mkdtemp(prefix="mntq-ds4-pictures-")), Vision.load)
            room = engine.info.get("vision_room")
            where = (f"{engine.info.get('vision_mib')} MiB kept" if room in (None, "resident") else
                     f"none between pictures, ~{engine.info.get('vision_room_mib')} MiB while one is read, lent by "
                     + {"chunk": "the prompt buffers", "tail": "expert slots", "free": "free memory"}.get(room, room))
            print(f"[mntq] images: the model's vision tower runs in the engine (GPU {engine.info.get('vision_gpu')}: "
                  f"{where}), up to {vision.g.max_tokens} tokens a picture", flush=True)
        elif vision is None and not vcfg and engine.info.get("vision") == "mm3":
            # MiniMax-M3.1-Flash: the engine's own vision tower; the server resizes the pictures
            vision = mm3_vision.Vision(mm3_vision.Geometry.from_info(engine.info),
                                       Path(tempfile.mkdtemp(prefix="mntq-mm3-pictures-")), Vision.load)
            print(f"[mntq] images: the model's vision tower runs in the engine, up to {vision.g.max_pixels} pixels "
                  f"({vision.g.max_tokens} tokens) a picture", flush=True)
        elif vision is None and not vcfg and engine.info.get("vision") == "off":
            # (DeepSeek-V4.1: its tower did not load - the engine's NOTE line above says why; no pictures offered)
            print("[mntq] images: OFF - pictures are refused until the vision tower loads (see the line above)",
                  flush=True)
        if on_demand:
            lent = int(engine.info.get("vision_lend") or 0)
            if lent > 0:
                vision = Vision(vcfg, log=vlog, env=venv, start=False)
                vision.lend = lambda: engine.command("VLEND", "VLENT")
                vision.reclaim = lambda: engine.command("VRECLAIM", "VRECLAIMED")
                print(f"[mntq] images: the vision encoder starts when a picture arrives, in {lent / 2**30:.2f} GB "
                      "the model lends it", flush=True)
            else:   # the model's GPU memory is too small to lend that much (or an engine without lending)
                print("[mntq] images: the model cannot lend the vision encoder its GPU memory here - the encoder "
                      "runs on the CPU", flush=True)
                vision = vision_start_safe(dict(vcfg, gpu=False), log=vlog, env=venv)
    elif a.engine == "llama" and cfg:
        # The bundled llama-server behind Mantiq's dashboard: Qwen4's qwen4exp on a CPU-only install (the ggml CPU
        # engine does not implement it).  A dense lane added by add_dense_model keeps its direct llama-server start.
        env = child_env(cfg)
        sampling_defaults = sampling_defaults_from_config(cfg)
        if "sampling" not in cfg:
            sampling_defaults = mntq_quants.model_defaults(cfg)[0]
        vision = None
        if svc is None:
            engine = LlamaServerEngine(cfg["exe"], clamp_engine_threads(cfg.get("args") or []), cwd=cfg.get("cwd"),
                                       log=cfg.get("log"), env=env)
        else:   # (the early dashboard's placeholder, as in the mntq lane above)
            try:
                engine.__init__(cfg["exe"], clamp_engine_threads(cfg.get("args") or []), cwd=cfg.get("cwd"),
                                log=cfg.get("log"), env=env)
            finally:
                svc._engine_start.release()
    else:
        engine, vision, sampling_defaults = MockEngine(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mntq engine."],
            tok_s=float(os.environ.get("MNTQ_MOCK_TOK_S") or 0) or None), None, {}
    # the model's own chat template (exported with its tokenizer), else the original model's.  A GLM-5.3-Flash pack's
    # copy is the one its GGUF carried (August's): the template zai-org publishes now renders the same prompts and
    # matches tool results to their calls without nested loops (zai-org/GLM-5.3-Flash PR #63: 100 parallel calls
    # 137 -> 6 ms a render), so the server uses the copy shipped here (serve/glm5_chat_template.jinja) for a GLM-5
    # pack.  MNTQ_PACK_TEMPLATE=1 keeps the pack's own.
    tpl = chat_template_path(tpath)
    if svc is None:
        svc = Service(engine, tok, ChatTemplate(tpl),
                      model_name=cfg.get("model_name", "qwen3.8-flash-next") if a.config else "", vision=vision,
                      sampling_defaults=sampling_defaults,
                      fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True)
    else:   # (the dashboard started before the load: engine, defaults and vision join it now)
        svc.sampling_defaults = dict(sampling_defaults or {})
        svc.vision = vision
    if getattr(engine, "multi", 0) > 1:                 # n conversations at once: n places in the FIFO
        svc.fifo.set_capacity(engine.multi)
        print(f"[mntq] {engine.multi} conversations at once (--parallel)", flush=True)
    if "reasoning_effort" not in cfg and a.engine == "mntq":   # (a config without one: the model's own level)
        cfg = dict(cfg, reasoning_effort=mntq_quants.model_defaults(cfg)[1])
    if svc.template.deepseek and isinstance(cfg.get("reasoning_effort"), str):   # ("42" in the config = 42, #768)
        cfg = dict(cfg, reasoning_effort=config_budget(cfg["reasoning_effort"]))
    if cfg.get("reasoning_effort") or (svc.template.deepseek and cfg.get("reasoning_effort") is not None):
        try:
            (deepseek_effort_kwargs if svc.template.deepseek else effort_kwargs)(cfg["reasoning_effort"])
        except ValueError as e:
            raise SystemExit(f"[mntq] config reasoning_effort: {e}")
        svc.default_effort = cfg["reasoning_effort"]
        # (#363: DeepSeek's 1..100 budget is a level of its own - it was shown as "none")
        level = (effort_name if svc.template.minimax else effort_level)(svc.default_effort) or \
            (f"{svc.default_effort} of 100" if type(svc.default_effort) is int
                                                     else "none")
        if getattr(svc.template, "forced_thinking", False):   # (CYBER-FROST: Qwen's words, low / medium / xhigh)
            level = QWEN_EFFORT.get(level, level)
        print(f"[mntq] thinking level when a request names none: {level}"
              f"{'' if level in (svc.default_effort, f'{svc.default_effort} of 100') else f' (the config says {svc.default_effort})'}",
              flush=True)
    svc.think_budget = int(cfg["thinking_budget"] if cfg.get("thinking_budget") is not None else
                           mntq_quants.default_thinking_budget(cfg) if a.engine == "mntq"
                           else mntq_quants.DEFAULT_THINK_BUDGET)         if svc.think_end_id is not None else 0
    svc.idle_unload_s = max(0.0, a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0))
    if svc.think_budget:
        print(f"[mntq] thinking budget: {svc.think_budget} tokens (then the answer)", flush=True)
    if svc.think_end_id is not None and (cap := harness_think_cap()) is not None:
        step = harness_step_think()
        after = f"tool-result follow-ups think at most {step} tokens" if step else \
            "after a tool result the next request does not think"
        print(f"[mntq] harness requests (tools, not the web chat): thinking capped at {cap} tokens (under "
              f"{HARNESS_THINK_MAX}), then the model must answer or call a tool; {after}", flush=True)
    svc.model_management = model_management_setting(cfg)   # ("model_management": true: llama.cpp's load/unload/sse)
    if svc.model_management:
        print("[mntq] model management: on (/models/load, /models/unload, /models/sse)", flush=True)
    svc.loop_guard = loop_guard_setting(cfg)            # (MNTQ_LOOP_GUARD=0 or "loop_guard": false: off)
    if not svc.loop_guard:
        print("[mntq] loop guard: off (a request's \"loop_guard\": true turns it on for that request)", flush=True)
    svc.force_tool_choice = force_tool_choice_setting(cfg)   # ("force_tool_choice": "required"/a tool name, MNTQ_FORCE_TOOL_CHOICE)
    if svc.force_tool_choice:
        print(f"[mntq] forced tool choice for tool-bearing requests that ask for none: {svc.force_tool_choice}", flush=True)
    svc.loop_guard_api = loop_guard_api_setting(cfg)   # ("loop_guard_api": true / MNTQ_LOOP_GUARD_API=1: guard tool-bearing API requests too)
    if svc.loop_guard_api:
        print("[mntq] loop guard: also on tool-bearing API requests (loop_guard_api)", flush=True)
    svc.harness_anti_loop = a.harness_anti_loop if a.harness_anti_loop is not None else harness_anti_loop_setting(cfg)
    svc.max_probe_loops = max(1, min(20, a.max_probe_loops)) if a.max_probe_loops is not None \
        else max_probe_loops_setting(cfg)
    if svc.harness_anti_loop:
        print(f"[mntq] harness anti-loop: on (nudge after {svc.max_probe_loops} consecutive probes, force "
              f"edit/write at {svc.max_probe_loops + 1})", flush=True)
    svc.ram_reserve_mb = a.ram_reserve_mb if a.ram_reserve_mb is not None else ram_reserve_mb_setting(cfg)
    _cache_cap_mb = a.max_cache_ram_mb if a.max_cache_ram_mb is not None else max_cache_ram_mb_setting(cfg)
    if _cache_cap_mb is None:                     # auto: a quarter of the free RAM right now
        _free = sessioncache.available_ram_mb()
        _cache_cap_mb = int(_free * 0.25) if _free else 0
    svc.max_cache_ram_mb = max(0, int(_cache_cap_mb))
    if svc.ram_reserve_mb or svc.max_cache_ram_mb:
        print(f"[mntq] RAM guard: keep {svc.ram_reserve_mb} MB free RAM (evicting paused sessions under "
              f"pressure), checkpoint metadata cap {svc.max_cache_ram_mb} MB", flush=True)
    svc.api_key = a.api_key or cfg.get("api_key", "")
    try:
        svc.cors_origins = parse_cors_origins(cfg.get("cors_origins"))
    except ValueError as e:
        raise SystemExit(f"config: {e}")
    if svc.cors_origins:
        print("[mntq] browser pages allowed to call /v1/* (CORS): " + ", ".join(svc.cors_origins), flush=True)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on (issue #51)
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split (issue #112)
    svc.backend = cfg.get("backend")                    # the Monitor's GPU reader: sysfs on AMD/HIP, NVML otherwise
    svc.model_label = (mntq_quants.config_label(cfg)     # (configs of every release: by their installer record)
                       or (models.llama_label(cfg, Path(svc.config_path) if svc.config_path else None)
                           if str(cfg.get("engine") or "") == "llama" else None))
    if a.config:
        svc.config_path = str(Path(a.config).resolve())  # a context change from the dashboard is saved there
        p = Path(svc.config_path)                        # the tokens it serves, and what its API would have charged
        svc.savings = savings.Ledger(savings.ledger_path(p), p.name, svc.model, models.quant_label(cfg, p))
        threading.Thread(target=svc.finish_delete, daemon=True).start()   # (the model before, if the page deleted it)
    args = [str(x) for x in cfg.get("args") or []]
    if "--glm-pack" in args[:-1]:                       # (a GLM pack sits apart from its GGUF files: models_cfg/packs)
        svc.model_dir = models.shard_dir_of(cfg).resolve()
    elif "--gguf" in args[:-1]:                         # (Metal: the first GGUF file, no pack - the model's folder)
        svc.model_dir = Path(args[args.index("--gguf") + 1]).resolve().parent
    elif "-m" in args[:-1]:                             # (the llama lane: its GGUF, and the folder it sits in)
        svc.weights_file = Path(args[args.index("-m") + 1]).resolve()
        svc.model_dir = svc.weights_file.parent
        svc.trained_context = models.trained_context_gguf(svc.weights_file)
    if svc.model_dir and svc.trained_context is None:   # the model's folder: its first GGUF's header is read from it
        threading.Thread(target=lambda: setattr(svc, "trained_context", trained_context(svc.model_dir)),
                         daemon=True).start()
    if "--pack" in args[:-1]:                           # DeepSeek's pack (its ds4.txt), MiniMax's (mm3.txt); its folder
        svc.trained_context = trained_context_ds4(args[args.index("--pack") + 1])
        svc.model_dir = Path(args[args.index("--pack") + 1]).resolve().parent
        # (DeepSeek's engine drafts unless --dspark off / none - "none" does not even load the blocks - when the pack
        #  has them; MiniMax's says so itself, INFO dspark=)
        if models.family(cfg) == "deepseek":
            svc.dspark = models.flag(args, "--dspark", "on") not in ("off", "none") and models.ds4_has_drafter(cfg)
            try:
                svc.lookup = int(models.flag(args, "--suffix-draft", "3")) > 0
            except ValueError:
                svc.lookup = True
    if "--native" in args[:-1]:                         # the GGUF MNTQ loads beside the pack (the pack indexes it)
        svc.weights_file = Path(args[args.index("--native") + 1]).resolve()
    if a.config:                                        # the Chat settings shared with other apps, from last time
        svc.shared_path = str(Path(a.config).with_suffix("")) + ".shared-settings.json"
        try:
            svc.shared = clean_shared_defaults(json.loads(Path(svc.shared_path).read_text(encoding="utf-8")))
            if svc.shared:
                print("[mntq] other apps use the Chat settings: " +
                      ", ".join(f"{k}={v}" for k, v in svc.shared.items()), flush=True)
        except (OSError, ValueError):
            svc.shared = {}
    svc.web_search_keys = web_search.settings_from_config(cfg)   # provider settings by name only (keys never printed)
    _ws_names = (["SearXNG"] if svc.web_search_keys.get("searxng_url") or os.environ.get("SEARXNG_URL") else []) + \
        [k.split("_")[0].title() for k in web_search.api_keys(svc.web_search_keys)]
    if _ws_names:
        print(f"[mntq] web search providers configured: {', '.join(_ws_names)} "
              f"(provider={web_search.provider_settings(svc.web_search_keys)['provider']}; "
              "the Web Search toggle still decides per request)", flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[mntq] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for the web app's "
              f"chat: {', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = httpd or serve(svc, host=a.host, port=a.port)   # (already serving, when the load started early)
    svc.warmup_engine()                                     # (one tiny generation: first real answer stays fast)
    svc.start_idle_unload()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, /v1/responses, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''})", flush=True)
    sync_harness_context(svc)                           # a harness already connected: its context limit follows this engine
    print(f"       open http://{here}:{a.port}/ in a browser to chat; close this window to stop the model", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # issue #26: reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/   (API: http://{ip}:{a.port}/v1)", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key; the web page asks for it)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Mantiq " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    if a.open:
        # (no run config: no model is set up yet - the browser opens on the Models page, where one is added)
        page = "/#models" if not a.config else "/"
        open_dashboard(f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}{page}")
    # SIGTERM (llama-swap's cmdStop, systemd), SIGHUP (the terminal closed), Ctrl+C, Windows' Ctrl+Break and - with
    # --parent-pipe - the end of mntq.py (watch_parent) end the server alike: the engine gets QUIT and time to keep its
    # conversation.  A second signal while that runs (systemd signals the whole group, then the supervisor again) is
    # ignored instead of cutting it short - except a second Ctrl+C, which ends the server at once (the engine then ends
    # when its input closes).
    stop = threading.Event()
    stop_signals(stop)
    if a.parent_pipe:
        watch_parent(lambda why: request_stop(stop, why))
    try:
        while not stop.wait(0.5):                      # (a timed wait: signal handlers run on Windows too)
            pass
    except KeyboardInterrupt:
        request_stop(stop, "Ctrl+C")
    try:
        httpd.shutdown()
        # a request in progress is wrapped up, not dropped: its thinking is closed and it answers, for up to
        # STRATA_ENGINE_WRAP_S seconds (40), so the client still gets an answer and the turn ends; past that it is cut.
        # Requests still queued are refused. Then the engine ends (and keeps its conversation).
        svc.stopping = True
        wrap_s = float(os.environ.get("STRATA_ENGINE_WRAP_S", "40") or 0)
        if wrap_s > 0 and hasattr(engine, "wrap") and svc.status.get("busy"):
            print(f"[mntq] stopping: the request in progress closes its thinking and answers (up to {wrap_s:.0f} s)",
                  flush=True)
            engine.wrap()
            if svc.fifo.acquire(timeout=wrap_s):
                svc.fifo.release()
                print("[mntq] stopping: the request in progress finished", flush=True)
            else:
                print(f"[mntq] stopping: the answer was not done after {wrap_s:.0f} s - cut there", flush=True)
                engine.stop()
                # the cut request ends at its next step (DONE, or an error if the engine died): only then QUIT, so its
                # last lines are read by the request and not by close()
                with svc.fifo:
                    pass
        if hasattr(engine, "close"):
            engine.close()
        if vision:
            vision.close()
        if hub is not None:
            hub.close()
    except KeyboardInterrupt:                          # a second Ctrl+C: at once
        print("[mntq] stopped at once: the engine ends as its input closes", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
