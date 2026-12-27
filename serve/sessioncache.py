"""Session identity, per-session accounting and prefix-reuse prediction (serve side).

Concepts adapted from llm-d-router's agent-identity / session-state-producer /
approx-prefix-cache-producer, reshaped for one machine: there is no fleet to
route across, but the same two questions matter here - which conversation is
this turn part of (agents resend their whole history and pause on tool calls
while their prefix sits cached), and how much of this prompt was already
available to reuse before the engine answered.

Identity resolves from the headers agent clients already send (Claude Code,
OpenCode, Codex) or a Responses `prompt_cache_key`. The ledger tracks turns,
in-flight requests and token totals per session; eviction skips sessions with
a request in flight and drops idle ones after a TTL, so a session waiting on
a tool call keeps its place in the prefix index. The index itself is a
block-hash chain over finished prompts: the longest block-aligned prefix a
new prompt shares with any finished one is the prediction, and the engine's
delivered reuse (its checkpoint mount) is recorded against it, so cache
eviction losses show up as predicted > delivered.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import threading
import time
from collections import OrderedDict

# Agent session headers, in priority order (llm-d agent-identity's list, plus
# the x-llm-d-session-id convention any client can send deliberately).
SESSION_HEADERS = ("x-claude-code-session-id", "x-session-affinity", "x-opencode-session-id",
                   "x-opencode-session", "x-hermes-session-id", "x-llm-d-session-id",
                   "session-id", "session_id")
MAX_IDENTITY_CHARS = 256


def _valid(value) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or len(value) > MAX_IDENTITY_CHARS or any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        return None
    return value


def resolve_identity(headers, prompt_cache_key=None, extra_headers=()):
    """(session_id, source) from the first matching header, else the prompt_cache_key, else (None, None).

    `headers` is anything with .get (an HTTPMessage, a dict). Values over 256
    chars or with control characters are refused, like llm-d's identity cap:
    an identity is a routing key, not a place to park payloads."""
    lowered = {}
    if headers is not None:
        try:
            items = headers.items()
        except AttributeError:
            items = ()
        for k, v in items:
            lowered[str(k).lower()] = v
    for name in tuple(extra_headers) + SESSION_HEADERS:
        value = _valid(lowered.get(str(name).lower()))
        if value is not None:
            return value, str(name).lower()
        if headers is not None and not lowered:      # a mapping without .items(): fall back to .get
            try:
                value = _valid(headers.get(name))
            except Exception:                        # noqa: BLE001 - a header store that refuses reads as absent
                value = None
            if value is not None:
                return value, str(name).lower()
    value = _valid(prompt_cache_key)
    return (value, "prompt_cache_key") if value is not None else (None, None)


_FNV_OFFSET = 14695981039346656037
_FNV_PRIME = 1099511628211
_MASK64 = (1 << 64) - 1


def token_hash(ids) -> int:
    """Word-wise FNV-1a over token ids - the same hash the engines compute over a checkpoint's tokens
    (strata/program/conv_cache.hpp token_hash), so a hash this side sends in `keep=` matches the
    checkpoint it names there."""
    h = _FNV_OFFSET
    for t in ids:
        h = ((h ^ (int(t) & 0xFFFFFFFF)) * _FNV_PRIME) & _MASK64
    return h


def _prefix_hashes(ids, lengths) -> list[int]:
    """token_hash of ids[:n] for each n in lengths, in one pass (the lengths a checkpoint can sit at:
    the generation seam, the prompt's last token, the prompt's end)."""
    want = sorted(set(lengths))
    out, h = [], _FNV_OFFSET
    for i, t in enumerate(ids, 1):
        h = ((h ^ (int(t) & 0xFFFFFFFF)) * _FNV_PRIME) & _MASK64
        if want and i == want[0]:
            out.append(h)
            want.pop(0)
    return out


def short_id(session_id) -> str | None:
    """A stable short tag for a session (the Monitor's row): enough to follow one conversation, no raw id."""
    return hashlib.sha256(session_id.encode()).hexdigest()[:12] if session_id else None


# ------------------------------------------------------------------------------------------------ prefix index

def _chain(ids, block_tokens: int) -> list[str]:
    """Chained block hashes of a prompt: hash[i] covers blocks[0..i], so a hit at i proves the whole
    prefix matches, which is exactly the property a checkpoint mount needs."""
    out, prev = [], b""
    for at in range(0, len(ids) - block_tokens + 1, block_tokens):
        prev = hashlib.blake2b(prev + struct.pack(f"<{block_tokens}i", *ids[at:at + block_tokens]),
                               digest_size=8).digest()
        out.append(prev.hex())
    return out


_RAM_MEMO = [0.0, None]          # (when, available MB): the guard checks per request, the OS call is cheap
                                 # but a 1 s memo keeps a burst of requests from re-asking constantly


def available_ram_mb(force: bool = False) -> int | None:
    """Free physical RAM in MB: Windows GlobalMemoryStatusEx via ctypes (no psutil dependency), /proc/meminfo
    elsewhere.  None when the OS will not say.  Memoized for a second unless `force`."""
    now = time.monotonic()
    if not force and _RAM_MEMO[1] is not None and now - _RAM_MEMO[0] < 1.0:
        return _RAM_MEMO[1]
    value = None
    try:
        if os.name == "nt":
            class _MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _MS()
            m.dwLength = ctypes.sizeof(m)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                value = int(m.ullAvailPhys // (1024 * 1024))
        else:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        value = int(line.split()[1]) // 1024
                        break
    except Exception:
        value = None
    _RAM_MEMO[0], _RAM_MEMO[1] = now, value
    return value


class SessionLedger:
    """Bounded per-session accounting plus the finished-prompt block index behind reuse prediction.

    begin() runs when a request gets its turn (prediction taken, in-flight up);
    finish() runs when its DONE is counted (delivered reuse recorded against
    the prediction, blocks indexed). A request that dies before DONE counts
    neither way - its prompt may never have become resident. Sessions with a
    request in flight are never evicted; idle ones fall after ttl_s, which is
    what keeps a tool-paused agent's index entries (and, engine-side, the
    checkpoints they describe) from being swept under newer traffic.
    """

    def __init__(self, ttl_s: float = 3600.0, max_sessions: int = 4096,
                 block_tokens: int = 256, max_blocks: int = 262144, clock=time.monotonic):
        self.ttl_s, self.max_sessions = float(ttl_s), max(16, int(max_sessions))
        self.block_tokens, self.max_blocks = max(16, int(block_tokens)), max(1024, int(max_blocks))
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, dict] = OrderedDict()
        self._index: OrderedDict[str, str | None] = OrderedDict()   # chain hash -> owning session (None: anonymous)
        self._finished = self._prompt_tokens = 0
        self._predicted = self._delivered = 0

    # -- lifecycle ------------------------------------------------------------------

    def begin(self, identity, ids) -> int:
        """Prediction for this prompt (longest indexed block prefix, in tokens); marks the session in flight."""
        predicted = self._predict(ids or ())
        sid = identity[0] if identity else None
        if sid:
            now = self._clock()
            with self._lock:
                self._sweep(now)
                s = self._sessions.get(sid)
                if s is None:
                    s = {"source": identity[1] if len(identity) > 1 else None, "first_seen": now,
                         "turns": 0, "in_flight": 0, "completed": 0, "prompt_tokens": 0,
                         "output_tokens": 0, "reused_tokens": 0, "last_prompt_tokens": 0,
                         "keep_hashes": [], "last_seen": now, "_blocks": []}
                    self._sessions[sid] = s
                s["turns"] += 1
                s["in_flight"] += 1
                s["last_seen"] = now
                self._sessions.move_to_end(sid)
        return predicted

    def finish(self, identity, ids, reused, output_tokens, ok: bool, predicted: int, open_tokens: int = 0) -> None:
        """Record a counted request's end. ok (the engine answered) indexes its blocks and scores the
        prediction; a death before DONE only releases the in-flight mark."""
        sid = identity[0] if identity else None
        now = self._clock()
        with self._lock:
            s = self._sessions.get(sid) if sid else None
            if s is not None:
                s["in_flight"] = max(0, s["in_flight"] - 1)
                s["last_seen"] = now
                self._sessions.move_to_end(sid)
                if ok:
                    s["completed"] += 1
                    s["prompt_tokens"] += len(ids or ())
                    s["output_tokens"] += int(output_tokens or 0)
                    s["reused_tokens"] += int(reused or 0)
                    s["last_prompt_tokens"] = len(ids or ())
                    # the checkpoint positions the next turn mounts through (seam / last token / end):
                    # their hashes are what keep= sends so eviction spares them while this session pauses
                    try:
                        seam = len(ids or ()) - int(open_tokens or 0)
                    except (TypeError, ValueError):
                        seam = len(ids or ())
                    s["keep_hashes"] = _prefix_hashes(list(ids or ()),
                                                      [n for n in (seam, len(ids or ()) - 1, len(ids or ()))
                                                       if 0 < n <= len(ids or ())])
            if not ok:
                return
            self._finished += 1
            self._prompt_tokens += len(ids or ())
            self._predicted += int(predicted or 0)
            self._delivered += int(reused or 0)
            blocks = _chain(list(ids or ()), self.block_tokens)
            old = s.pop("_blocks", []) if s is not None else []
            if sid:      # this session's new chain replaces its old one (a rewritten history diverges)
                keep = set(blocks)
                for h in old:
                    if h not in keep and self._index.get(h) == sid:
                        del self._index[h]
                if s is not None:
                    s["_blocks"] = blocks
            for h in blocks:
                self._index[h] = sid
                self._index.move_to_end(h)
            while len(self._index) > self.max_blocks:   # the oldest chains fall first (FIFO over insertions)
                self._index.popitem(last=False)

    def _predict(self, ids) -> int:
        if not ids or len(ids) < self.block_tokens:
            return 0
        matched = 0
        with self._lock:
            for h in _chain(list(ids), self.block_tokens):
                if h not in self._index:
                    break
                matched += self.block_tokens
        return min(matched, len(ids))

    def _drop(self, sid: str) -> None:
        s = self._sessions.pop(sid, None)
        if s:
            for h in s.get("_blocks") or ():
                if self._index.get(h) == sid:
                    del self._index[h]

    def evict_oldest_idle(self, count: int = 1, exclude_sid=None) -> int:
        """Drop up to `count` least-recently-seen idle sessions (never one in flight, never `exclude_sid`);
        returns how many fell.  The RAM guard's lever: a paused agent's index entries go before the OS swaps."""
        dropped = 0
        with self._lock:
            for sid in list(self._sessions):
                if dropped >= count:
                    break
                if sid == exclude_sid or self._sessions[sid]["in_flight"]:
                    continue
                self._drop(sid)
                dropped += 1
        return dropped

    def _estimated_bytes(self) -> int:
        """Rough RAM the index itself holds (block-hash strings and per-session figures): the unit the
        checkpoint-metadata cap is enforced in.  The engine-side KV/expert caches are budgeted separately
        (the config's engine arguments); this is only the server's own bookkeeping."""
        n = len(self._index) * 96
        for s in self._sessions.values():
            n += 512 + len(s.get("_blocks") or ()) * 80 + len(s.get("keep_hashes") or ()) * 96
        return n

    def enforce_ram_cap(self, max_bytes: int) -> int:
        """Drop oldest idle sessions until the index estimate fits `max_bytes` (0 = no cap); in-flight
        sessions are never dropped.  Returns how many fell."""
        if not max_bytes or max_bytes < 0:
            return 0
        dropped = 0
        with self._lock:
            while self._estimated_bytes() > max_bytes:
                victim = next((sid for sid, s in self._sessions.items() if not s["in_flight"]), None)
                if victim is None:
                    break
                self._drop(victim)
                dropped += 1
        return dropped

    def _sweep(self, now: float) -> None:
        if self.ttl_s > 0:
            for sid, s in list(self._sessions.items()):
                if not s["in_flight"] and now - s["last_seen"] > self.ttl_s:
                    self._drop(sid)
        while len(self._sessions) > self.max_sessions:
            victim = next((sid for sid, s in self._sessions.items() if not s["in_flight"]), None)
            if victim is None:      # everything is in flight: exceed the bound rather than drop live work
                break
            self._drop(victim)

    # -- reporting --------------------------------------------------------------------

    def session(self, identity) -> dict | None:
        """One session's figures (no block list); None when untracked."""
        sid = identity[0] if identity else None
        with self._lock:
            s = self._sessions.get(sid) if sid else None
            return {k: v for k, v in s.items() if not k.startswith("_")} if s else None

    def keep_hashes(self, exclude_sid=None, limit_sessions: int = 8, limit: int = 24) -> list[int]:
        """Checkpoint hashes of the most recently seen sessions (their last turn's seam/last/end),
        for the GEN line's keep=: eviction spares these while their sessions pause (a tool call).
        The request's own session is excluded - its mount already happened - and the list is capped:
        protection is a hint with a budget, not a pin for the whole cache."""
        out, seen = [], 0
        with self._lock:
            for sid, s in reversed(list(self._sessions.items())):
                if sid == exclude_sid or not s.get("keep_hashes"):
                    continue
                seen += 1
                for h in s["keep_hashes"]:
                    if h not in out:
                        out.append(h)
                if seen >= limit_sessions or len(out) >= limit:
                    break
        return out[:limit]

    def stats(self) -> dict:
        """Aggregate counters for /metrics and Prometheus (no per-session ids: unbounded label values)."""
        with self._lock:
            return {"sessions": len(self._sessions),
                    "in_flight": sum(s["in_flight"] for s in self._sessions.values()),
                    "turns": sum(s["turns"] for s in self._sessions.values()),
                    "finished": self._finished, "prompt_tokens": self._prompt_tokens,
                    "predicted_reused_tokens": self._predicted,
                    "delivered_reused_tokens": self._delivered,
                    "prefix_blocks": len(self._index)}


def ledger_from_env() -> SessionLedger:
    """The ledger the server runs: MNTQ_SESSION_TTL_S (0 = never expire by age), MNTQ_MAX_SESSIONS,
    MNTQ_PREFIX_BLOCK_TOKENS - each also read under its older STRATA_ name (a config's env arrives
    under the names the code reads, tools/mntq_names.py)."""
    def num(name, default, cast):
        raw = os.environ.get(name) or os.environ.get("STRATA_" + name[len("MNTQ_"):])
        try:
            return cast(raw or default)
        except (TypeError, ValueError):
            return cast(default)
    return SessionLedger(ttl_s=num("MNTQ_SESSION_TTL_S", 3600, float),
                         max_sessions=num("MNTQ_MAX_SESSIONS", 4096, int),
                         block_tokens=num("MNTQ_PREFIX_BLOCK_TOKENS", 256, int))


# ------------------------------------------------------------------------------------------------ classification

def outlen_bucket(sampling, thinking=None) -> str:
    """The output-length bin a request signals at arrival: LONG (reasoning), SHORT (tool call or a
    small explicit cap), else UNKNOWN - llm-d's outlen-bucket rules, on the fields this server sees.
    A cap under the LONG floor downgrades a tentative LONG to UNKNOWN: a long answer cannot happen."""
    sampling = sampling or {}
    ctk = sampling.get("chat_template_kwargs") if isinstance(sampling.get("chat_template_kwargs"), dict) else {}

    def get(key):
        return sampling.get(key, ctk.get(key))

    explicit = get("enable_thinking")
    if explicit is None and thinking is not None:
        explicit = bool(thinking)
    effort = get("reasoning_effort") or (sampling.get("reasoning") or {}).get("effort") \
        if isinstance(sampling.get("reasoning"), dict) else get("reasoning_effort")
    if explicit is None and effort:
        explicit = effort != "none"
    budget = get("thinking_budget") or get("reasoning_budget")
    max_out = 0
    for key in ("max_output_tokens", "max_completion_tokens", "max_tokens"):
        v = sampling.get(key, ctk.get(key))
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            max_out = v
            break
    tool_choice = sampling.get("tool_choice", ctk.get("tool_choice"))
    bucket = "unknown"
    if explicit is True or (isinstance(budget, (int, float)) and budget > 4000):
        bucket = "long"
    elif tool_choice in ("required", "any", "tool") or isinstance(tool_choice, dict):
        bucket = "short"
    elif sampling.get("tools") and explicit is not True and tool_choice != "none":
        bucket = "short"
    elif sampling.get("continue_final_message"):
        bucket = "short"
    elif max_out and max_out < 500:
        bucket = "short"
    if bucket == "long" and 0 < max_out < 2000:
        bucket = "unknown"
    return bucket


def min_reuse_threshold() -> int:
    """MNTQ_MIN_REUSE_TOKENS (also STRATA_): below this many predicted available tokens a checkpoint
    mount is not worth its restore under queue pressure. 0 disables. Default 512."""
    raw = os.environ.get("MNTQ_MIN_REUSE_TOKENS") or os.environ.get("STRATA_MIN_REUSE_TOKENS")
    try:
        return max(0, int(raw)) if raw else 512
    except (TypeError, ValueError):
        return 512


def min_reuse_tokens(predicted: int, queue_waiting: bool, threshold: int | None = None) -> int:
    """The minreuse= value for one request (llm-d selective-kv's threshold form): the threshold when
    the best available mount is shorter than it and other requests are queued behind this one - the
    restore's copy then blocks work that could start reading - else 0 (mount whatever exists; a live
    continuation is exempt engine-side either way)."""
    th = min_reuse_threshold() if threshold is None else int(threshold)
    if th <= 0 or not queue_waiting:
        return 0
    return th if 0 < int(predicted or 0) < th else 0


TIER_PRIORITY = {"priority": 10, "flex": -10}


def tier_priority(service_tier) -> int:
    """A Responses service_tier as a background-job priority: priority work jumps the queue, flex
    work is sheddable background. auto/default (and anything unrecognized, which validation rejects
    upstream) stay neutral - the FIFO order stands."""
    return TIER_PRIORITY.get(service_tier if isinstance(service_tier, str) else "", 0)
