"""End-to-end harness protocol tests: the exact payload shapes OpenCode/Pi send, driven through the real
OpenAI/Anthropic stream builders with a scripted engine - streamed tool_calls deltas, include_usage,
reasoning separation, a multi-turn tool-result loop, tool-order cache stability, unknown-field tolerance and
mid-stream cancellation.  No GPU, no network.

    python -m unittest tests.test_harness_e2e -v     (from the repo root)
"""
import json
import os
import sys
import threading
import types
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import sessioncache
from serve.frontend import Event, ToolCall, anthropic_to_messages, openai_to_messages
from serve.server import (
    Service,
    anthropic_collect,
    anthropic_events,
    anti_loop_plan,
    check_request_sampling,
    clamp_engine_threads,
    fold_pp_reuse,
    harness_anti_loop_setting,
    max_cache_ram_mb_setting,
    max_probe_loops_setting,
    openai_chunks,
    openai_collect,
    ram_reserve_mb_setting,
    request_timings,
    think_budget_plan,
    tool_continuation,
)

TOOLS_REQ = [{"type": "function", "function": {"name": "bash", "description": "Run a shell command",
                                               "parameters": {"type": "object",
                                                              "properties": {"command": {"type": "string"}},
                                                              "required": ["command"]}}},
             {"type": "function", "function": {"name": "read", "description": "Read a file",
                                               "parameters": {"type": "object",
                                                              "properties": {"path": {"type": "string"}}}}}]
DONE = {"finish": "stop", "completion_tokens": 42, "prompt_tokens": 100, "reused": 80, "reasoning_tokens": 7}


def scripted(events, done=DONE):
    def run(*args):
        yield "ping", None
        for ev in events:
            yield "event", ev
        yield "done", dict(done)
    return run


def tool_events():
    call = ToolCall(name="bash", arguments={"command": "echo ok"})
    return call, [Event("reasoning", "plan the fix"),
                  Event("tool_start", call=call),
                  Event("tool_args", '{"command": "echo ok"}', call=call),
                  Event("tool_call", call=call)]


def fake_svc(run):
    return types.SimpleNamespace(model="qwen35moe", run=run)


class OpenAIStreamE2ETest(unittest.TestCase):
    def chunks(self, req_extra=None, events=None, done=DONE):
        call, default_events = tool_events()
        req = {"model": "qwen35moe", "stream": True, "tools": TOOLS_REQ, **(req_extra or {})}
        out = [c for c in openai_chunks(fake_svc(scripted(events or default_events, done)), req, [1, 2, 3],
                                        True, None, 512, threading.Event()) if c]
        return call, out

    def test_streamed_tool_call_deltas_follow_the_spec(self):
        call, chunks = self.chunks({"stream_options": {"include_usage": True}})
        self.assertEqual(chunks[0]["choices"][0]["delta"].get("role"), "assistant")
        deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
        # reasoning is separated and never leaks tags into content
        reasoning = [d for d in deltas if d.get("reasoning_content")]
        self.assertEqual(reasoning[0]["content"], "")
        self.assertEqual("".join(d["reasoning_content"] for d in reasoning), "plan the fix")
        self.assertFalse(any("<think>" in (d.get("content") or "") for d in deltas))
        # tool call: name first (arguments ""), then argument pieces, one index, stable id
        tool_deltas = [d["tool_calls"][0] for d in deltas if "tool_calls" in d]
        self.assertEqual(tool_deltas[0]["index"], 0)
        self.assertEqual(tool_deltas[0]["id"], call.id)
        self.assertEqual(tool_deltas[0]["type"], "function")
        self.assertEqual(tool_deltas[0]["function"]["name"], "bash")
        self.assertEqual(tool_deltas[0]["function"]["arguments"], "")
        args = "".join(d["function"].get("arguments", "") for d in tool_deltas[1:])
        self.assertEqual(json.loads(args), {"command": "echo ok"})
        self.assertTrue(all(d["index"] == 0 for d in tool_deltas))
        # finish chunk, then the usage-only chunk include_usage asks for
        finish = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
        self.assertEqual(finish[-1]["choices"][0]["finish_reason"], "tool_calls")
        usage_chunk = chunks[-1]
        self.assertEqual(usage_chunk["choices"], [])
        self.assertEqual(usage_chunk["usage"]["prompt_tokens"], 100)
        self.assertEqual(usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"], 80)
        self.assertEqual(usage_chunk["usage"]["completion_tokens_details"]["reasoning_tokens"], 7)

    def test_non_streaming_collect_reassembles_the_call(self):
        _, chunks = self.chunks()
        msg = openai_collect(chunks)["choices"][0]["message"]
        self.assertEqual(msg["content"], "")
        self.assertEqual(msg["reasoning_content"], "plan the fix")
        self.assertEqual(len(msg["tool_calls"]), 1)
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "bash")
        self.assertEqual(json.loads(fn["arguments"]), {"command": "echo ok"})
        self.assertNotIn("<think>", json.dumps(msg))

    def test_mid_stream_cancel_ends_cleanly(self):
        cancel = threading.Event()
        observed = []

        def run(*args):
            yield "event", Event("reasoning", "thinking aloud")
            observed.append(cancel.is_set())
            yield "done", {"finish": "cancel" if cancel.is_set() else "stop",
                           "completion_tokens": 1, "prompt_tokens": 3}

        req = {"model": "qwen35moe", "stream": True}
        it = iter(c for c in openai_chunks(fake_svc(run), req, [1, 2, 3], True, None, 64, cancel) if c)
        next(it)                                    # role chunk
        next(it)                                    # reasoning chunk
        cancel.set()
        rest = list(it)                             # the generator sees the cancel and ends the stream
        self.assertEqual(observed, [True])
        self.assertEqual(rest[-1]["choices"][0]["finish_reason"], "stop")   # {"cancel": "stop"} mapping
        self.assertIn("usage", rest[-1])


class AnthropicStreamE2ETest(unittest.TestCase):
    def test_event_sequence_and_collect(self):
        call, events = tool_events()
        req = {"model": "qwen35moe", "max_tokens": 512}
        out = [e for e in anthropic_events(fake_svc(scripted(events, {"finish": "stop", "completion_tokens": 9,
                                                                     "reused": 2})), req, [1, 2, 3], True, None,
                                           512, threading.Event()) if e]
        names = [n for n, _ in out]
        self.assertEqual(names[0], "message_start")
        self.assertIn("content_block_start", names)
        self.assertIn("message_delta", names)
        self.assertEqual(names[-1], "message_stop")
        deltas = [e for n, e in out if n == "content_block_delta"]
        self.assertTrue(any(d["delta"]["type"] == "thinking_delta" for d in deltas))
        self.assertTrue(any(d["delta"]["type"] == "input_json_delta" for d in deltas))
        self.assertTrue(any(d["delta"]["type"] == "signature_delta" for d in deltas))
        stop = [e for n, e in out if n == "message_delta"][-1]
        self.assertEqual(stop["delta"]["stop_reason"], "tool_use")
        self.assertEqual(stop["usage"]["cache_read_input_tokens"], 2)
        msg = anthropic_collect(iter(out))
        kinds = [b["type"] for b in msg["content"]]
        self.assertEqual(kinds, ["thinking", "tool_use"])
        self.assertEqual(msg["content"][0]["thinking"], "plan the fix")
        self.assertEqual(msg["content"][1]["name"], "bash")
        self.assertEqual(msg["content"][1]["input"], {"command": "echo ok"})
        self.assertNotIn("<think>", json.dumps(msg))


class HarnessLoopE2ETest(unittest.TestCase):
    """The rhythm every harness runs: call a tool, send the result back as the next request."""

    def test_tool_result_round_trip(self):
        _, chunks = OpenAIStreamE2ETest().chunks()
        msg = openai_collect(chunks)["choices"][0]["message"]
        req = {"messages": [{"role": "user", "content": "run echo ok"},
                            {"role": "assistant", "content": "", "tool_calls": msg["tool_calls"]},
                            {"role": "tool", "tool_call_id": msg["tool_calls"][0]["id"], "content": "ok\n"}],
               "tools": TOOLS_REQ}
        messages, tools, _ = openai_to_messages(req)
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertTrue(tool_continuation(messages))
        self.assertTrue(think_budget_plan(8192, 16384, tools, {"_api": "openai"}, True)[2])   # harness
        # prepare() gives the follow-up the step budget, not a fresh task budget
        svc, kwargs = self._svc()
        svc.prepare(messages, tools, kwargs, 8192, api="openai")
        self.assertEqual(kwargs.get("_think_req"), 1024)

    def test_rewound_history_is_a_fresh_task(self):
        # the harness rewound to the user turn (retry/edit): no tool result at the tail, full task budget
        messages, _, _ = openai_to_messages({"messages": [{"role": "user", "content": "run echo ok"}],
                                             "tools": TOOLS_REQ})
        self.assertFalse(tool_continuation(messages))

    def _svc(self):
        svc = object.__new__(Service)
        svc.loop_guard = False
        svc.force_tool_choice = None
        svc.default_effort = None
        svc.fit_max_tokens = False
        svc.vision = None
        svc.embeddings = types.SimpleNamespace(path=None)
        svc.engine = types.SimpleNamespace(max_context=32768)
        svc.think_end_id = 99

        class Tpl:
            source = "<tool_call>\n<function="
            deepseek = False
            minimax = False

            def render(self, messages, tools=None, add_generation_prompt=True, **kw):
                return "".join(f"<|{m['role']}|>{m.get('content')}" for m in messages) + "<|assistant|>"

        svc.template = Tpl()
        svc.tok = types.SimpleNamespace(encode=lambda s, parse_special=True: [ord(c) for c in s])
        svc.render_ids = lambda messages, tools, kwargs, suffix="": [1, 2, 3]
        svc.generation_open = lambda ids, m, t, k: 0
        return svc, {}


class CacheReportingTest(unittest.TestCase):
    def test_pp_reuse_folds_into_cached_tokens(self):
        # the DONE line's reused field can be 0/absent while the PP progress lines report the true mount;
        # timings (and with them usage.cached_tokens and the Anthropic cache_read count) must see the mount
        last = fold_pp_reuse({"reused": 0, "prompt_ms": 10.0, "decode_ms": 5.0, "generated": 48},
                             (0, 2761, 2700, 10.0), 2761)
        self.assertEqual(last["reused"], 2700)
        t = request_timings(2761, 48, last)
        self.assertEqual(t["cache_n"], 2700)
        self.assertEqual(t["prompt_n"], 61)
        # a DONE figure already larger wins; no DONE (empty last) is untouched
        self.assertEqual(fold_pp_reuse({"reused": 2000}, (0, 2761, 900, 1.0), 2761)["reused"], 2000)
        self.assertEqual(fold_pp_reuse({}, (0, 2761, 900, 1.0), 2761), {})


class ToleranceAndStabilityTest(unittest.TestCase):
    def test_unknown_fields_never_400(self):
        check_request_sampling({"metadata": {"user_id": "u1"}, "store": True, "service_tier": "priority",
                                "prompt_cache_key": "k1", "extra_body": {"x": 1}, "future_field": [1, 2],
                                "temperature": 0.7, "max_tokens": 64, "thinking": {"type": "enabled"}})
        req = {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS_REQ,
               "metadata": {"trace": "t"}, "store": False, "extra_body": {"foo": "bar"},
               "tool_choice": "auto", "parallel_tool_calls": True, "t": 1}
        messages, tools, _ = openai_to_messages(req)
        self.assertEqual(messages[-1]["content"], "hi")
        self.assertEqual(len(tools), 2)
        req2 = {"messages": [{"role": "user", "content": "hi"}], "metadata": {"a": 1}, "store": True}
        anthropic_to_messages(req2)                 # must not raise

    def test_tool_order_is_stable_across_turns(self):
        # identical tool sets in different registration orders must render the same prefix (cache hits)
        def tools_in(order):
            return [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in order]
        names = ["e2e_alpha", "e2e_beta", "e2e_gamma"]
        _, t1, _ = openai_to_messages({"messages": [{"role": "user", "content": "x"}], "tools": tools_in(names)})
        _, t2, _ = openai_to_messages({"messages": [{"role": "user", "content": "x"}],
                                       "tools": tools_in(names[::-1])})
        self.assertEqual([t["name"] for t in t1], [t["name"] for t in t2])


class AntiLoopE2ETest(unittest.TestCase):
    """The anti-loop guard: consecutive probe-only turns get a tail nudge, then a forced edit/write opening;
    normal edit-early workflows and a disabled guard are untouched."""

    TOOLS = [{"name": "bash", "parameters": {}}, {"name": "read", "parameters": {}},
             {"name": "edit", "parameters": {}}, {"name": "write", "parameters": {}}]

    def hist(self, probes):
        msgs = [{"role": "user", "content": "fix the rotation bug"}]
        for name, args in probes:
            msgs.append({"role": "assistant", "content": "",
                         "tool_calls": [{"function": {"name": name, "arguments": args}}]})
            msgs.append({"role": "tool", "tool_call_id": "t", "content": "ok"})
        return msgs

    def svc(self):
        svc = object.__new__(Service)
        svc.loop_guard = False
        svc.force_tool_choice = None
        svc.default_effort = None
        svc.fit_max_tokens = False
        svc.vision = None
        svc.embeddings = types.SimpleNamespace(path=None)
        svc.engine = types.SimpleNamespace(max_context=32768)
        svc.think_end_id = 99
        seen = {}

        class Tpl:
            source = "<tool_call>\n<function="
            deepseek = False
            minimax = False

            def render(self, messages, tools=None, add_generation_prompt=True, **kw):
                return "".join(f"<|{m['role']}|>{m.get('content')}" for m in messages) + "<|assistant|>"

        svc.template = Tpl()
        svc.tok = types.SimpleNamespace(encode=lambda s, parse_special=True: [ord(c) for c in s])

        def render_ids(messages, tools, kwargs, suffix=""):
            seen["messages"] = list(messages)
            seen["kwargs"] = dict(kwargs)
            return [1, 2, 3]

        svc.render_ids = render_ids
        svc.generation_open = lambda ids, m, t, k: 0
        return svc, seen

    def test_four_probes_force_edit_prefill(self):
        hist = self.hist([("bash", {"command": "ls"}), ("read", {"path": "a.html"}),
                          ("bash", {"command": "grep -n L a.html"}), ("execute", {"command": "node t.js"})])
        self.assertEqual(anti_loop_plan(hist, self.TOOLS, 3), ("force", "edit", 4))
        svc, seen = self.svc()
        kwargs = {}
        svc.prepare(hist, self.TOOLS, kwargs, 8192, api="openai")
        self.assertEqual(kwargs.get("_prefill"), "</think>\n\n<tool_call>\n<function=edit>\n")
        self.assertEqual(seen["messages"], hist)          # no note appended: the prefix is rebuilt as sent

    def test_three_probes_nudge_appended_at_tail_only(self):
        hist = self.hist([("bash", {"command": "ls"}), ("read", {"path": "a.html"}),
                          ("bash", {"command": "grep -n L a.html"})])
        svc, seen = self.svc()
        kwargs = {}
        svc.prepare(hist, self.TOOLS, kwargs, 8192, api="openai")
        self.assertEqual(kwargs.get("_prefill"), "")
        self.assertEqual(seen["messages"][:-1], hist)     # every earlier message untouched (cache prefix intact)
        last = seen["messages"][-1]
        self.assertEqual(last["role"], "user")
        self.assertIn("[Mantiq Harness Guard]", last["content"])
        self.assertIn("Stop running execute/bash probes", last["content"])

    def test_repeated_identical_probe_nudges_one_earlier(self):
        hist = self.hist([("bash", {"command": "node probe.js"}), ("bash", {"command": "node probe.js"})])
        plan = anti_loop_plan(hist, self.TOOLS, 3)
        self.assertEqual(plan[0], "nudge")
        self.assertEqual(plan[2], 2)

    def test_normal_edit_within_two_turns_untouched(self):
        hist = self.hist([("read", {"path": "tetris.html"})])
        hist.append({"role": "assistant", "content": "",
                     "tool_calls": [{"function": {"name": "edit", "arguments": {"path": "tetris.html"}}}]})
        hist.append({"role": "tool", "tool_call_id": "t", "content": "done"})
        self.assertIsNone(anti_loop_plan(hist, self.TOOLS, 3))
        svc, seen = self.svc()
        kwargs = {}
        svc.prepare(hist, self.TOOLS, kwargs, 8192, api="openai")
        self.assertEqual(seen["messages"], hist)
        self.assertEqual(kwargs.get("_prefill"), "")

    def test_compaction_anchor_nudge(self):
        hist = [{"role": "user", "content": "## Work State\n### Completed\n- read tetris.html\n"
                                           "## Next Steps\n- fix the L rotation"},
                {"role": "assistant", "content": "",
                 "tool_calls": [{"function": {"name": "bash", "arguments": {"command": "node probe.js"}}}]},
                {"role": "tool", "tool_call_id": "t", "content": "ok"}]
        plan = anti_loop_plan(hist, self.TOOLS, 3)
        self.assertEqual(plan[0], "nudge")
        self.assertIn("compacted summary", plan[1])
        svc, seen = self.svc()
        svc.prepare(hist, self.TOOLS, {}, 8192, api="openai")
        self.assertIn("compacted summary", seen["messages"][-1]["content"])

    def test_disabled_guard_never_steers(self):
        hist = self.hist([("bash", {"command": f"probe {i}"}) for i in range(5)])
        svc, seen = self.svc()
        svc.harness_anti_loop = False
        kwargs = {}
        svc.prepare(hist, self.TOOLS, kwargs, 8192, api="openai")
        self.assertEqual(seen["messages"], hist)
        self.assertEqual(kwargs.get("_prefill"), "")

    def test_settings(self):
        self.assertTrue(harness_anti_loop_setting({}, {}))
        self.assertFalse(harness_anti_loop_setting({}, {"MNTQ_HARNESS_ANTI_LOOP": "0"}))
        self.assertFalse(harness_anti_loop_setting({"harness_anti_loop": False}, {}))
        self.assertEqual(max_probe_loops_setting({}, {}), 3)
        self.assertEqual(max_probe_loops_setting({}, {"MNTQ_MAX_PROBE_LOOPS": "5"}), 5)
        self.assertEqual(max_probe_loops_setting({}, {"MNTQ_MAX_PROBE_LOOPS": "99"}), 20)
        self.assertEqual(max_probe_loops_setting({}, {"MNTQ_MAX_PROBE_LOOPS": "abc"}), 3)
        self.assertEqual(max_probe_loops_setting({"max_probe_loops": 2}, {}), 2)


class MemoryGuardTest(unittest.TestCase):
    def test_settings(self):
        self.assertEqual(ram_reserve_mb_setting({}, {"MNTQ_RAM_RESERVE_MB": "2048"}), 2048)
        self.assertEqual(ram_reserve_mb_setting({"ram_reserve_mb": 1024}, {}), 1024)
        self.assertEqual(ram_reserve_mb_setting({}, {"MNTQ_RAM_RESERVE_MB": "junk"}), 4096 if __import__("os").name == "nt" else 0)
        self.assertIsNone(max_cache_ram_mb_setting({}, {}))                  # unset: main resolves the auto value
        self.assertEqual(max_cache_ram_mb_setting({}, {"MNTQ_MAX_CACHE_RAM_MB": "512"}), 512)
        self.assertEqual(max_cache_ram_mb_setting({"max_cache_ram_mb": 0}, {}), 0)

    def test_thread_clamp_keeps_two_cores_for_the_os(self):
        import os
        if os.name != "nt":
            self.skipTest("Windows guard")
        cap = max(1, os.cpu_count() - 2)
        self.assertEqual(clamp_engine_threads(["-t", "999", "--threads", "2"]), ["-t", str(cap), "--threads", "2"])
        self.assertEqual(clamp_engine_threads(["-c", "32768"]), ["-c", "32768"])   # untouched otherwise

    def test_low_ram_evicts_paused_sessions_not_the_active_one(self):
        from unittest.mock import patch
        led = sessioncache.SessionLedger(ttl_s=0, block_tokens=16)
        ids = list(range(64))
        for sid in ("old1", "old2"):
            led.begin((sid, "session-id"), ids)
            led.finish((sid, "session-id"), ids, reused=0, output_tokens=1, ok=True, predicted=0)
        led.begin(("active", "session-id"), ids)               # in flight: the guard must not touch it
        svc = object.__new__(Service)
        svc.ram_reserve_mb = 4096
        svc.max_cache_ram_mb = 0
        free = [512, 8192]                                      # below reserve, then recovered after eviction
        with patch.object(sessioncache, "available_ram_mb",
                          side_effect=lambda force=False: free.pop(0) if free else 8192):
            dropped = svc._memory_guard(led, exclude_sid="active")
        self.assertEqual(dropped, 2)
        self.assertIsNone(led.session(("old1", "session-id")))
        self.assertIsNotNone(led.session(("active", "session-id")))

    def test_reserve_met_means_no_eviction(self):
        from unittest.mock import patch
        led = sessioncache.SessionLedger(ttl_s=0, block_tokens=16)
        ids = list(range(64))
        led.begin(("s1", "session-id"), ids)
        led.finish(("s1", "session-id"), ids, reused=0, output_tokens=1, ok=True, predicted=0)
        svc = object.__new__(Service)
        svc.ram_reserve_mb = 4096
        svc.max_cache_ram_mb = 0
        with patch.object(sessioncache, "available_ram_mb", return_value=16384):
            self.assertEqual(svc._memory_guard(led), 0)
        self.assertIsNotNone(led.session(("s1", "session-id")))


class ThreadLifecycleTest(unittest.TestCase):
    def test_stream_threads_return_to_baseline_after_aborts(self):
        # 10 streamed turns (5 run to completion, 5 aborted mid-stream; the abort path mirrors a harness
        # disconnect: cancel set + generator closed) - no consumer thread may survive the batch.
        import gc
        import time

        def slow_run(*args):
            for i in range(60):
                yield "event", Event("content", f"tok{i} ")
                time.sleep(0.005)
            yield "done", {"finish": "stop", "completion_tokens": 60, "prompt_tokens": 3}

        def consume(abort_after):
            cancel = threading.Event()
            it = openai_chunks(fake_svc(slow_run), {"model": "qwen35moe"}, [1, 2, 3], False, None, 999, cancel)
            n = 0
            try:
                for c in it:
                    if c is None:
                        continue
                    n += 1
                    if abort_after and n >= abort_after:
                        cancel.set()
                        it.close()
                        break
            except (StopIteration, GeneratorExit, ValueError):
                pass
            return n

        consume(None)                                   # warm-up: settle lazy state before the baseline
        gc.collect()
        baseline = threading.active_count()
        threads = [threading.Thread(target=consume, args=(None if i < 5 else 3,), daemon=True) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        self.assertTrue(all(not t.is_alive() for t in threads))
        deadline = time.time() + 1.0
        while time.time() < deadline and threading.active_count() > baseline:
            time.sleep(0.02)
        self.assertLessEqual(threading.active_count(), baseline)


class RepeatGuardTest(unittest.TestCase):
    """_RepeatGuard: a first content block that verbatim repeats the reasoning just sent (the resumed
    model restating its plan after a budget close) is suppressed; divergent content passes unchanged."""

    def test_full_repeat_suppressed_then_real_content_flows(self):
        from serve.server import _RepeatGuard
        g = _RepeatGuard()
        self.assertEqual([e.text for e in g.feed([Event("reasoning", "Plan A. Plan B.")])],
                         ["Plan A. Plan B."])
        self.assertEqual(g.feed([Event("content", "Plan A. ")]), [])          # held: still a prefix
        self.assertEqual(g.feed([Event("content", "Plan B.")]), [])           # full match: dropped, disarmed
        self.assertEqual([(e.kind, e.text) for e in g.feed([Event("content", "Done.")])],
                         [("content", "Done.")])

    def test_repeat_with_excess_keeps_only_excess(self):
        from serve.server import _RepeatGuard
        g = _RepeatGuard()
        g.feed([Event("reasoning", "Plan A. Plan B.")])
        out = g.feed([Event("content", "Plan A. Plan B.Done")])
        self.assertEqual([(e.kind, e.text) for e in out], [("content", "Done")])

    def test_divergent_content_passes_unchanged(self):
        from serve.server import _RepeatGuard
        g = _RepeatGuard()
        g.feed([Event("reasoning", "Plan A.")])
        out = g.feed([Event("content", "Other.")])
        self.assertEqual([(e.kind, e.text) for e in out], [("content", "Other.")])

    def test_tool_call_after_held_repeat_drops_prefix(self):
        from serve.server import _RepeatGuard
        g = _RepeatGuard()
        call = ToolCall(name="bash", arguments={"command": "echo ok"})
        g.feed([Event("reasoning", "Plan A. Plan B.")])
        self.assertEqual(g.feed([Event("content", "Plan A. ")]), [])
        out = g.feed([Event("tool_start", call=call)])
        self.assertEqual([e.kind for e in out], ["tool_start"])

    def test_flush_drops_unfinished_repeat(self):
        from serve.server import _RepeatGuard
        g = _RepeatGuard()
        g.feed([Event("reasoning", "Plan A. Plan B.")])
        g.feed([Event("content", "Plan A. ")])
        self.assertEqual(g.flush(), [])


class KvShiftLaneTest(unittest.TestCase):
    """The llama.cpp lane's KV-shift salvage (llama-server's cache_reuse): on by default (auto), off only on
    request.  The native engine's eligibility gate is C++ (hybrid/GDN never shifts); here the env is the
    operator's switch, upstream applies its own architecture guard."""

    def test_cache_reuse_default_on_and_off(self):
        from serve.server import LlamaServerEngine
        with unittest.mock.patch.dict("os.environ", {}, clear=False):
            os.environ.pop("MNTQ_KV_SHIFT", None)
            os.environ.pop("MNTQ_KV_SHIFT_MIN", None)
            self.assertEqual(LlamaServerEngine._sampling({}, 16)["cache_reuse"], 64)
            os.environ["MNTQ_KV_SHIFT_MIN"] = "128"
            self.assertEqual(LlamaServerEngine._sampling({}, 16)["cache_reuse"], 128)
            os.environ["MNTQ_KV_SHIFT"] = "off"
            self.assertNotIn("cache_reuse", LlamaServerEngine._sampling({}, 16))
            os.environ["MNTQ_KV_SHIFT"] = "junk"          # any non-off value: salvage stays on
            self.assertIn("cache_reuse", LlamaServerEngine._sampling({}, 16))


if __name__ == "__main__":
    unittest.main()
