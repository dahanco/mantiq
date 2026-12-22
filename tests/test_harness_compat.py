"""Harness compatibility: tool_choice forms for every API, the operator-side forced tool choice, and
llama.cpp-shaped streaming/usage. No GPU needed.

    python -m unittest tests.test_harness_compat -v     (from the repo root)
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser, anthropic_to_messages, openai_to_messages
from serve.responses import normalize_request
from serve.server import (
    HARNESS_OFF_THINK,
    HARNESS_STEP_DEFAULT,
    HARNESS_THINK_MAX,
    ContextOverflow,
    LlamaServerEngine,
    Service,
    force_tool_choice_setting,
    harness_request,
    harness_stable_head,
    harness_step_think,
    harness_think_cap,
    loop_guard_api_setting,
    sampling_defaults_from_config,
    sync_harness_context,
    think_budget_plan,
    tool_continuation,
)

TOOLS = [{"type": "function", "function": {"name": "read", "description": "Read a file",
                                           "parameters": {"type": "object",
                                                          "properties": {"path": {"type": "string"}}}}},
         {"type": "function", "function": {"name": "edit", "description": "Edit a file",
                                           "parameters": {"type": "object",
                                                          "properties": {"path": {"type": "string"}}}}}]


def chat_req(**kw):
    req = {"model": "qwen35moe", "messages": [{"role": "user", "content": "hi"}], "tools": TOOLS}
    req.update(kw)
    return req


class ToolChoiceChatTest(unittest.TestCase):
    def force(self, req, **kw):
        _, _, kwargs = openai_to_messages(req, **kw)
        return kwargs.get("_force_tool")

    def test_required_and_any(self):
        self.assertEqual(self.force(chat_req(tool_choice="required")), "")
        self.assertEqual(self.force(chat_req(tool_choice="any")), "")

    def test_named_nested_and_flat(self):
        self.assertEqual(self.force(chat_req(
            tool_choice={"type": "function", "function": {"name": "read"}})), "read")
        self.assertEqual(self.force(chat_req(
            tool_choice={"type": "function", "name": "edit"})), "edit")

    def test_undeclared_named_forces_nothing(self):
        self.assertIsNone(self.force(chat_req(
            tool_choice={"type": "function", "function": {"name": "exec"}})))

    def test_auto_and_none(self):
        self.assertIsNone(self.force(chat_req(tool_choice="auto")))
        self.assertIsNone(self.force(chat_req()))
        _, tools, _ = openai_to_messages(chat_req(tool_choice="none"))
        self.assertIsNone(tools)

    def test_strict_stripped_from_template_tools(self):
        # llama.cpp's oaicompat parse drops "strict" before rendering; the rendered tools block then
        # matches llama's byte for byte (measured against /apply-template: the only prompt diffs were
        # this field x11 and the effort word)
        req = chat_req()
        req["tools"] = [{"type": "function", "function": {"name": "read", "strict": False,
                     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
        _, tools, _ = openai_to_messages(req)
        self.assertNotIn("strict", tools[0])
        self.assertIn("strict", req["tools"][0]["function"])   # the client's request is not mutated

    def test_deepseek_flat_and_nameless(self):
        self.assertIsNone(self.force(chat_req(tool_choice={"type": "function"}), deepseek=True))
        got = self.force(chat_req(tool_choice={"type": "function", "name": "read"}), deepseek=True)
        self.assertTrue(got)          # a named force, not "" (any-tool) and not None (auto)


class ToolChoiceAnthropicTest(unittest.TestCase):
    def force(self, tc):
        req = {"messages": [{"role": "user", "content": "hi"}],
               "tools": [{"name": "read", "description": "", "input_schema": {}},
                         {"name": "edit", "description": "", "input_schema": {}}],
               "tool_choice": tc}
        _, _, kwargs = anthropic_to_messages(req)
        return kwargs.get("_force_tool")

    def test_forms(self):
        self.assertEqual(self.force({"type": "any"}), "")
        self.assertEqual(self.force({"type": "tool", "name": "read"}), "read")
        self.assertIsNone(self.force({"type": "tool", "name": "exec"}))   # undeclared: no force
        self.assertIsNone(self.force({"type": "auto"}))


class ForceToolChoiceSettingTest(unittest.TestCase):
    def test_cfg_and_env(self):
        self.assertIsNone(force_tool_choice_setting({}))
        self.assertIsNone(force_tool_choice_setting({"force_tool_choice": "auto"}))
        self.assertEqual(force_tool_choice_setting({"force_tool_choice": "required"}), "required")
        self.assertEqual(force_tool_choice_setting({"force_tool_choice": "any"}), "required")
        self.assertEqual(force_tool_choice_setting({"force_tool_choice": "read"}), "read")
        self.assertEqual(force_tool_choice_setting({"force_tool_choice": "required"},
                                                   env={"MNTQ_FORCE_TOOL_CHOICE": "edit"}), "edit")
        self.assertIsNone(force_tool_choice_setting({"force_tool_choice": "required"},
                                                    env={"MNTQ_FORCE_TOOL_CHOICE": "off"}))


def feed_tool(parser, name, param="command", value="ls"):
    text = f"<tool_call><function={name}><parameter={param}>{value}</parameter></function></tool_call>"
    return [e for e in parser.feed(text) + parser.finish() if e.kind == "tool_call"]


class ParserNamesTest(unittest.TestCase):
    tools = [{"name": "read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
             {"name": "shell", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}]

    def test_fuzzy_and_case_resolve(self):
        p = OutputParser(thinking=False, tools=self.tools, stream_tools=True)
        calls = feed_tool(p, "shel")
        self.assertEqual(calls[-1].call.name, "shell")
        p = OutputParser(thinking=False, tools=self.tools, stream_tools=True)
        calls = feed_tool(p, "Shell")
        self.assertEqual(calls[-1].call.name, "shell")

    def test_undeclared_passes_through(self):
        p = OutputParser(thinking=False, tools=self.tools, stream_tools=True)
        calls = feed_tool(p, "exec")
        self.assertEqual(calls[-1].call.name, "exec")   # no declared tool starts with "exec" here

    def test_unique_prefix_resolves(self):
        tools = self.tools + [{"name": "execute",
                               "parameters": {"type": "object", "properties": {"code": {"type": "string"}}}}]
        p = OutputParser(thinking=False, tools=tools, stream_tools=True)
        calls = feed_tool(p, "exec", param="code", value="1")
        self.assertEqual(calls[-1].call.name, "execute")
        p = OutputParser(thinking=False, tools=tools, stream_tools=True)
        calls = feed_tool(p, "ex", param="code", value="1")   # too short to repair
        self.assertEqual(calls[-1].call.name, "ex")

    def test_schemas_kept_for_dsml(self):
        p = OutputParser(thinking=False, tools=self.tools, stream_tools=True, dsml=True)
        self.assertIn("shell", p.schemas)


class LoopGuardApiTest(unittest.TestCase):
    """The loop guard stays off tool-bearing API requests (harnesses get llama.cpp's faithful pipe:
    no prompt rewriting, no mid-generation slicing) unless the operator opted back in."""

    def svc(self, api=False):
        s = object.__new__(Service)
        s.loop_guard = True
        s.loop_guard_api = api
        return s

    def test_api_tools_off_by_default(self):
        s = self.svc()
        self.assertFalse(s._loop_guard_on({"tools": [{"name": "read"}], "_api": "openai"}))
        self.assertFalse(s._loop_guard_on({"tools": [{"name": "read"}], "_api": "anthropic"}))
        self.assertFalse(s._loop_guard_on({"tools": [{"name": "read"}]}))   # Responses: no _api stamp

    def test_opt_in_and_web_chat_stay_on(self):
        self.assertTrue(self.svc(api=True)._loop_guard_on({"tools": [{"name": "read"}], "_api": "openai"}))
        self.assertTrue(self.svc()._loop_guard_on({"tools": [{"name": "read"}], "_api": "web"}))
        self.assertTrue(self.svc()._loop_guard_on({}))                      # no tools: server setting

    def test_client_choice_wins(self):
        s = self.svc()
        self.assertTrue(s._loop_guard_on({"tools": [{}], "_api": "openai", "loop_guard": True}))
        self.assertFalse(s._loop_guard_on({"_api": "web", "loop_guard": False}))

    def test_setting(self):
        self.assertFalse(loop_guard_api_setting({}))
        self.assertTrue(loop_guard_api_setting({"loop_guard_api": True}))
        self.assertFalse(loop_guard_api_setting({"loop_guard_api": True},
                                                env={"MNTQ_LOOP_GUARD_API": "0"}))
        self.assertTrue(loop_guard_api_setting({}, env={"STRATA_LOOP_GUARD_API": "1"}))


class ResponsesCompatTest(unittest.TestCase):
    def base(self, **kw):
        req = {"model": "qwen35moe", "input": "hi",
               "tools": [{"type": "function", "name": "read", "parameters": {"type": "object"}}]}
        req.update(kw)
        return req

    def test_reasoning_summary_accepted(self):
        out = normalize_request(self.base(reasoning={"effort": "medium", "summary": "auto"}))
        self.assertIn("messages", out)

    def test_include_encrypted_content_with_effort(self):
        out = normalize_request(self.base(reasoning={"effort": "high"},
                                          include=["reasoning.encrypted_content"]))
        self.assertIn("messages", out)

    def test_flat_named_tool_choice(self):
        out = normalize_request(self.base(tool_choice={"type": "function", "name": "read"}))
        self.assertEqual(out["tool_choice"], {"type": "function", "function": {"name": "read"}})


class PrepareForceTest(unittest.TestCase):
    """The operator's forced tool choice, applied in prepare() - the funnel Chat, Anthropic and
    Responses all pass through, so Codex/Pi/OpenCode get it alike."""

    def make_svc(self, forced):
        import types
        svc = object.__new__(Service)
        svc.loop_guard = False
        svc.force_tool_choice = forced
        svc.default_effort = None
        svc.template = types.SimpleNamespace(source="<tool_call>\n<function=", deepseek=False, minimax=False)
        svc.engine = types.SimpleNamespace(max_context=32768)
        svc.vision = None
        svc.fit_max_tokens = False
        svc.think_end_id = None
        svc.embeddings = types.SimpleNamespace(path=None)
        seen = {}

        def render_ids(messages, tools, kwargs, suffix=""):
            seen["kwargs"] = dict(kwargs)
            seen["suffix"] = suffix
            return [1, 2, 3]

        svc.render_ids = render_ids
        svc.generation_open = lambda ids, m, t, k: 0
        return svc, seen

    tools = [{"name": "read", "parameters": {}}, {"name": "edit", "parameters": {}}]
    msgs = [{"role": "user", "content": "fix it"}]
    loop_msgs = [{"role": "user", "content": "fix it"}, {"role": "assistant", "content": ""},
                 {"role": "tool", "content": "file contents"}]

    def test_required_forces_prefill_and_kills_thinking(self):
        svc, seen = self.make_svc("required")
        kwargs = {}
        ids, thinking, _ = svc.prepare(self.loop_msgs, self.tools, kwargs, 8192)
        self.assertEqual(ids, [1, 2, 3])
        # head-stable (428d118): the flag is dropped, not set false - thinking stays on in the render and
        # the prefill's own </think> close ends it before the call, so the call parses as a call, not reasoning
        self.assertTrue(thinking)
        self.assertIsNone(seen["kwargs"].get("enable_thinking"))
        # required opens with the first declared tool's name (self.tools[0] is "read"): a valid name is in the
        # prompt, so the model cannot invent a garbage one
        self.assertEqual(kwargs.get("_prefill"), "</think>\n\n<tool_call>\n<function=read>\n")

    def test_named_forced_must_be_declared(self):
        svc, seen = self.make_svc("edit")
        kwargs = {}
        svc.prepare(self.loop_msgs, self.tools, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "</think>\n\n<tool_call>\n<function=edit>\n")
        svc, seen = self.make_svc("exec")
        kwargs = {}
        svc.prepare(self.loop_msgs, self.tools, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "")

    def test_first_turn_is_not_forced(self):
        # a fresh chat ("hello") must be free to answer in text: forcing the first turn produced a
        # shell call, then forced calls until compaction failed (2026-12-13 12:53 retry)
        svc, seen = self.make_svc("required")
        kwargs = {}
        _, thinking, _ = svc.prepare([{"role": "user", "content": "hello"}], self.tools, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "")
        self.assertNotEqual(seen["kwargs"].get("enable_thinking"), False)

    def test_compaction_thinking_off_unless_client_asked(self):
        # a compaction summary must start writing, not burn the output cap thinking ("Compaction
        # summary reached the output token limit"): thinking off when nobody named an effort...
        svc, seen = self.make_svc(None)
        kwargs = {}
        msgs = self.loop_msgs + [{"role": "user", "content":
                                  "Update the existing checkpoint in the conversation above into one "
                                  "consolidated summary."}]
        _, thinking, _ = svc.prepare(msgs, self.tools, kwargs, 8192)
        self.assertFalse(thinking)
        self.assertEqual(seen["kwargs"].get("enable_thinking"), False)
        # ...but an explicit client effort still wins
        svc, seen = self.make_svc(None)
        kwargs = {"reasoning_effort": "high"}
        _, thinking, _ = svc.prepare(msgs, self.tools, kwargs, 8192)
        self.assertTrue(thinking)
        self.assertNotEqual(seen["kwargs"].get("enable_thinking"), False)

    def test_compaction_is_not_forced(self):
        svc, seen = self.make_svc("required")
        kwargs = {}
        msgs = self.loop_msgs + [{"role": "user", "content": "Compaction: summarize the conversation above."}]
        svc.prepare(msgs, self.tools, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "")

    def test_client_choice_wins_and_none_stays_none(self):
        svc, seen = self.make_svc("required")
        kwargs = {"_force_tool": "read"}
        svc.prepare(self.msgs, self.tools, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "</think>\n\n<tool_call>\n<function=read>\n")
        # tool_choice="none" arrives as tools=None from every frontend: nothing is forced
        svc, seen = self.make_svc("required")
        kwargs = {}
        svc.prepare(self.msgs, None, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "")


class SamplingDefaultsTest(unittest.TestCase):
    def test_empty_sampling_block_keeps_model_defaults(self):
        out = sampling_defaults_from_config({"sampling": {}})
        self.assertEqual(out.get("temperature"), 1.0)
        self.assertEqual(out.get("min_p"), 0.05)

    def test_partial_sampling_block_merges_and_explicit_zero_wins(self):
        out = sampling_defaults_from_config({"sampling": {"temperature": 0.5}})
        self.assertEqual(out.get("temperature"), 0.5)
        self.assertEqual(out.get("top_p"), 0.95)
        out = sampling_defaults_from_config({"sampling": {"temperature": 0}})
        self.assertEqual(out.get("temperature"), 0.0)


class LlamaLaneBudgetTest(unittest.TestCase):
    def test_reasoning_budget_forwarded(self):
        body = LlamaServerEngine._sampling(
            {"temperature": 0.7, "_think_budget": 2048, "_think_start_text": "<think>",
             "_think_end_text": "</think>"}, 8192)
        self.assertEqual(body["reasoning_budget_tokens"], 2048)
        self.assertEqual(body["reasoning_budget_end_tags"], ["</think>"])
        self.assertEqual(body["reasoning_budget_start_tag"], "<think>")

    def test_no_budget_no_keys(self):
        body = LlamaServerEngine._sampling({"temperature": 0.7}, 8192)
        self.assertNotIn("reasoning_budget_tokens", body)

    def test_absent_temperature_is_omitted_not_greedy(self):
        # llama.cpp's own default (GGUF generation config / built-in) applies, as on a direct start
        self.assertNotIn("temperature", LlamaServerEngine._sampling({}, 8192))
        self.assertEqual(LlamaServerEngine._sampling({"temperature": 0}, 8192)["temperature"], 0.0)


class HarnessThinkCapTest(unittest.TestCase):
    """A harness (tool-bearing API request, not the web chat) thinks strictly under HARNESS_THINK_MAX tokens,
    whatever the run config or the client's thinking.budget_tokens says; past the cap the rest of the output is
    the answer or the tool call."""

    def test_cap_is_under_6000(self):
        self.assertEqual(HARNESS_THINK_MAX, 6000)
        self.assertLess(harness_think_cap({}), 6000)
        self.assertEqual(harness_think_cap({}), 5999)
        self.assertEqual(harness_think_cap({"MNTQ_HARNESS_THINK_CAP": "3000"}), 3000)
        self.assertEqual(harness_think_cap({"STRATA_HARNESS_THINK_CAP": "4000"}), 4000)
        self.assertEqual(harness_think_cap({"MNTQ_HARNESS_THINK_CAP": "9000"}), 5999)   # never raised
        self.assertIsNone(harness_think_cap({"MNTQ_HARNESS_THINK_CAP": "0"}))           # off

    def test_harness_detection(self):
        self.assertTrue(harness_request([{"name": "edit"}], {"_api": "openai"}))
        self.assertTrue(harness_request([{"name": "edit"}], {"_api": "anthropic"}))
        self.assertTrue(harness_request([{"name": "edit"}], {}))                        # Responses: no _api stamp
        self.assertFalse(harness_request([], {"_api": "openai"}))                       # plain chat client
        self.assertFalse(harness_request([{"name": "mcp"}], {"_api": "web"}))           # the dashboard's MCP round

    def plan(self, configured, max_new, api="openai", tools=True, **extra):
        sampling = {"_api": api, **extra}
        return think_budget_plan(configured, max_new, [{"name": "edit"}] if tools else None, sampling, True)

    def test_harness_capped_below_6000_regardless_of_config(self):
        for max_new in (None, 32000, 8192):
            budget, soft, harness = self.plan(32768, max_new)
            self.assertTrue(harness)
            self.assertLess(budget, 6000)
            self.assertIsNone(soft)
        budget, _, _ = self.plan(0, None)                       # "no limit" in the config is capped too
        self.assertLess(budget, 6000)

    def test_client_budget_is_an_upper_bound_under_the_cap(self):
        budget, soft, _ = self.plan(32768, None, _think_req=2000)
        self.assertEqual(soft, 2000)
        self.assertLessEqual(budget, 2512)
        self.assertLess(budget, 6000)
        budget, soft, _ = self.plan(32768, None, _think_req=16000)   # the harness cap wins over a big request
        self.assertLess(budget, 6000)
        self.assertIsNone(soft)

    def test_small_max_tokens_leave_room_for_the_answer_or_tool_call(self):
        budget, _, _ = self.plan(32768, 4000)
        self.assertEqual(budget, 2975)
        self.assertGreaterEqual(4000 - budget, 1024)
        budget, _, _ = self.plan(32768, 512)
        self.assertLess(budget, 512)
        self.assertGreaterEqual(512 - budget, 256)

    def test_soft_grace_never_carries_past_the_cap(self):
        budget, soft, _ = self.plan(5900, None)
        self.assertEqual(soft, 5900)
        self.assertLessEqual(budget, 5999)
        self.assertLess(budget, 6000)

    def test_web_chat_and_plain_clients_keep_their_budget(self):
        budget, soft, harness = self.plan(32768, None, api="web")
        self.assertFalse(harness)
        self.assertEqual(soft, 32768)                           # the config's budget, untouched by the harness cap
        self.assertEqual(budget, 32768 + 512)                   # + the THINK_GRACE hard close
        budget, soft, harness = self.plan(32768, None, tools=False)
        self.assertFalse(harness)
        self.assertEqual(soft, 32768)
        self.assertEqual(budget, 32768 + 512)

    def test_no_thinking_no_budget(self):
        budget, soft, _ = think_budget_plan(32768, 8192, [{"name": "edit"}], {"_api": "openai"}, False)
        self.assertEqual((budget, soft), (0, None))

    def test_default_thinking_budget_is_8192(self):
        # the default every quant/engine falls back to (a 32768 default can never fire inside a harness client's
        # 16384 max_tokens); configs still carrying the old 32768 migrate, a user-set value stays
        from tools.mntq_quants import DEFAULT_THINK_BUDGET, default_thinking_budget, thinking_budget_for
        self.assertEqual(DEFAULT_THINK_BUDGET, 8192)
        self.assertEqual(default_thinking_budget({}), 8192)
        self.assertEqual(thinking_budget_for({}), 8192)
        self.assertEqual(thinking_budget_for({"thinking_budget": 32768}), 8192)       # migrated
        self.assertIsNone(thinking_budget_for({"thinking_budget": 4096}))             # kept
        self.assertIsNone(thinking_budget_for({"thinking_budget": 32768,
                                               "installer": {"thinking_budget_set": True}}))   # user's own 32768 stays

    def test_anthropic_budget_tokens_forwarded(self):
        req = {"messages": [{"role": "user", "content": "hi"}],
               "thinking": {"type": "enabled", "budget_tokens": 12000}}
        _, _, kw = anthropic_to_messages(req)
        self.assertEqual(kw.get("_think_budget_req"), 12000)
        req["output_config"] = {"effort": "low"}
        _, _, kw = anthropic_to_messages(req)
        self.assertEqual(kw.get("_think_budget_req"), 12000)    # still a cap beside the effort level
        req["thinking"] = {"type": "disabled"}
        _, _, kw = anthropic_to_messages(req)
        self.assertNotIn("_think_budget_req", kw)

    def test_prepare_moves_client_budget_and_builds_act_note(self):
        import types

        from serve.server import HARNESS_ACT_NOTE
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
                out = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
                if add_generation_prompt:
                    out += "<|assistant|>" + ("<think>" if kw.get("enable_thinking") is not False else "")
                return out

        svc.template = Tpl()
        svc.tok = types.SimpleNamespace(encode=lambda s, parse_special=True: [ord(c) for c in s])
        seen = {}

        def render_ids(messages, tools, kwargs, suffix=""):
            seen["kwargs"] = dict(kwargs)
            return [1, 2, 3]

        svc.render_ids = render_ids
        svc.generation_open = lambda ids, m, t, k: 0
        kwargs = {"_think_budget_req": 16000}
        svc.prepare([{"role": "user", "content": "fix it"}], [{"name": "edit", "parameters": {}}], kwargs, 8192)
        self.assertEqual(kwargs.get("_think_req"), 16000)
        self.assertNotIn("_think_budget_req", seen["kwargs"])
        self.assertNotIn("_think_req", seen["kwargs"])
        act = kwargs.get("_act_suffix")
        self.assertIsNotNone(act)
        self.assertFalse(act[1])                                # thinking closed: the next words are the answer
        text = "".join(chr(c) for c in act[0])
        self.assertIn(HARNESS_ACT_NOTE, text)
        self.assertTrue(text.endswith("<|assistant|>"))

    def test_step_think_setting(self):
        self.assertEqual(harness_step_think({}), HARNESS_STEP_DEFAULT)   # briefly, in the thinking channel
        self.assertEqual(harness_step_think({"MNTQ_HARNESS_STEP_THINK": "0"}), 0)
        self.assertEqual(harness_step_think({"MNTQ_HARNESS_STEP_THINK": "1200"}), 1200)
        self.assertEqual(harness_step_think({"MNTQ_HARNESS_STEP_THINK": "9000"}), 5999)   # never above the cap
        self.assertEqual(harness_step_think({"MNTQ_HARNESS_THINK_CAP": "3000",
                                             "MNTQ_HARNESS_STEP_THINK": "4000"}), 3000)
        self.assertIsNone(harness_step_think({"MNTQ_HARNESS_THINK_CAP": "0"}))            # whole policy off

    def test_stable_head_setting(self):
        self.assertTrue(harness_stable_head({}))                       # on by default
        self.assertTrue(harness_stable_head({"MNTQ_HARNESS_STABLE_HEAD": "1"}))
        self.assertFalse(harness_stable_head({"MNTQ_HARNESS_STABLE_HEAD": "0"}))          # plain behaviour
        self.assertFalse(harness_stable_head({"STRATA_HARNESS_STABLE_HEAD": "0"}))

    def test_client_thinking_off_keeps_the_head_stable(self):
        # a harness that flips enable_thinking between its requests rewrote the system prompt's first line (the
        # effort directive): every turn re-read the whole conversation (the engine's checkpoint restore stayed
        # pinned at the system prompt).  The flag is carried by the engine's decode-time budget instead, so what
        # the template renders keeps the session's normal head.
        from unittest.mock import patch
        tools = [{"name": "edit", "parameters": {}}]
        svc, seen = self.make_svc()
        kwargs = {"enable_thinking": False}
        _, thinking, _ = svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="openai")
        self.assertTrue(thinking)
        self.assertNotIn("enable_thinking", seen["kwargs"])
        self.assertEqual(kwargs.get("_think_req"), HARNESS_OFF_THINK)
        # MNTQ_HARNESS_STABLE_HEAD=0 restores the plain behaviour: the flag reaches the template again
        with patch.dict("os.environ", {"MNTQ_HARNESS_STABLE_HEAD": "0"}):
            svc, seen = self.make_svc()
            kwargs = {"enable_thinking": False}
            _, thinking, _ = svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="openai")
            self.assertFalse(thinking)
            self.assertIs(seen["kwargs"].get("enable_thinking"), False)
        # the web chat keeps its own thinking flag (a chat client means it)
        svc, seen = self.make_svc()
        kwargs = {"enable_thinking": False}
        _, thinking, _ = svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="web")
        self.assertFalse(thinking)
        self.assertIs(seen["kwargs"].get("enable_thinking"), False)

    def test_client_effort_level_never_reaches_the_head(self):
        # the template writes the effort LEVEL into the system prompt's first line, so a low->high flip
        # between requests diverged the prompt at token ~9 every turn and the engine re-read the whole
        # conversation from the root checkpoint.  On harness requests the level is normalized away (the
        # run config's effort, or the template default, renders instead; budgets still govern thinking).
        from unittest.mock import patch
        tools = [{"name": "edit", "parameters": {}}]
        seen_efforts, budgets = [], []
        for effort in ("low", "high"):
            svc, seen = self.make_svc()
            svc.template.source = "Reasoning effort is set to ... (template marker)"
            kwargs = {"reasoning_effort": effort}
            svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="openai")
            self.assertNotIn("reasoning_effort", seen["kwargs"])
            seen_efforts.append(seen["kwargs"].get("reasoning_effort"))
            budgets.append(kwargs.get("_think_req"))
        self.assertEqual(seen_efforts[0], seen_efforts[1])     # head identical for both levels...
        self.assertEqual(budgets, [1024, 4096])                # ...the level rides the decode budget instead
        # an explicit numeric client budget is more specific and is not overridden by the level mapping
        svc, seen = self.make_svc()
        svc.template.source = "Reasoning effort is set to ... (template marker)"
        kwargs = {"reasoning_effort": "low", "_think_budget_req": 16000}
        svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="openai")
        self.assertEqual(kwargs.get("_think_req"), 16000)
        # with a run-config effort, that stable level renders for every client level
        filled = []
        for effort in ("low", "high"):
            svc, seen = self.make_svc()
            svc.template.source = "Reasoning effort is set to ... (template marker)"
            svc.default_effort = "xhigh"
            kwargs = {"reasoning_effort": effort}
            svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="openai")
            filled.append(seen["kwargs"].get("reasoning_effort"))
        self.assertEqual(filled[0], filled[1])
        self.assertIsNotNone(filled[0])
        # MNTQ_HARNESS_STABLE_HEAD=0: the client's level reaches the template again
        with patch.dict("os.environ", {"MNTQ_HARNESS_STABLE_HEAD": "0"}):
            svc, seen = self.make_svc()
            svc.template.source = "Reasoning effort is set to ... (template marker)"
            kwargs = {"reasoning_effort": "low"}
            svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="openai")
            self.assertEqual(seen["kwargs"].get("reasoning_effort"), "low")
        # the web chat is normalized too: its picker level rides the decode budget, never the head -
        # interleaving web (low) and harness (high) sessions must not flip the prefix either way
        svc, seen = self.make_svc()
        svc.template.source = "Reasoning effort is set to ... (template marker)"
        kwargs = {"reasoning_effort": "low"}
        svc.prepare([{"role": "user", "content": "fix it"}], tools, kwargs, 8192, api="web")
        self.assertNotIn("reasoning_effort", seen["kwargs"])
        self.assertEqual(kwargs.get("_think_req"), 1024)

    def test_compaction_keeps_the_stable_head(self):
        # a compaction turn used to set enable_thinking=False, which the template renders as "off" in the
        # head's effort line: divergence at token ~9 against every checkpoint, so the whole (large)
        # compaction prompt full-prefilled from zero.  With the stable head the brief thinking rides the
        # decode budget and the flag never reaches the render.
        tools = [{"name": "edit", "parameters": {}}]
        msgs = [{"role": "user", "content": "fix it"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash"}}]},
                {"role": "tool", "content": "done"},
                {"role": "user", "content":
                    "Update the existing checkpoint in the conversation above into one consolidated summary."}]
        svc, seen = self.make_svc()
        svc.template.source = "Reasoning effort is set to ... (template marker)"
        kwargs = {}
        _, thinking, _ = svc.prepare(msgs, tools, kwargs, 8192, api="openai")
        self.assertTrue(thinking)
        self.assertNotEqual(seen["kwargs"].get("enable_thinking"), False)
        self.assertEqual(kwargs.get("_think_req"), HARNESS_OFF_THINK)

    def test_conflicting_thinking_settings_never_reach_the_template(self):
        # Qwen4's template raises on enable_thinking=false together with any other reasoning_effort ("Conflicting
        # thinking settings", seen live 2026-12-20).  A server policy that forces thinking off - a required tool
        # call's prefill, a step with MNTQ_HARNESS_STEP_THINK=0 - sets the flag while the client's own effort (or
        # the run config's) is still in the kwargs; render() reconciles the pair before it reaches the template.
        import tempfile

        from serve.frontend import ChatTemplate
        src = (
            "{%- set enable_thinking = enable_thinking | default(none) -%}"
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
            "{%- if enable_thinking is none -%}"
            "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
            "{%- elif enable_thinking -%}"
            "{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
            "{%- else -%}"
            "{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}"
            "{{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' "
            "~ reasoning_effort ~ '.') -}}"
            "{%- endif -%}{%- set effort = 'off' -%}{%- endif -%}"
            "{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.' -}}"
            "{%- for m in messages -%}{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}{%- endfor -%}"
            "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n' -}}{%- endif -%}")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "chat_template.jinja"
            p.write_text(src, encoding="utf-8")
            tpl = ChatTemplate(p)
            out = tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="low", enable_thinking=False)
            self.assertIn("Reasoning effort is set to off.", out)      # thinking off carries no effort
            out = tpl.render([{"role": "user", "content": "hi"}], reasoning_effort="low")
            self.assertIn("Reasoning effort is set to low.", out)      # thinking on keeps the client's effort
        # what produces the pair: a forced tool call with the client's effort still set. The head keeps the
        # effort (flag dropped, 428d118) and the prefill's </think> close ends the reasoning before the call.
        svc, seen = self.make_svc()
        kwargs = {"_force_tool": "", "reasoning_effort": "low"}
        _, thinking, _ = svc.prepare([{"role": "user", "content": "fix it"}], [{"name": "edit", "parameters": {}}],
                                     kwargs, 8192, api="openai")
        self.assertTrue(thinking)
        self.assertIsNone(seen["kwargs"].get("enable_thinking"))
        self.assertEqual(seen["kwargs"].get("reasoning_effort"), "low")
        self.assertTrue(kwargs.get("_prefill", "").startswith("</think>\n\n<tool_call>\n<function=edit>\n"))

    def test_tool_continuation_detection(self):
        call = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash"}}]}
        self.assertTrue(tool_continuation([call, {"role": "tool", "content": "done"}]))
        # Anthropic's tool_result + text in one user turn: normalised to tool then user
        self.assertTrue(tool_continuation([call, {"role": "tool", "content": "done"},
                                           {"role": "user", "content": "and then?"}]))
        # a failed call reported as a user message
        self.assertTrue(tool_continuation([call, {"role": "user", "content": "tool failed"}]))
        self.assertFalse(tool_continuation([call, {"role": "assistant", "content": "working"}]))
        self.assertFalse(tool_continuation([{"role": "user", "content": "fix it"}]))
        self.assertFalse(tool_continuation([]))

    def test_anthropic_tool_result_is_a_continuation(self):
        req = {"messages": [
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "read", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]}
        messages, _, _ = anthropic_to_messages(req)
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertTrue(tool_continuation(messages))

    def make_svc(self):
        import types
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
                out = "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
                if add_generation_prompt:
                    out += "<|assistant|>" + ("<think>" if kw.get("enable_thinking") is not False else "")
                return out

        svc.template = Tpl()
        svc.tok = types.SimpleNamespace(encode=lambda s, parse_special=True: [ord(c) for c in s])
        seen = {}

        def render_ids(messages, tools, kwargs, suffix=""):
            seen["kwargs"] = dict(kwargs)
            return [1, 2, 3]

        svc.render_ids = render_ids
        svc.generation_open = lambda ids, m, t, k: 0
        return svc, seen

    def test_tool_result_turns_act_without_fresh_thinking(self):
        from unittest.mock import patch
        messages = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash"}}]},
                    {"role": "tool", "content": "done"}]
        tools = [{"name": "bash", "parameters": {}}]
        # by default the follow-up still thinks, briefly: with thinking off outright the model reasons in its
        # answer text instead, unbounded, and never calls the tool (seen live on qwen35moe, 2026-12-15)
        svc, seen = self.make_svc()
        kwargs = {}
        _, thinking, _ = svc.prepare(messages, tools, kwargs, 8192, api="openai")
        self.assertTrue(thinking)
        self.assertNotEqual(seen["kwargs"].get("enable_thinking"), False)
        self.assertEqual(kwargs.get("_think_req"), HARNESS_STEP_DEFAULT)
        # MNTQ_HARNESS_STEP_THINK=0 restores the no-thinking follow-up
        with patch.dict("os.environ", {"MNTQ_HARNESS_STEP_THINK": "0"}):
            svc, seen = self.make_svc()
            kwargs = {}
            _, thinking, _ = svc.prepare(messages, tools, kwargs, 8192, api="openai")
            self.assertFalse(thinking)
            self.assertIs(seen["kwargs"].get("enable_thinking"), False)
            self.assertIsNone(kwargs.get("_think_req"))
        # a step budget, when the operator asks for one
        with patch.dict("os.environ", {"MNTQ_HARNESS_STEP_THINK": "1200"}):
            svc, seen = self.make_svc()
            kwargs = {"_think_budget_req": 800}
            _, thinking, _ = svc.prepare(messages, tools, kwargs, 8192, api="anthropic")
            self.assertTrue(thinking)
            self.assertNotEqual(seen["kwargs"].get("enable_thinking"), False)
            self.assertEqual(kwargs.get("_think_req"), 800)       # the client's smaller budget still wins
        # the web chat's MCP round and a client without tools keep their thinking
        svc, seen = self.make_svc()
        _, thinking, _ = svc.prepare(messages, tools, {}, 8192, api="web")
        self.assertTrue(thinking)
        svc, seen = self.make_svc()
        _, thinking, _ = svc.prepare(messages, None, {}, 8192, api="openai")
        self.assertTrue(thinking)
        # a new user task is not a continuation: it gets the task's budget again
        svc, seen = self.make_svc()
        _, thinking, _ = svc.prepare([{"role": "user", "content": "fix it"}], tools, {}, 8192, api="openai")
        self.assertTrue(thinking)
        # a compaction earlier in the history does not switch the step policy off for later tool continuations
        svc, seen = self.make_svc()
        msgs = [{"role": "user", "content": "Update the existing checkpoint into one consolidated summary."},
                {"role": "assistant", "content": "summary"}] + messages
        kwargs = {}
        _, thinking, _ = svc.prepare(msgs, tools, kwargs, 8192, api="openai")
        self.assertTrue(thinking)
        self.assertEqual(kwargs.get("_think_req"), HARNESS_STEP_DEFAULT)

    def test_required_prefill_opens_with_first_declared_tool(self):
        # tool_choice required/any prefills the call opening: with no name in it a weak model invents one
        # (seen live: "Thinking about it." as the function name).  The first declared tool's name is opened instead.
        svc, seen = self.make_svc()
        kwargs = {"_force_tool": ""}
        svc.prepare([{"role": "user", "content": "run it"}],
                    [{"name": "bash", "parameters": {}}, {"name": "read", "parameters": {}}], kwargs, 8192, api="openai")
        self.assertEqual(kwargs.get("_prefill"), "</think>\n\n<tool_call>\n<function=bash>\n")

    def test_overflowing_max_tokens_is_clamped_for_api_requests(self):
        # OpenCode log 2026-12-15: prompt ~17-21K + max_tokens 16384 in a 32768 context got a 400 every minute
        # ("provider rejected the request as too long; compacting") - the compaction resend included.  An API
        # request whose prompt fits with room to spare is answered out of the room instead of rejected.
        svc, _ = self.make_svc()
        svc.render_ids = lambda messages, tools, kwargs, suffix="": [1] * 20000
        _, _, max_new = svc.prepare([{"role": "user", "content": "fix it"}], None, {}, 16384, api="openai")
        self.assertEqual(max_new, 32768 - 8 - 20000)              # the room the engine actually has
        # the web chat keeps the honest 400, and so does a prompt that nearly fills the context
        svc, _ = self.make_svc()
        svc.render_ids = lambda messages, tools, kwargs, suffix="": [1] * 20000
        with self.assertRaises(ContextOverflow):
            svc.prepare([{"role": "user", "content": "fix it"}], None, {}, 16384, api="web")
        svc, _ = self.make_svc()
        svc.render_ids = lambda messages, tools, kwargs, suffix="": [1] * 32500
        with self.assertRaises(ContextOverflow):
            svc.prepare([{"role": "user", "content": "fix it"}], None, {}, 16384, api="openai")


class HarnessContextSyncTest(unittest.TestCase):
    """An engine that comes up with a different context rewrites the limit of a harness already connected to it
    (a config written for a 131072-token engine, now talking to a 98304-token one, made OpenCode ask for more
    output than the context held: 2026-12-20)."""

    def _svc(self, context: int, host="127.0.0.1", port=7711):
        return SimpleNamespace(model="qwen4exp", api_key="", listen=(host, port),
                               engine=SimpleNamespace(max_context=context))

    def _config(self, home: Path, context: int, base: str = "http://127.0.0.1:7711/v1") -> Path:
        p = home / ".config" / "opencode" / "opencode.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"provider": {"mantiq": {
            "npm": "@ai-sdk/openai-compatible", "name": "Mantiq (local)",
            "options": {"baseURL": base, "apiKey": "mantiq-local"},
            "models": {"qwen4exp": {"name": "qwen4exp (Mantiq)",
                                    "limit": {"context": context, "input": context - 4096,
                                              "output": context - 2048}}}}}}, indent=2), encoding="utf-8")
        return p

    def _limit(self, path: Path) -> dict:
        return json.loads(path.read_text(encoding="utf-8"))["provider"]["mantiq"]["models"]["qwen4exp"]["limit"]

    def _sync(self, svc, path: Path):
        import mantiq_core.connect as connect_mod
        import serve.server as srv
        stub = lambda h, **k: path                       # noqa: E731 - the temp home stands in for ~/.config
        with mock.patch.object(connect_mod, "config_path_for", stub), mock.patch.object(srv, "config_path_for", stub):
            srv.sync_harness_context(svc)

    def test_a_restart_rewrites_a_stale_context_limit(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._config(Path(td), 131072)
            self.assertEqual(self._limit(path), {"context": 131072, "input": 126976, "output": 129024})
            self._sync(self._svc(98304), path)
            self.assertEqual(self._limit(path), {"context": 98304, "input": 94208, "output": 96256})
            # a second start with the same context writes nothing (one backup, from the change above)
            self._sync(self._svc(98304), path)
            self.assertEqual(len(list(path.parent.glob("*.bak.*"))), 1)
            self.assertEqual(self._limit(path), {"context": 98304, "input": 94208, "output": 96256})

    def test_a_config_pointed_somewhere_else_is_left_alone(self):
        with tempfile.TemporaryDirectory() as td:
            path = self._config(Path(td), 131072, base="http://127.0.0.1:9999/v1")
            self._sync(self._svc(98304), path)
            self.assertEqual(self._limit(path)["context"], 131072)

    def test_a_machine_that_never_connected_gets_no_config(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / ".config" / "opencode" / "opencode.json"
            self._sync(self._svc(98304), path)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
