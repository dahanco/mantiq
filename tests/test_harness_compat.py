"""Harness compatibility: tool_choice forms for every API, the operator-side forced tool choice, and
llama.cpp-shaped streaming/usage. No GPU needed.

    python -m unittest tests.test_harness_compat -v     (from the repo root)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import OutputParser, anthropic_to_messages, openai_to_messages
from serve.responses import normalize_request
from serve.server import (LlamaServerEngine, Service, force_tool_choice_setting, loop_guard_api_setting,
                          sampling_defaults_from_config)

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
        self.assertFalse(thinking)
        self.assertEqual(seen["kwargs"].get("enable_thinking"), False)
        self.assertEqual(kwargs.get("_prefill"), "<tool_call>\n")

    def test_named_forced_must_be_declared(self):
        svc, seen = self.make_svc("edit")
        kwargs = {}
        svc.prepare(self.loop_msgs, self.tools, kwargs, 8192)
        self.assertEqual(kwargs.get("_prefill"), "<tool_call>\n<function=edit>\n")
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
        self.assertEqual(kwargs.get("_prefill"), "<tool_call>\n<function=read>\n")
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


if __name__ == "__main__":
    unittest.main()
