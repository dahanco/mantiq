"""Tool-call parser robustness, ported from Strata's terminal/serve parser test families
(test_cut_arguments, test_parser_json_args, lenient/coerce cases) and adapted to Mantiq's
serve/frontend parser API:

  * lenient_json: trailing/doubled commas, single quotes, Python True/False/None, bare
    strings in objects, brackets left open, extra closers, Markdown fences.
  * cut_arguments / tool_arguments: a call max_tokens cut short, replayed in a client's
    history, shows the members it still holds (a cut string as far as it goes; a cut
    number/key left out) instead of a raw "<parameter=arguments>" blob.
  * coerce_value: anyOf/oneOf declared types, Python boolean/number spellings, empty or
    null placeholders for non-string parameters, double-encoded JSON strings.
  * parse_tool_call: Qwen + GLM forms with damaged/cut JSON values, JSON-form calls
    (fenced or not), declared-string passthrough.
  * OutputParser streaming: 1-char chunk feeding, streamed-args reassembly equals the
    recovered value, finish() recovery of an unterminated call.

    python -m unittest tests.test_tool_call_parser_robustness -v     (pytest-compatible)
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import frontend
from serve.frontend import (
    OutputParser,
    anthropic_to_messages,
    coerce_value,
    cut_arguments,
    declared_parameters,
    json_tool_call,
    lenient_json,
    openai_to_messages,
    parse_tool_call,
    tool_arguments,
)
from serve.responses import normalize_request

WRITE = {"name": "write_file", "description": "w", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
    "required": ["path", "content"]}}
WRITE_OPENAI = {"type": "function", "function": WRITE}
CUT = '{"path":"core/lease_audit.py","content":"\\"\\"\\"core.lease_audit: audit leases.\\n\\nCovers:\\n    a   b.py:1\\nSecond line cut mid-sen'
CUT_TEXT = '"""core.lease_audit: audit leases.\n\nCovers:\n    a   b.py:1\nSecond line cut mid-sen'


class LenientJsonTest(unittest.TestCase):
    def test_trailing_and_doubled_commas(self):
        self.assertEqual(lenient_json('{"a": 1,}'), {"a": 1})
        self.assertEqual(lenient_json('{"a": 1,, "b": 2}'), {"a": 1, "b": 2})
        self.assertEqual(lenient_json('[1, 2,]'), [1, 2])

    def test_single_quotes_and_python_words(self):
        self.assertEqual(lenient_json("{'a': 'x'}"), {"a": "x"})
        self.assertEqual(lenient_json('{"a": True, "b": None, "c": False}'),
                         {"a": True, "b": None, "c": False})

    def test_bare_string_between_members_is_dropped(self):
        self.assertEqual(lenient_json('{"status": "pending", "in_progress", "pending": false}'),
                         {"status": "pending", "pending": False})

    def test_brackets_left_open_and_extra_closers(self):
        self.assertEqual(lenient_json('{"a": {"b": [1, 2'), {"a": {"b": [1, 2]}})
        self.assertEqual(lenient_json('{"a": 1}}'), {"a": 1})
        self.assertEqual(lenient_json('[1, [2, 3]'), [1, [2, 3]])

    def test_fence_wrapped(self):
        self.assertEqual(lenient_json('```json\n{"a": 1,}\n```'), {"a": 1})

    def test_rejects_non_object_and_trailing_text(self):
        for bad in ('hello', '12', '"text"', '', '{"a": 1} garbage', '{"a": }', '{"a" 1}'):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    lenient_json(bad)


class CutArgumentsTest(unittest.TestCase):
    CASES = {
        CUT: {"path": "core/lease_audit.py", "content": CUT_TEXT},
        '{"path":"a.py","content":"x"': {"path": "a.py", "content": "x"},
        '{"path":"a.py","con': {"path": "a.py"},
        '{"path":"a.py","content":"b\\': {"path": "a.py", "content": "b"},
        '{"path":"a.py","content":"b\\u00': {"path": "a.py", "content": "b"},
        '{"c":"caf\\u00e9 \\u00e': {"c": "café "},
        '{"path":"a.py","start_line":12': {"path": "a.py"},
        '{"path":"a.py","n":12,"content":"c': {"path": "a.py", "n": 12, "content": "c"},
        '{"a":{"b":"c"},"d":"e': {"a": {"b": "c"}, "d": "e"},
        '{"a":{"b":"c': {},
        "{'path': 'a.py', 'content': 'x": {"path": "a.py", "content": "x"},
        "{": {},
        '{"path"': {},
    }

    def test_recovered_members(self):
        for raw, want in self.CASES.items():
            with self.subTest(raw[-30:]):
                self.assertEqual(cut_arguments(raw), want)
                self.assertEqual(tool_arguments(raw), want)

    def test_not_an_object_cut_short_is_none(self):
        for raw in ("{cut", "prose", "[1, 2]", ""):
            with self.subTest(raw):
                self.assertIsNone(cut_arguments(raw))

    def test_tool_declaring_arguments_keeps_old_form(self):
        self.assertEqual(tool_arguments('{"a": "b', {"arguments"}), {"arguments": '{"a": "b'})

    def test_valid_histories_unchanged(self):
        def old(raw):
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                return {}
            if isinstance(raw, dict):
                return raw
            if isinstance(raw, str):
                try:
                    value = json.loads(raw)
                except ValueError:
                    return {"arguments": raw}
                return value if isinstance(value, dict) else {"arguments": raw}
            return {"arguments": json.dumps(raw, ensure_ascii=False)}

        for raw in ['{"path": "core/a.py", "content": "x\\ny"}', '{}',
                    '{"a": 1, "b": [1, 2], "c": {"d": null}}', '  {"x": true}  ',
                    "path=core/x.py", "[1, 2]", "12", "null", "ls -la", "[", "plain",
                    "{cut", "{malformed_json", "{ x: 1", "{1}"]:
            with self.subTest(raw[:40]):
                self.assertEqual(tool_arguments(raw), old(raw))
        self.assertEqual(tool_arguments(5), old(5))
        self.assertEqual(tool_arguments([1]), old([1]))


class CoerceValueTest(unittest.TestCase):
    def test_anyof_boolean_python_spelling(self):
        declared = frontend.declared_type({"anyOf": [{"type": "boolean"}, {"type": "null"}]})
        self.assertEqual(declared, ["boolean", "null"])
        self.assertIs(coerce_value("True", declared), True)
        self.assertIs(coerce_value("false", "boolean"), False)

    def test_empty_or_null_placeholder(self):
        self.assertIs(coerce_value("", "integer"), frontend._SKIP)
        self.assertIsNone(coerce_value("null", ["integer", "null"]))
        self.assertIsNone(coerce_value("None", ["integer", "null"]))
        self.assertEqual(coerce_value("", "string"), "")

    def test_python_form_numbers(self):
        self.assertEqual(coerce_value("+10", "integer"), 10)
        self.assertEqual(coerce_value("010", "integer"), 10)
        self.assertEqual(coerce_value(".5", "number"), 0.5)
        self.assertEqual(coerce_value("12", "integer"), 12)

    def test_damaged_json_and_double_encoding(self):
        notes = []
        self.assertEqual(coerce_value('{"a": 1,}', "object", notes), {"a": 1})
        self.assertEqual(len(notes), 1)
        self.assertEqual(coerce_value('"{\\"a\\": 1}"', "object"), {"a": 1})
        self.assertEqual(coerce_value("plain text", "object"), "plain text")

    def test_declared_string_passthrough(self):
        self.assertEqual(coerce_value('{"a": 1}', "string"), '{"a": 1}')
        self.assertEqual(coerce_value("123", "string"), "123")


class ParseToolCallTest(unittest.TestCase):
    def test_qwen_form_damaged_object_param_recovers(self):
        schema = {"name": "run", "parameters": {"type": "object", "properties": {
            "opts": {"type": "object"}, "label": {"type": "string"}}}}
        body = ('<function=run>\n<parameter=opts>\n{"a": 1, "b": "x",}\n</parameter>\n'
                '<parameter=label>\nkeep\n</parameter>\n</function>')
        call = parse_tool_call(body, schema)
        self.assertEqual(call.arguments, {"opts": {"a": 1, "b": "x"}, "label": "keep"})

    def test_qwen_form_cut_object_param_recovers_members(self):
        schema = {"name": "run", "parameters": {"type": "object", "properties": {
            "opts": {"type": "object"}}}}
        body = '<function=run>\n<parameter=opts>\n{"a": 1, "b": "cut of'
        call = parse_tool_call(body, schema)
        self.assertEqual(call.arguments, {"opts": {"a": 1, "b": "cut of"}})

    def test_glm_form_cut_object_param_recovers_members(self):
        schema = {"name": "run", "parameters": {"type": "object", "properties": {
            "opts": {"type": "object"}}}}
        body = 'run<arg_key>opts</arg_key><arg_value>{"a": 1, "b": "cut of'
        call = parse_tool_call(body, schema)
        self.assertEqual(call.arguments, {"opts": {"a": 1, "b": "cut of"}})

    def test_json_form_and_fenced(self):
        schemas = {"get_weather": WRITE}
        call = parse_tool_call('{"name": "get_weather", "arguments": {"city": "Paris"}}', schemas=schemas)
        self.assertEqual((call.name, call.arguments), ("get_weather", {"city": "Paris"}))
        call = parse_tool_call('```json\n{"name": "get_weather", "arguments": "{\\"city\\": \\"Paris\\"}"}\n```',
                               schemas=schemas)
        self.assertEqual(call.arguments, {"city": "Paris"})
        self.assertIsNone(json_tool_call('{"name": "nope", "arguments": {}}', schemas))

    def test_declared_string_stays_text(self):
        schema = {"name": "echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}
        body = '<function=echo>\n<parameter=text>\n123\n</parameter>\n</function>'
        self.assertEqual(parse_tool_call(body, schema).arguments, {"text": "123"})

    def test_empty_nonstring_param_omitted(self):
        schema = {"name": "run", "parameters": {"type": "object", "properties": {
            "n": {"type": "integer"}, "label": {"type": "string"}}}}
        body = ('<function=run>\n<parameter=n>\n</parameter>\n<parameter=label>\nx\n</parameter>\n</function>')
        self.assertEqual(parse_tool_call(body, schema).arguments, {"label": "x"})


class StreamingRecoveryTest(unittest.TestCase):
    TOOLS = [{"name": "run", "parameters": {"type": "object", "properties": {
        "opts": {"type": "object"}, "label": {"type": "string"}}}}]

    def test_one_char_chunks_streamed_args_reassemble_to_recovered_value(self):
        p = OutputParser(thinking=False, tools=self.TOOLS, stream_tools=True)
        text = ('<tool_call>\n<function=run>\n<parameter=opts>\n{"a": 1, "b": "x",}\n</parameter>\n'
                '<parameter=label>\nkeep\n</parameter>\n</function>\n</tool_call>')
        events = []
        for ch in text:
            events += p.feed(ch)
        events += p.finish()
        starts = [e for e in events if e.kind == "tool_start"]
        finals = [e for e in events if e.kind == "tool_call"]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0].call.id, starts[0].call.id)
        pieces = "".join(e.text for e in events if e.kind == "tool_args")
        self.assertEqual(json.loads(pieces), {"opts": {"a": 1, "b": "x"}, "label": "keep"})
        self.assertTrue(finals[0].complete)

    def test_finish_recovers_unterminated_call_instead_of_leaking_markup(self):
        p = OutputParser(thinking=False, tools=self.TOOLS)
        events = p.feed('<tool_call>\n<function=run>\n<parameter=opts>\n{"a": 1, "b": "x",}\n</parameter>')
        events += p.finish()
        finals = [e for e in events if e.kind == "tool_call"]
        contents = "".join(e.text for e in events if e.kind == "content")
        self.assertEqual(len(finals), 1)
        self.assertFalse(finals[0].complete)
        self.assertEqual(finals[0].call.arguments, {"opts": {"a": 1, "b": "x"}})
        self.assertNotIn("<tool_call>", contents)

    def test_quoted_call_in_code_fence_stays_content(self):
        p = OutputParser(thinking=False, tools=self.TOOLS)
        events = p.feed('```\n<tool_call>\n<function=run>\n</function>\n</tool_call>\n```')
        events += p.finish()
        self.assertFalse([e for e in events if e.kind == "tool_call"])
        self.assertIn("<tool_call>", "".join(e.text for e in events if e.kind == "content"))


class HistoryRecoveryTest(unittest.TestCase):
    def _history_req(self):
        return {"model": "m", "tools": [WRITE_OPENAI], "messages": [
            {"role": "user", "content": "Write the audit module."},
            {"role": "assistant", "content": None, "reasoning_content": "One call.",
             "tool_calls": [{"id": "c1", "type": "function",
                             "function": {"name": "write_file", "arguments": CUT}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "cut off"},
            {"role": "user", "content": "Again."}]}

    def test_openai_history_recovers_members(self):
        messages, _tools, _kw = openai_to_messages(self._history_req())
        call = next(m["tool_calls"][0] for m in messages if m.get("tool_calls"))
        self.assertEqual(call["function"]["arguments"],
                         {"path": "core/lease_audit.py", "content": CUT_TEXT})

    def test_anthropic_history_recovers_members(self):
        areq = {"model": "m", "tools": [{"name": "write_file", "description": "w",
                                         "input_schema": WRITE["parameters"]}],
                "messages": [{"role": "user", "content": "go"},
                             {"role": "assistant", "content": [
                                 {"type": "tool_use", "id": "c1", "name": "write_file", "input": CUT}]},
                             {"role": "user", "content": [
                                 {"type": "tool_result", "tool_use_id": "c1", "content": "cut off"}]}]}
        messages, _tools, _kw = anthropic_to_messages(areq)
        call = next(m["tool_calls"][0] for m in messages if m.get("tool_calls"))
        self.assertEqual(call["function"]["arguments"],
                         {"path": "core/lease_audit.py", "content": CUT_TEXT})

    def test_responses_history_recovers_instead_of_400(self):
        rreq = {"model": "m", "tools": [{"type": "function", "name": "write_file",
                                         "parameters": WRITE["parameters"]}],
                "input": [{"role": "user", "content": "go"},
                          {"type": "function_call", "call_id": "c1", "name": "write_file", "arguments": CUT},
                          {"type": "function_call_output", "call_id": "c1", "output": "cut off"}]}
        messages = normalize_request(rreq)["messages"]
        call = next(c for m in messages for c in m.get("tool_calls") or [])
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"path": "core/lease_audit.py", "content": CUT_TEXT})

    def test_declared_parameters_shapes(self):
        dp = declared_parameters
        self.assertEqual(dp([WRITE_OPENAI], "write_file"), {"path", "content"})
        self.assertEqual(dp([{"name": "t", "input_schema": {"properties": {"a": {}}}}], "t"), {"a"})
        self.assertEqual(dp([{"type": "function", "name": "t", "parameters": {"properties": {"b": {}}}}], "t"), {"b"})
        self.assertIsNone(dp([WRITE_OPENAI], "other"))
        self.assertIsNone(dp(None, "t"))


if __name__ == "__main__":
    unittest.main()
