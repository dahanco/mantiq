"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    either template's XML form - GLM's (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`)
    or Qwen's (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`) - never
    emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import json
import copy
import math
import os
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.response_schema import json_instruction, with_system_note


# ------------------------------------------------------------------------------------------------ template
class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8")
        # transformers' newer chat templates (Qwen4's) wrap the assistant body in
        # {% generation %} ... {% endgeneration %}: an assistant-mask marker for their tokenizer, a no-op for
        # rendering.  Drop the tags (keep the body) or plain Jinja2 refuses the whole template as unknown syntax.
        self.source = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", self.source)
        self.template = env.from_string(self.source)
        # GLM-5.x: the template knows reasoning_effort "low" and "high" only - anything else, an absent one included,
        # is "Max", its most verbose - and it always opens <think> (no enable_thinking).  The server's levels are
        # GLM's own (low / high / max, or thinking off: the think block closed the way the template writes a turn
        # without reasoning).  Another model's template gets them in its own words (Qwen: low / medium / xhigh).
        self.glm_effort = "reasoning_effort in ['low', 'high']" in self.source
        # Qwen4's template: reasoning_effort in (xhigh, high, low, off) only - a client's OpenAI "medium" (or
        # "max" / "minimal" / anything else) raises in the template and drops the request; render() maps those
        # spellings onto its words first.
        self.qwen4_effort = "reasoning_effort not in ('xhigh', 'high', 'low', 'off')" in self.source
        # DeepSeek-V4.1 (tools/ds4/chat_template.jinja): the levels by their own names (its budgets 50 / 75 / 100), tool
        # calls in DSML (OutputParser(dsml=True) reads them)
        self.deepseek = "｜DSML｜" in self.source
        # MiniMax-M3.1 (tools/mm3/chat_template.jinja: MiniMax's own plus thinking_mode "disabled"): reasoning_effort
        # low .. max; <mm:think> reasoning and ]<]minimax[>[-tagged tool calls (OutputParser(minimax=True) reads them)
        self.minimax = MINIMAX_NS in self.source
        # CYBER-FROST-3.8-PS (a Qwen3.8 template that sets enable_thinking = true itself): it opens <think> whatever it
        # is told.  Thinking off (a client's, or a forced tool call's) closes the block the way its Qwen base's template
        # writes thinking off - <think>\n\n</think>\n\n - so the prompt and the server's parser agree
        self.forced_thinking = bool(re.search(r"set\s+enable_thinking\s*=\s*true", self.source))
        # Qwen3-Coder's template renders a tool call's arguments as JSON when they are the client's raw string (which is
        # what llama.cpp hands it); templates that iterate the mapping (GLM's) need the parsed dict instead.
        self.string_tool_args = ("tool_call.arguments is string" in self.source
                                 and "were passed as a JSON string" not in self.source)

    def _render_safe(self, messages, tools, add_generation_prompt, kwargs) -> str:
        """The template render, with one retry without reasoning_effort: a template whose effort contract this
        build did not normalize for (a new harness spelling, a template update) must fall back to its own
        default level, never fail the request.  Any other template error still propagates (and the server
        answers it as a 400)."""
        try:
            return self.template.render(messages=messages, tools=tools,
                                        add_generation_prompt=add_generation_prompt, **kwargs)
        except jinja2.TemplateError as e:
            if "reasoning_effort" in kwargs and "effort" in str(e):
                kwargs = {k: v for k, v in kwargs.items() if k != "reasoning_effort"}
                return self.template.render(messages=messages, tools=tools,
                                             add_generation_prompt=add_generation_prompt, **kwargs)
            raise

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        name = kwargs.pop("effort_name", None)   # (effort_kwargs: the client's level where it is not GLM's - MiniMax's)
        if kwargs.get("reasoning_effort") == AUTO:   # "auto": the model's own default - the template is told nothing
            kwargs.pop("reasoning_effort")
            name = None
        if self.deepseek:
            # Pinned, reviewed upstream encoder: keep its roles, tool ordering,
            # namespace semantics, tasks and thinking policy in one implementation.
            from serve.ds41_encoding import encode_messages
            history = copy.deepcopy(messages)
            schemas = [t if "function" in t else {"type": "function", "function": t}
                       for t in tools or []]
            if schemas:
                if not history or history[0].get("role") != "system":
                    history.insert(0, {"role": "system", "content": ""})
                history[0]["tools"] = schemas
            options = deepseek_effort_kwargs(kwargs.get("reasoning_effort"))
            thinking = kwargs.get("enable_thinking") is not False and options.get("enable_thinking") is not False
            prompt = encode_messages(history, thinking_mode="thinking" if thinking else "chat",
                                     reasoning_effort=options.get("reasoning_effort"),
                                     drop_thinking=not deepseek_keep_thinking())
            # The reference encoder always opens a generation turn after a user,
            # tool result or late system message. Expose Jinja's opt-out without
            # changing the pinned encoder or removing explicit task tokens.
            if not add_generation_prompt and history:
                last = history[-1]
                opens_turn = last.get("role") in ("user", "tool") or (
                    last.get("role") == "system" and len(history) > 1)
                header = "<｜Assistant｜>" + ("<think>" if thinking else "</think>")
                if opens_turn and last.get("task") is None and prompt.endswith(header):
                    prompt = prompt[:-len(header)]
            return prompt
        if self.minimax:
            # MiniMax's card: "set reasoning_effort in the chat template: low, medium, high, xhigh or max" - its
            # template has one thinking mode, adaptive (the model decides whether to think), and writes the effort
            # beside it; none named (Auto) is the template's default.  Off is thinking_mode "disabled" (MiniMax-M3's
            # words, the turn opened with </mm:think>) - the one place Mantiq's prompt differs from MiniMax's template.
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if off:
                kwargs["thinking_mode"] = "disabled"
            elif level in EFFORT_NAMES:
                kwargs["reasoning_effort"] = level
            # (its template reads tool.function: the server's flat tools go back into OpenAI's form)
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools or []] or None
            return self._render_safe(messages, tools, add_generation_prompt, kwargs)
        off = False
        if self.glm_effort:
            off = kwargs.pop("enable_thinking", True) is False
            level = kwargs.pop("reasoning_effort", None)
            kwargs["reasoning_effort"] = "low" if off else level if level in ("low", "high") else "max"
        if kwargs.get("reasoning_effort") == "minimal":   # OpenAI's smallest: every template here calls it low
            kwargs["reasoning_effort"] = "low"
        if self.qwen4_effort:
            lvl = kwargs.get("reasoning_effort")
            if lvl == "medium":
                kwargs["reasoning_effort"] = "high"
            elif lvl == "max":
                kwargs["reasoning_effort"] = "xhigh"
            elif lvl is not None and lvl not in ("xhigh", "high", "low", "off"):
                kwargs["reasoning_effort"] = "high"
        elif kwargs.get("reasoning_effort") in QWEN_EFFORT and not self.deepseek:
            kwargs["reasoning_effort"] = QWEN_EFFORT[kwargs["reasoning_effort"]]
        if not self.glm_effort and kwargs.get("enable_thinking") is False:
            # Qwen4's template contract: enable_thinking=false with any reasoning_effort other than "off" raises
            # ("Conflicting thinking settings").  A server policy that forces thinking off - a required tool call's
            # prefill, a step with MNTQ_HARNESS_STEP_THINK=0 - sets the flag while the client's own effort (or the run
            # config's) may still be in the kwargs; drop it here and the template writes effort "off" instead of
            # failing the request.
            kwargs.pop("reasoning_effort", None)
        if add_generation_prompt and not self.glm_effort:
            # The parser treats a generated turn as reasoning unless explicitly disabled. Pass
            # that same default to templates which use enable_thinking; templates which ignore it
            # remain unchanged.
            kwargs["enable_thinking"] = kwargs.get("enable_thinking") is not False
        out = self._render_safe(messages, tools, add_generation_prompt, kwargs)
        if off and add_generation_prompt and out.endswith("<think>"):
            out += "</think>"
        if self.forced_thinking and add_generation_prompt and kwargs.get("enable_thinking") is False and \
                out.endswith("<think>\n"):
            out += "\n</think>\n\n"
        return out


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")

# Thinking levels: GLM-5.x's own - Off, Low, High and Max (its template's default, the most thorough).  Clients spell
# them many ways and everything maps onto those four: OpenAI's "medium" (GLM has none) is High, "xhigh" is Max.
# "auto" (or "default") is the model's own default: the template is told no level at all (MiniMax-M3.1's adaptive
# thinking with no effort named, GLM's Max, DeepSeek's encoder default).
AUTO = "auto"
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max",
          "auto": AUTO, "default": AUTO}
QWEN_EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}   # the same levels in a Qwen3.x template's words
# MiniMax-M3.1's template has five (low, medium, high, xhigh, max): the client's own word among them reaches it
# (effort_kwargs' "effort_name"), the other templates get the four above
EFFORT_NAMES = ("low", "medium", "high", "xhigh", "max")
EFFORT_WORDS = "none, auto, low, medium, high, xhigh or max"


def effort_level(value) -> str | None:
    """A client's spelling -> the level's name (none / low / high / max, or auto: the model's own default); None when
    none is given or it is unknown."""
    if value is None or value == "":
        return None
    if value is False:
        return "none"
    key = str(value).strip().lower()
    return (EFFORT[key] or "none") if key in EFFORT else None


def effort_name(value) -> str | None:
    """A client's spelling -> MiniMax's level name (none / auto / low / medium / high / xhigh / max); None when none is
    given or it is unknown."""
    level = effort_level(value)
    if level is None or level == "none":
        return level
    key = str(value).strip().lower()
    return key if key in EFFORT_NAMES else level


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Never raises: harness agents spell
    this field every way imaginable ("medium", "MAX", 3, true, an object), and an unrecognized spelling must
    degrade to the middle-high level, not drop the request - the templates' own contracts differ again."""
    if value is None or value == "" or value is True:
        return {}
    if value is False:
        return {"enable_thinking": False}
    if isinstance(value, (int, float)):
        return {"enable_thinking": False} if value <= 0 else {"reasoning_effort": "high"}
    key = str(value).strip().lower()
    if key not in EFFORT:
        return {"reasoning_effort": "high"}
    level = EFFORT[key]
    if level is None:
        return {"enable_thinking": False}
    name = effort_name(value)
    return {"reasoning_effort": level} if name == level else {"reasoning_effort": level, "effort_name": name}


def deepseek_effort_kwargs(value) -> dict:
    """DeepSeek's 1..100 budget, retaining the existing named effort aliases.  Clamps instead of raising, for
    the same reason effort_kwargs never raises: a harness's out-of-range or oddly-typed effort must not crash."""
    if type(value) is int:
        return {"reasoning_effort": max(1, min(100, value))}
    if value is not None and value is not False and not isinstance(value, str):
        return effort_kwargs(value)
    return effort_kwargs(value)


def config_budget(value):
    """A run config's reasoning_effort for DeepSeek: a numeric string ("42") is the number 42 (#768); every other value is
    returned unchanged, so a named effort and a real unknown word are judged by deepseek_effort_kwargs as before."""
    if isinstance(value, str) and value.strip().isascii() and value.strip().isdecimal():
        return int(value.strip())
    return value


def deepseek_keep_thinking() -> bool:
    """MNTQ_DS4_KEEP_THINKING=1: an earlier turn's reasoning stays in the prompt for the turns after it, where
    DeepSeek's own serving drops it at the next user turn - so a tool-less chat's next turn starts with the prompt the
    model already holds (with MNTQ_DS4_SLOT_KEEP, with its state), instead of one that differs at every assistant turn."""
    return os.environ.get("STRATA_DS4_KEEP_THINKING", "0") not in ("", "0")


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K Low, under 8K High, else Max."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 8192 else "max"}


def _has_media(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as one string, the same forms as an image's: OpenAI
    {"type": "video_url", "video_url": {"url": ...}} (or "video_url": "..."), Responses-style
    {"type": "input_video", "video_url": ...}; Anthropic: {"type": "video", "source": {...}}."""
    if part.get("type") == "video":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no media (unchanged behaviour), otherwise the
    template's list form - text items and image / video items, in order - whose media items carry their source."""
    if not _has_media(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append({"type": "video", "source": _video_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages: list[dict]) -> list[tuple[str, str]]:
    """The (kind, source) of the conversation's media, "image" or "video", in prompt order - the order the
    template renders their markers in, so the order their embeddings are read in."""
    return [(item["type"], item["source"]) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


def deepseek_images(messages: list[dict]) -> list[str]:
    """Image sources in the reference encoder's final tool-result/prompt order."""
    from serve.ds41_encoding import (_extract_image, _is_image_block, merge_tool_messages,
                                     sort_tool_results_by_call_order)
    ordered = sort_tool_results_by_call_order(merge_tool_messages(messages))
    images = []

    def collect(blocks):
        for block in blocks or []:
            if not isinstance(block, dict):
                continue
            if _is_image_block(block):
                images.append(_extract_image(block))
            elif block.get("type") == "tool_result" and isinstance(block.get("content"), list):
                collect(block["content"])

    for message in ordered:
        # Collect only images: textual special literals are protected later by
        # render_ids, and must not be rejected as forged image placeholders here.
        blocks = message.get("content_blocks") if "content_blocks" in message else message.get("content")
        if isinstance(blocks, list):
            collect(blocks)
    sources = []
    for item in images:
        source = item.get("source")
        if isinstance(source, str):
            sources.append(source)
        elif isinstance(source, dict):
            sources.append(_image_source({"type": "image", "source": source}))
        else:
            sources.append(item.get("url") or item.get("data") or "")
    return sources


# A special token's text written INSIDE a message is that text, not the token.  The rendered prompt is encoded with the
# special literals parsed (and GLM's type-4 ones - <think>, </think>, <tool_call>, <tool_response>, <arg_key>, ... - are
# matched even without), so a user quoting "</think>", a file an agent reads that holds "<|user|>", or a tool result
# that prints "</tool_response>" handed the model a real end of thinking, a new turn or the end of the result.  Before
# the template is rendered every such literal in the messages and tools is swapped for a private-use character; the
# server turns them back into their text after rendering and encodes those spans as ordinary text
# (Tokenizer.encode(..., plain=spans)).  Only the literals the template itself writes stay special tokens.
LITERAL_MARK0 = 0xF0E00
# typed on purpose: GLM's "/nothink" in a user message turns thinking off for that turn, as the model was trained
KEPT_LITERALS = {"/nothink"}
# a client replaying the model's own raw call text in an assistant message sends the tokens the model wrote
CALL_TAGS = {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}


def literal_tags(specials) -> dict[str, str]:
    """{literal: its mark} for the tokenizer's special literals (both kinds), longest first as the tokenizer matches
    them - a literal inside a longer one is not marked before it.  {} without any (a tokenizer that has none)."""
    names = sorted({s for s in specials or () if s and s not in KEPT_LITERALS}, key=lambda s: (-len(s), s))
    return {s: chr(LITERAL_MARK0 + k) for k, s in enumerate(names)}


def _mark(text: str, tags: dict[str, str]) -> str:
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str]):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str]) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


def mark_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str]):
    """-> (messages, tools, changed): every special literal in the messages' and tools' text swapped for its mark.
    Nothing to mark: the same objects back and False - such a prompt renders and encodes exactly as before.
    An assistant message keeps the call tags it wrote (its raw call text, replayed) and, when its content opens with a
    whole <think>...</think> block (clients that send the reasoning inline), that one block's two tags: the template
    takes the reasoning apart at them.  Its structured tool_calls are data: everything in them is marked."""
    if not tags or (not _has_tag(messages, tags) and not _has_tag(tools, tags)):
        return messages, tools, False
    own = {t: v for t, v in tags.items() if t not in CALL_TAGS}
    out = []
    for m in messages:
        m = dict(m)
        assistant = m.get("role") == "assistant"
        content = m.get("content")
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, own if assistant and k != "tool_calls" else tags)
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = content[:i] + _mark(content[i:j], own) + "</think>" + _mark(content[j + len("</think>"):], own)
        out.append(m)
    return out, _mark_deep(tools, tags), True


def unmark_literals(prompt: str, tags: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with the marks turned back into their literals' text, and the (start, end) spans of those
    literals in it - the spans the tokenizer encodes as ordinary text."""
    marks = {v: k for k, v in tags.items()}
    if not marks:
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in re.finditer("[" + "".join(map(re.escape, marks)) + "]", prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict] | None) -> list[dict] | None:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list at the start of the prompt: one swap moved the shared prefix back to the system
    prompt and the whole conversation was read again.  A tool set's first request is left as sent (its prompt is what
    the client asked for); later ones with the same names in another order are put back in that first order.
    Duplicate or missing names, or fewer than two tools: as sent."""
    if not tools or len(tools) < 2:
        return tools
    names = [t.get("name") if isinstance(t, dict) else None for t in tools]
    if not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[t["name"]])


def _json_format_note(req: dict, messages: list[dict]) -> list[dict]:
    """response_format json_object / json_schema: the model is told to answer in JSON, with the schema when there is
    one (OpenAI's json_schema.schema, or llama.cpp's response_format.schema), as the Responses API tells it.  The
    answer is still held and its JSON sent alone at the end (server.openai_chunks); nothing checks it against the
    schema."""
    rf = req.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    spec = rf.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else rf.get("schema")
    return with_system_note(messages, json_instruction(schema if isinstance(schema, dict) else None))


def _template_tool(t):
    """One declared tool in the form the chat template renders: its function dict, without "strict" -
    llama.cpp's oaicompat parse drops that field before rendering too, so the tools block in the prompt
    then matches llama.cpp's byte for byte (verified against /apply-template, 2026-12-13)."""
    fn = t.get("function", t) if isinstance(t, dict) and t.get("type") == "function" else t
    if isinstance(fn, dict) and "strict" in fn:
        fn = {k: v for k, v in fn.items() if k != "strict"}
    return fn


def openai_to_messages(req: dict, deepseek: bool = False, string_tool_args: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs).  `string_tool_args`: keep a
    tool call's arguments as the client's JSON string (llama.cpp's form), for templates that render strings as JSON."""
    if deepseek:
        from serve.ds41_encoding import _tool_name_for_encoding, tools_from_openai_format
        messages = copy.deepcopy(req.get("messages", []))
        for message in messages:
            if message.get("role") == "developer":
                message["role"] = "system"
            if _has_media(message.get("content")):
                message["content"] = _parts_of(message["content"])
            for call in message.get("tool_calls") or []:
                function = call.get("function") or {}
                if "arguments" not in function:
                    continue
                original = arguments = function["arguments"]
                # Decode before literal marking: JSON Unicode escapes can hide
                # special tokens until the reference encoder loads arguments.
                # Match its tolerance for twice-encoded JSON and its fallback.
                for _ in range(2):
                    if not isinstance(arguments, str):
                        break
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        break
                function["arguments"] = arguments if isinstance(arguments, dict) else tool_arguments(
                    original, declared_parameters(req.get("tools"), function.get("name")))
        # Unlike the legacy adapter, preserve tool IDs, namespaces, content_blocks,
        # mid-system roles, latest_reminder and task fields for the reference encoder.
        declared = copy.deepcopy(req.get("tools") or [])
        # same stabilization as the legacy branch - the encoder renders tools at the prompt's head,
        # so a client's registration-order swap would otherwise break the engine's prompt-prefix reuse.
        # tools_from_openai_format already returns flat dicts keyed by the namespace-qualified name.
        tools = stable_tool_order(tools_from_openai_format(declared)) if declared else None
        if req.get("tool_choice") == "none":
            tools = None
            for message in messages:
                message.pop("tools", None)
        kwargs = {}
        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        effort = req.get("reasoning_effort", reasoning.get("effort"))
        kwargs.update(deepseek_effort_kwargs(effort))
        for key, value in (req.get("chat_template_kwargs") or {}).items():
            if key == "enable_thinking" and not value:
                kwargs = {"enable_thinking": False}
            elif key == "reasoning_effort" and "enable_thinking" not in kwargs:
                kwargs.update(deepseek_effort_kwargs(value))
        choice = req.get("tool_choice")
        if tools and choice in ("required", "any"):
            kwargs["_force_tool"] = ""
        elif tools and isinstance(choice, dict) and choice.get("type") == "function":
            function = dict(choice.get("function") or {})
            if choice.get("namespace") is not None:
                function["namespace"] = choice["namespace"]
            # the flat {"type": "function", "name": X} form (Responses-native, also sent by some Chat
            # clients) names the tool at the top level; a nameless dict forces nothing (it used to force
            # *any* tool, unlike the non-DeepSeek branch below)
            name = function.get("name") or choice.get("name")
            if name:
                function["name"] = name
                kwargs["_force_tool"] = _tool_name_for_encoding(function)
        return _json_format_note(req, messages), tools, kwargs
    messages = []
    for m in req.get("messages", []):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content")) if role in ("user", "tool", "assistant") else _text_of(m.get("content"))}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if role == "tool" and m.get("tool_call_id"):
            out["tool_call_id"] = m["tool_call_id"]      # templates that match results to calls by id (llama.cpp keeps it)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c)
                args = fn.get("arguments")
                if isinstance(args, str) and not string_tool_args:   # the template iterates the mapping (GLM's)
                    args = tool_arguments(args, declared_parameters(req.get("tools"), fn.get("name")))
                elif string_tool_args and isinstance(args, str) and not args.strip():
                    args = "{}"                         # an empty string would leave the template's JSON form invalid
                call = {"function": {"name": fn.get("name"), "arguments": args if args is not None else {}}}
                if c.get("id"):
                    call["id"] = c["id"]
                if c.get("type"):
                    call["type"] = c["type"]
                calls.append(call)
            out["tool_calls"] = calls
        if role == "assistant" and not out["content"] and not out.get("tool_calls") and not out.get("reasoning_content"):
            continue   # an empty turn is not rendered: a history of them teaches the model to answer with nothing
        messages.append(out)
    tools = stable_tool_order([_template_tool(t) for t in req.get("tools") or []] or None)
    tc = req.get("tool_choice")
    if tc == "none":   # the tools stay declared to the client, but none is offered to the model
        tools = None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    kwargs.update(effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort")))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    # "required" / a named function: the answer starts with the call (Service.prepare; from Strata #790).
    # Both Chat forms are accepted - {"type": "function", "function": {"name": X}} and the flat
    # {"type": "function", "name": X} (which the Responses API uses and some Chat clients send) - and a
    # named tool that was not declared forces nothing instead of being prefilled into the prompt
    # (llama.cpp rejects it; silently falling back to "auto" keeps the turn usable for harnesses).
    declared = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if tools and tc in ("required", "any"):
        kwargs["_force_tool"] = ""
    elif tools and isinstance(tc, dict) and tc.get("type") == "function":
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name") if isinstance(fn, dict) else None
        if name and name in declared:
            kwargs["_force_tool"] = name
    return _late_system_to_user(_json_format_note(req, messages)), tools, kwargs


def anthropic_to_messages(req: dict, deepseek: bool = False, string_tool_args: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs)."""
    messages = []
    system = req.get("system")
    if system:
        text = "\n\n".join(_text_of([part]) for part in system) if deepseek and isinstance(system, list) else _text_of(system)
        messages.append({"role": "system", "content": text})
    for m in req.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_media(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        if deepseek and m.get("role") == "user":
            # The reference encoder sorts only tool-result positions by the IDs
            # of the preceding assistant calls, retaining surrounding text.
            messages.append({"role": "user", "content_blocks": copy.deepcopy(content or [])})
            continue
        text, reasoning, calls = [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                args = block.get("input")
                if isinstance(args, str) and not string_tool_args:   # a cut call replayed as text: show its members
                    args = tool_arguments(args, declared_parameters(req.get("tools"), block.get("name")))
                if string_tool_args:
                    args = json.dumps(args if args is not None else {}, ensure_ascii=False)   # llama.cpp's form
                call = {"id": block.get("id", ""), "type": "function",
                        "function": {"name": block.get("name"), "arguments": args if args is not None else {}}}
                calls.append(call)
            elif kind == "tool_result":
                result = {"role": "tool", "content": _parts_of(block.get("content"))}
                if block.get("tool_use_id"):
                    result["tool_call_id"] = block["tool_use_id"]
                messages.append(result)
        if text or calls or reasoning:
            out = {"role": m["role"], "content": ("\n\n" if deepseek else "").join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("input_schema", {})} for t in req.get("tools") or []] or None
    tools = stable_tool_order(tools)   # DeepSeek renders tools at the prompt's head too
    if isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none":
        tools = None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    else:
        if isinstance(thinking, dict) and thinking.get("budget_tokens"):
            # Anthropic's thinking budget is also a cap on the reasoning that follows: Service.run takes the smaller
            # of it, the run config's budget and (for a harness) the harness cap.  `budget_effort` still picks the
            # template's effort level.
            try:
                kwargs["_think_budget_req"] = int(thinking["budget_tokens"])
            except (TypeError, ValueError):
                pass
        if effort or (deepseek and effort is not None and effort != ""):
            kwargs.update(deepseek_effort_kwargs(effort) if deepseek else effort_kwargs(effort))
        elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
            kwargs.update(budget_effort(thinking["budget_tokens"]))
    tc = req.get("tool_choice") if isinstance(req.get("tool_choice"), dict) else {}
    declared = {t.get("name") for t in tools or [] if isinstance(t, dict)}
    if tools and (tc.get("type") == "any" or req.get("tool_choice") == "any"):   # a call is required: the answer starts with it
        kwargs["_force_tool"] = ""
    elif tools and tc.get("type") == "tool" and tc.get("name") in declared:
        kwargs["_force_tool"] = tc["name"]
    return messages if deepseek else _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    namespace: str | None = None

    def to_openai(self, arguments: str | None = None) -> dict:
        """Keep qualified names for internal routing; expose the reference API shape."""
        namespace = self.namespace
        call = {"id": self.id, "type": "function", "function": {
            "name": self.name.split("::", 1)[-1] if namespace is not None else self.name,
            "arguments": json.dumps(self.arguments, ensure_ascii=False) if arguments is None else arguments}}
        if namespace is not None:
            call["namespace"] = namespace
        return call


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    complete: bool = True          # false when the model never closed the call's syntax
    logprobs: list | None = None   # a text event's tokens' OpenAI logprobs entries (a request that asked: Service.run)


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNC_START = "<function="                       # Qwen's form: <function=NAME><parameter=P>V</parameter>...</function>
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"   # GLM's form: NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"
_SHORT_OPEN = re.compile(r"<([A-Za-z_][A-Za-z0-9_.-]*)>")   # Qwen4's shorthand: <P>V</P> for a declared parameter
_FUNC_NAME = re.compile(r"<function=([^\s<>/]+)")          # the name token after `<function=` (a `>` may never come)


def _bool_text(value: str):
    """A boolean parameter's text as a bool: `true`/`false` in any case (a model writes `True` and the JSON
    decoding that follows would otherwise hand the client the string, which boolean parameters reject)."""
    lv = value.strip().lower()
    return (lv == "true") if lv in ("true", "false") else None


# ------------------------------------------------------------------------------------------------ lenient JSON recovery
# Ported from Strata's terminal/serve/frontend.py (MIT): a model that writes a tool call it then loses to a token
# cap, a trailing comma, single quotes or Python spellings must not lose the call (or leak its markup as text).
_JSON_FENCE = re.compile(r"```[ \t]*(?:json)?[ \t]*\r?\n\s*", re.I)
LENIENT_MAX = 1 << 20           # the longest value lenient_json will try (it is a python loop)


class _Lenient:
    """A JSON reader for the slips a model makes inside an array or object argument (#4427): a trailing or doubled comma,
    single quotes and Python's True/False/None, a bare string between two members of an object (`"status": "pending",
    "in_progress", "pending": false`), brackets left open at the end, extra closers at the end.  It is only asked about
    text json.loads has refused.  It never guesses at a value: a string cut short, an unknown word, a missing colon
    after a key, anything else raises ValueError."""

    _WORDS = {"true": True, "false": False, "null": None, "True": True, "False": False, "None": None}
    _ESC = {'"': '"', "'": "'", "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
    _TOKEN = re.compile(r"[^\s,\]}:]+")

    def __init__(self, text: str):
        self.s, self.i = text, 0
        self.cut_ok = False        # cut_arguments: a string the text ends inside is returned as far as it goes (and `cut` says so)
        self.cut = False

    def peek(self) -> str:
        s, n = self.s, len(self.s)
        while self.i < n and s[self.i] in " \t\r\n":
            self.i += 1
        return s[self.i:self.i + 1]

    def string(self) -> str:
        s, q = self.s, self.s[self.i]
        self.i += 1
        out = []
        while self.i < len(s):
            c = s[self.i]
            if c == q:
                self.i += 1
                return "".join(out)
            if c == "\\":
                self.i += 1
                e = s[self.i:self.i + 1]
                if self.cut_ok and (not e or (e == "u" and len(s) - self.i - 1 < 4 and re.fullmatch(r"[0-9a-fA-F]*", s[self.i + 1:]))):
                    self.i = len(s)                 # cut inside an escape: the half escape is not text
                    self.cut = True
                    return "".join(out)
                if e == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", s[self.i + 1:self.i + 5]):
                    out.append(chr(int(s[self.i + 1:self.i + 5], 16)))
                    self.i += 5
                    continue
                if e not in self._ESC:
                    raise ValueError("bad escape")
                out.append(self._ESC[e])
            else:
                out.append(c)
            self.i += 1
        if self.cut_ok:
            self.cut = True
            return "".join(out)
        raise ValueError("string not closed")

    def value(self, depth: int = 0):
        if depth > 64:
            raise ValueError("too deep")
        c = self.peek()
        if c == "{":
            return self.obj(depth + 1)
        if c == "[":
            return self.arr(depth + 1)
        if c in ('"', "'"):
            return self.string()
        m = self._TOKEN.match(self.s, self.i)
        if not m:
            raise ValueError("no value")
        self.i = m.end()
        if m.group() in self._WORDS:
            return self._WORDS[m.group()]
        return json.loads(m.group())            # a number, or ValueError

    def obj(self, depth: int):
        self.i += 1
        out: dict = {}
        while True:
            c = self.peek()
            if not c or c == "}":               # (no closer: the brackets were left open at the end)
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            if c not in ('"', "'"):
                raise ValueError("object member")
            key = self.string()
            if self.peek() == ":":
                self.i += 1
                out[key] = self.value(depth)
            elif self.peek() not in (",", "}", ""):     # a bare string where a member belongs is dropped
                raise ValueError("object member")

    def arr(self, depth: int):
        self.i += 1
        out: list = []
        while True:
            c = self.peek()
            if not c or c == "]":
                self.i += 1
                return out
            if c == ",":
                self.i += 1
                continue
            out.append(self.value(depth))
            if self.peek() not in (",", "]", ""):
                raise ValueError("array element")


def lenient_json(text: str):
    """The JSON array or object `text` was meant to be, read past the slips of _Lenient; ValueError for anything else
    (and for text that is not an array or object).  Valid JSON is not its business: callers try json.loads first."""
    t = text.strip()
    m = _JSON_FENCE.match(t)
    if m:
        t = t[m.end():].rstrip()
        t = t[:-3].rstrip() if t.endswith("```") else t
    if not t.startswith(("[", "{")) or len(t) > LENIENT_MAX:
        raise ValueError("not an array or object")
    r = _Lenient(t)
    v = r.value()
    if t[r.i:].strip("]}) \t\r\n"):
        raise ValueError("text after the value")
    return v


def cut_arguments(text: str):
    """The members a call's JSON-object arguments got before the output ended inside them (a client replays what it was
    sent, and max_tokens cuts a call short), as a dict: every complete `"key": value` pair, and a string value the text
    ends inside as far as it goes.  A value that is cut short and is not a string (a number, an array, an object) and a
    cut key are left out.  {} when nothing is recoverable (`{`, `{"pa`); None when the text is not an object cut short
    (it does not start with `{` and then a key or the end: `{cut`, prose, a list).
    It reads with _Lenient, so the slips that class forgives (single quotes, a trailing comma) are forgiven here too."""
    t = text.strip()
    if not t.startswith("{") or len(t) > LENIENT_MAX:
        return None
    r = _Lenient(t)
    r.cut_ok = True
    r.i = 1
    first = r.peek()
    if first and first not in ('"', "'"):
        return None                             # `{cut`, `{malformed_json`: not a JSON object cut short, kept as text (#510)
    out: dict = {}
    while True:
        c = r.peek()
        if not c or c == "}":
            break
        if c == ",":
            r.i += 1
            continue
        if c not in ('"', "'"):
            break
        try:
            key = r.string()
            if r.cut or r.peek() != ":":
                break
            r.i += 1
            value = r.value()
        except (ValueError, RecursionError):
            break
        if r.cut:
            if isinstance(value, str):
                out[key] = value
            break
        if r.i >= len(t) and not isinstance(value, str):
            break                               # a number or word the text ends in: it may be cut
        out[key] = value
    return out


def declared_type(prop, depth: int = 0):
    """A parameter's declared JSON type(s) for coerce_value: its "type", or the union of its anyOf / oneOf
    branches' types (["boolean", "null"] for {"anyOf": [{"type": "boolean"}, {"type": "null"}]}, a nested branch
    included).  None when a branch names no type (a $ref, an open schema): the value is then read as with no schema."""
    if not isinstance(prop, dict) or depth > 8:
        return None
    t = prop.get("type")
    if t is not None:
        return t
    for key in ("anyOf", "oneOf"):
        branches = prop.get(key)
        if isinstance(branches, list) and branches:
            out = []
            for b in branches:
                bt = declared_type(b, depth + 1)
                if bt is None:
                    return None
                for x in bt if isinstance(bt, list) else [bt]:
                    if x not in out:
                        out.append(x)
            return out[0] if len(out) == 1 else out
    return None


_SKIP = object()          # coerce_value's "leave this parameter out"


def _declares(declared, kind: str) -> bool:
    return declared == kind or (isinstance(declared, list) and kind in declared)


def coerce_value(value: str, declared, notes: list | None = None):
    """A non-string parameter's text -> its value by the tool's declared type: JSON when it parses; else an array or an
    object read with lenient_json (a note says so in `notes`); else the text itself, as before.  An array or object that
    arrived as a JSON string of itself is decoded once more.  A declared non-string parameter written empty or as
    a null placeholder (null / None) is null when its type allows null, else _SKIP (left out, not sent as the text)."""
    if declared == "string" or declared == ["string"]:
        return value
    boolean = declared == "boolean" or (isinstance(declared, list) and "boolean" in declared and "string" not in declared)
    if boolean and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"         # the model's Python spelling (True / False) of a declared boolean is the boolean
    s = value.strip()
    if declared is not None and not _declares(declared, "string") and (not s or s.lower() in ("null", "none")):
        return None if _declares(declared, "null") else _SKIP
    try:
        v = json.loads(value)
    except ValueError:
        if not _declares(declared, "string"):
            # Python-form numbers JSON refuses (+10, 010, .5) are the declared integer / number
            if _declares(declared, "integer") and re.fullmatch(r"[+-]?[0-9]+", s):
                return int(s)
            if _declares(declared, "number") and re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s):
                n = float(s)
                if math.isfinite(n):
                    return n
        if not value.lstrip().startswith(("[", "{", "`")) or _declares(declared, "string"):
            return value
        try:
            v = lenient_json(value)
        except (ValueError, RecursionError):
            # cut short at the token cap inside a string: the members it still holds are the value
            # (a call the client can still run beats the raw cut text under a declared object parameter)
            v = cut_arguments(value) if declared is None or _declares(declared, "object") else None
            if v is None:
                return value
        if notes is not None:
            notes.append("a damaged JSON " + ("array" if isinstance(v, list) else "object") + " argument was read as written")
        return v
    if isinstance(v, str) and (_declares(declared, "array") or _declares(declared, "object")) and v.lstrip().startswith(("[", "{")):
        try:
            return json.loads(v)
        except ValueError:
            return coerce_value(v, declared, notes)
    return v


def declared_parameters(tools, name):
    """The parameter names a request declares for the tool `name` (the OpenAI, Anthropic and Responses tool shapes, a
    Responses namespace included): a set, empty when the tool declares none; None when the request does not declare it."""
    for t in tools if isinstance(tools, list) else ():
        if not isinstance(t, dict):
            continue
        fn = t["function"] if isinstance(t.get("function"), dict) else t
        if isinstance(t.get("tools"), list):                          # a namespace of tools
            found = declared_parameters(t["tools"], name)
            if found is not None:
                return found
        if isinstance(name, str) and name and (fn.get("name") == name or (isinstance(fn.get("name"), str) and name.endswith("." + fn["name"]))):
            schema = fn.get("parameters") or fn.get("input_schema")
            props = schema.get("properties") if isinstance(schema, dict) else None
            return set(props) if isinstance(props, dict) else set()
    return None


def tool_arguments(raw, declared=None) -> dict:
    """A call's arguments from a client's history -> the mapping the template renders (all three APIs).  A JSON object
    (as text or already parsed) is used as it is; empty is {}.  Text that starts like an object but is not valid JSON, a
    call max_tokens cut short, gives the members it still holds (cut_arguments): the model sees the call it wrote, with
    its parameters, not a parameter called "arguments" it would then write itself.  `declared` = the tool's parameter names
    (declared_parameters), None when unknown: a tool that really has a parameter "arguments" keeps the old form.
    Anything else (a list, a number, prose) is kept as text under "arguments" instead of refusing the whole
    conversation (#510)."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            value = json.loads(raw)
        except ValueError:
            if declared is None or "arguments" not in declared:
                cut = cut_arguments(raw)
                if cut is not None:
                    return cut
            return {"arguments": raw}
        return value if isinstance(value, dict) else {"arguments": raw}
    return {"arguments": json.dumps(raw, ensure_ascii=False)}


def json_tool_call(body: str, schemas: dict) -> ToolCall | None:
    """`{"name": N, "arguments": {...}}` (or "parameters", or the arguments as a JSON string) of a declared tool -> its
    call; anything else -> None.  The object may sit in a Markdown fence (```json ... ```)."""
    body = body.strip()
    m = _JSON_FENCE.match(body)
    if m:
        body = body[m.end():].rstrip()
        body = body[:-3] if body.endswith("```") else body
    try:
        obj = json.loads(body)
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or obj["name"] not in schemas:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if args is None:
        args = {}
    return ToolCall(name=obj["name"], arguments=args) if isinstance(args, dict) else None


def _arg_value(value: str, declared) -> object:
    """A parameter's text as the client gets it: as written when the schema says string, else JSON-decoded when it
    parses (numbers, booleans, objects, arrays - leniently, past slips and cut tails), else as written."""
    v = coerce_value(value, declared)
    return value if v is _SKIP else v


def _recover_value(value: str, declared=None):
    """A streamed raw (non-string) parameter value -> its value: strict JSON, then lenient JSON, then the members a
    cut object still holds, then a declared boolean's text, else the text itself."""
    try:
        return json.loads(value)
    except ValueError:
        pass
    try:
        return lenient_json(value)
    except (ValueError, RecursionError):
        pass
    cut = cut_arguments(value)
    if cut is not None:
        return cut
    if _declares(declared, "boolean"):
        b = _bool_text(value)
        if b is not None:
            return b
    return value


def call_name(body: str) -> str:
    """The tool name of a call body (the text between <tool_call> and </tool_call>), in either form."""
    body = body.strip()
    if body.startswith(FUNC_START):
        return body[len(FUNC_START):].split(">", 1)[0].strip()
    return body.split("<", 1)[0].strip()


def _qwen_name(raw: str) -> str:
    """A Qwen function name as written between `<function=` and `>`: trimmed, or "" when it cannot be a name (empty,
    or it swallowed the next tag because the `>` after the name was never written: `edit<parameter=path`)."""
    name = raw.strip()
    if not name or any(c in name for c in "<>\n\r\t "):
        return ""
    return name


def _resolve_param(pname: str, props: dict) -> str:
    """The declared parameter `pname` is, or an obvious alias of it: a model that writes `old_string` for a schema's
    `oldString` (or `filePath` for `path`, `command` for `code`) means that parameter, and sending the alias on
    loses the call at the client ("oldString: Missing key").  An exact declared name always wins; with no declared
    match the name is returned as written."""
    if not props or pname in props:
        return pname
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())
    n = norm(pname)
    matches = [k for k in props if norm(k) == n]
    if len(matches) == 1:
        return matches[0]
    if n in ("filepath", "filename", "file") and "path" in props:
        return "path"
    if n in ("command", "shell", "cmd", "script", "code"):
        for cand in ("command", "code", "cmd", "shell", "script"):
            if cand in props:
                return cand
    if n in ("code", "query", "search", "text", "keyword", "pattern") and "pattern" in props:
        return "pattern"                        # a grep called with its search text in `code`/`query`/...
    if n in ("skillid", "skillname", "skill") and "id" in props:
        return "id"                             # a skill call with its id in `skill_id`/`skill`
    if n in ("oldtext", "oldstringtext") and "oldString" in props:
        return "oldString"                      # an edit called with `oldText` for `oldString`
    if n in ("newtext", "newstringtext") and "newString" in props:
        return "newString"
    return pname


def _edit1(a: str, b: str) -> bool:
    """True when `a` and `b` are within one edit (a substitution, insertion or deletion) of each other."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) <= 1
    if la > lb:                                     # b is the shorter: one character of a is extra
        a, b, la, lb = b, a, lb, la
    i = j = 0
    while i < la and j < lb:
        if a[i] == b[j]:
            i += 1
        j += 1
        if j - i > 1:
            return False
    return i == la


def _schema_tool_name(name: str, schema) -> str:
    """`name` in the schema's own case when the two differ only by case (`Edit` for `edit`): clients dispatch on the
    exact declared name, so the model's casing must not lose the call either."""
    want = (schema or {}).get("name") if isinstance(schema, dict) else None
    if not want:
        return name
    want = str(want)
    return want if name.casefold() == want.casefold() or _edit1(name.casefold(), want.casefold()) or \
        (len(name) >= 3 and want.casefold().startswith(name.casefold())) else name


class MalformedToolCall(ValueError):
    """A call body that does not parse.  The message (what the client sees) keeps its first 80 characters; `body` is the
    whole of it, for the server's log: a thinking budget that cuts a call off mid-way is read from the end (#613)."""

    def __init__(self, body: str):
        super().__init__("malformed tool call: " + body[:80])
        self.body = body


def parse_tool_call(body: str, schema: dict | None = None, schemas: dict | None = None) -> ToolCall:
    """A call body -> ToolCall, in GLM's form (`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`, what GLM-5.x
    writes: issue #5), Qwen's (`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>`), or a JSON
    object (`{"name": N, "arguments": {...}}`, fenced or not, of a declared tool in `schemas`).  Values are
    JSON-decoded when the tool's schema says the parameter is not a string (or, without a schema, when they parse as
    JSON objects/arrays/numbers/booleans); damaged or cut values are read leniently (lenient_json/cut_arguments)."""
    body = body.strip()
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    if body.startswith(("{", "`")):
        known = schemas
        if known is None:
            known = {schema["name"]: schema} if isinstance(schema, dict) and isinstance(schema.get("name"), str) else {}
        got = json_tool_call(body, known)
        if got is not None:
            got.name = _schema_tool_name(got.name, (known or {}).get(got.name))
            got.arguments = {_resolve_param(k, props): v for k, v in got.arguments.items()} if props else got.arguments
            return got
    if not body.startswith(FUNC_START):
        name = call_name(body)
        rest = body[len(body.split("<", 1)[0]):]
        if not name or not (rest == "" or rest.lstrip().startswith(ARG_KEY)):
            raise MalformedToolCall(body)
        args = {}
        while ARG_KEY in rest:
            rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
            end = rest.find(ARG_KEY_END)
            if end < 0:
                raise MalformedToolCall(body)
            key, rest = rest[:end].strip(), rest[end + len(ARG_KEY_END):]
            v0 = rest.find(ARG_VAL)
            if v0 < 0 or rest[:v0].strip():
                raise MalformedToolCall(body)
            rest = rest[v0 + len(ARG_VAL):]
            end = rest.find(ARG_VAL_END)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
            key = _resolve_param(key, props)
            v = coerce_value(value, declared_type(props.get(key)))
            if v is not _SKIP:
                args[key] = v
        return ToolCall(name=_schema_tool_name(name, schema), arguments=args)
    if ">" not in body:
        raise MalformedToolCall(body)
    name = _qwen_name(body[len(FUNC_START):body.index(">")])
    if name:
        name = _schema_tool_name(name, schema)
        rest = body[body.index(">") + 1:]
    else:
        # The `>` after the name was never written (`<function=read\n</parameter>\n<parameter=path>...`): the
        # name is the token after `=`, and the parameters still follow intact - read them from the first one.
        m = _FUNC_NAME.match(body)
        p = body.find("<parameter=", len(FUNC_START)) if m else -1
        if not m or p < 0:
            raise MalformedToolCall(body)            # no name, or nothing salvageable after it
        name = _schema_tool_name(m.group(1), schema)
        rest = body[p:]
    args = {}
    while True:
        rest = rest.lstrip()
        if not rest or rest.startswith("</function>") or rest.startswith("</tool_call>"):
            break                                   # the call ended (or the body did)
        if rest.startswith("<parameter="):
            rest = rest[len("<parameter="):]
            close = rest.find(">")
            if close < 0 or "<" in rest[:close]:     # an unclosed <parameter= tag: malformed (#706)
                raise MalformedToolCall(body)
            pname = rest[:close]
            key = _resolve_param(pname, props)
            rest = rest[close + 1:]
            # the value ends at </parameter>; a model that closes with the parameter's own name
            # (`<parameter=oldString>...</oldString>`) is read the same way
            ends = [(rest.find(tag), len(tag)) for tag in ("</parameter>", "</" + pname + ">")]
            ends = [(i, n) for i, n in ends if i >= 0]
            if ends:
                end, size = min(ends)
                value, rest = rest[:end], rest[end + size:]
            else:
                value, rest = rest, ""
        else:
            # <NAME>value</NAME> for a parameter the schema declares: the model's shorthand for
            # <parameter=NAME>value</parameter> (Qwen4 wrote it for every parameter after the first)
            m = _SHORT_OPEN.match(rest)
            pname = m.group(1) if m else ""
            key = _resolve_param(pname, props) if pname else ""
            if not pname or key not in props:
                raise MalformedToolCall(body)        # unknown markup: never send a half-parsed call
            rest = rest[m.end():]
            close_tag = "</" + pname + ">"
            end = rest.find(close_tag)
            if end < 0:
                raise MalformedToolCall(body)        # an unclosed shorthand value
            value, rest = rest[:end], rest[end + len(close_tag):]
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        v = coerce_value(value, declared_type(props.get(key)))
        if v is not _SKIP:
            args[key] = v
    return ToolCall(name=name, arguments=args)


DSML = "｜DSML｜"
_DSML_ATTR = re.compile(r'(\w+)="([^"]*)"')


class DsmlRewriter:
    """DeepSeek-V4.1's tool calls (DSML: `<｜DSML｜ calls>` around `<｜DSML｜ invoke name="N">` blocks of
    `<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>`) rewritten, as they stream, into GLM's form
    (`<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`) for OutputParser.  A tag split across
    deltas is held until it is whole; the whitespace between the tags of a calls block is dropped.  A value is passed
    as written; string="true" is JSON-quoted so the parser preserves the model's
    string-vs-JSON flag independently of the tool's schema."""

    def __init__(self):
        self.buf = ""
        self.in_calls = self.in_param = False
        self.parameter_text = ""
        self.parameter_string = False

    @staticmethod
    def _esc(s: str) -> str:
        """s as JSON string content - character by character, so pieces of a value escape to the whole's escape
        (issue #403) - with `<` as \\u003c (see _tag)."""
        return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")

    CLOSER = "</" + DSML + " parameter>"    # the only structural token inside a value

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            if self.in_param:
                # Inside a parameter value the only structural token is the complete closing tag - the
                # reference decoder's rule (it reads until that exact token). A "<" in the value is
                # argument data (a literal DSML tag, or a partial closer prefix): scanning for tags here
                # let a value ending in "</｜DSML｜ para" glue onto the real closing tag and swallow the
                # whole rest of the call into the argument.
                i = self.buf.find(self.CLOSER)
                if i < 0:
                    hold = max((n for n in range(1, min(len(self.CLOSER), len(self.buf)) + 1)
                                if self.buf.endswith(self.CLOSER[:n])), default=0)
                    if len(self.buf) > hold:            # a suffix that may still grow into the closer: held
                        out.append(self._plain(self.buf[:len(self.buf) - hold]))
                        self.buf = self.buf[len(self.buf) - hold:]
                    break
                if i:
                    out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i + len(self.CLOSER):]
                out.append(self._close())
                continue
            i = self.buf.find("<")
            if i < 0:
                out.append(self._plain(self.buf))
                self.buf = ""
                break
            if i > 0:
                out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i:]
            opener = next((o for o in ("<" + DSML, "</" + DSML) if self.buf.startswith(o)), None)
            if opener is None:
                if any(o.startswith(self.buf) for o in ("<" + DSML, "</" + DSML)):
                    break                                   # could still become a tag: hold it
                out.append(self._plain("<"))
                self.buf = self.buf[1:]
                continue
            j = self.buf.find(">")
            if j < 0:
                break                                       # the tag is not whole yet
            tag, self.buf = self.buf[:j + 1], self.buf[j + 1:]
            out.append(self._tag(tag, opener.startswith("</"), tag[len(opener):-1]))
        return "".join(out)

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        return self._plain(rest)

    def _close(self) -> str:
        """The parameter's closing tag: end the value - a streamed string's closing quote (its pieces went
        out as they were written), or a raw value whole, escaped (see _tag)."""
        self.in_param = False
        if self.parameter_string:
            self.parameter_text = ""
            return '"' + ARG_VAL_END
        value = self.parameter_text.replace("<", "\\u003c")
        self.parameter_text = ""
        return value + ARG_VAL_END

    def _plain(self, s: str) -> str:
        if self.in_param:
            if self.parameter_string:    # a string value goes out as it is written (issue #403: a long file's
                return self._esc(s)      # content held to its closing tag left clients without data for minutes)
            self.parameter_text += s
            return ""
        return "" if self.in_calls and not self.in_param and not s.strip() else s

    def _tag(self, tag: str, closing: bool, body: str) -> str:
        kind = body.split(None, 1)[0] if body.strip() else ""
        if self.in_param and not (closing and kind == "parameter"):
            # Like the reference decoder, only the parameter's closing tag is
            # structural here. Other DSML tags can be literal argument data.
            return self._plain(tag)
        attrs = dict(_DSML_ATTR.findall(body))
        if kind == "calls":
            self.in_calls = not closing
            return ""
        if kind == "invoke":
            return "</tool_call>" if closing else CALL_START + attrs.get("name", "")
        if kind == "parameter":
            self.in_param = not closing
            if closing:
                # A JSON string can contain a literal legacy parser delimiter
                # (e.g. a tool writing an XML example). JSON's Unicode escape
                # keeps those values intact across this internal rewrite.
                # (a string value: its quotes around the pieces _plain sent as they came)
                value = '"' if self.parameter_string else self.parameter_text.replace("<", "\\u003c")
                self.parameter_text = ""
                return value + ARG_VAL_END
            self.parameter_string = attrs.get("string") == "true"
            self.parameter_text = ""
            return ARG_KEY + attrs.get("name", "") + ARG_KEY_END + ARG_VAL + ('"' if self.parameter_string else "")
        return tag


MINIMAX_NS = "]<]minimax[>["
MM_THINK, MM_THINK_END = "<mm:think>", "</mm:think>"
THINK_AGAIN = "\x00think\x00"   # MinimaxRewriter -> OutputParser: a reasoning block opens (never in model text)


def may_be_string(schema, defs: dict | None = None, seen: frozenset = frozenset()) -> bool:
    """Whether a JSON schema admits a string (llama.cpp's common_chat_schema::may_be_string): "type" "string" or a
    list holding it, an anyOf / oneOf with such an alternative, an allOf whose every constraining part admits one, a
    string enum value or const, a "$ref" into defs (a cycle: no).  A schema without a type admits anything and is not
    taken as a string - its value is read as JSON when it parses."""
    if not isinstance(schema, dict):
        return False
    t = schema.get("type")
    if t == "string" or (isinstance(t, list) and "string" in t):
        return True
    for key in ("anyOf", "oneOf"):
        if any(may_be_string(s, defs, seen) for s in schema.get(key) or []):
            return True
    parts = [s for s in schema.get("allOf") or [] if isinstance(s, dict) and s]
    if parts and all(may_be_string(s, defs, seen) for s in parts):
        return True
    if any(isinstance(v, str) for v in schema.get("enum") or []) or isinstance(schema.get("const"), str):
        return True
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref not in seen:
        name = ref.rsplit("/", 1)[-1]
        return may_be_string((defs or {}).get(name), defs, seen | {ref})
    return False


class MinimaxRewriter:
    """MiniMax-M3.1's output rewritten, as it streams, into what OutputParser reads (DeepSeek's path: GLM's tool-call
    form with JSON values).  `<mm:think>` opens reasoning: THINK_AGAIN for the parser, which drops it while it is
    in the reasoning already and goes back into it after an answer part (MiniMax thinks again between tool calls and
    text: that is reasoning, not answer text); `</mm:think>` is </think>.  Tool calls - `NS<tool_call>` around `NS<invoke name="N">` blocks of `NS<K>V NS</K>` (NS =
    ]<]minimax[>[), a value that holds `NS<k>` elements being an object (or, all `item`, an array) - become
    `<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` with V JSON: a string parameter (the
    tool's schema admits a string: may_be_string, a nullable string or a union with one included) JSON-quoted piece
    by piece as it streams, any other value whole at its end (a nested one as the object / array it spells, a plain
    one as JSON when it parses - a number, a boolean - else as a string).  A tag split across deltas is held until it
    is whole."""

    MARKS = (MINIMAX_NS, MM_THINK, MM_THINK_END)

    def __init__(self, tools: list[dict] | None = None):
        self.types = {}
        for t in tools or []:
            f = t.get("function", t)
            params = f.get("parameters") or {}
            props = params.get("properties") or {}
            defs = {**(params.get("definitions") or {}), **(params.get("$defs") or {})}
            self.types[f.get("name")] = {k: may_be_string(v, defs) for k, v in props.items()}
        self.buf = ""
        self.in_calls = False
        self.call = None             # the invoke's tool name
        self.key = None              # the parameter whose value is being read
        self.depth = 0
        self.vtext = ""
        self.vstring = self.vnested = False

    @staticmethod
    def _esc(s: str) -> str:
        return json.dumps(s, ensure_ascii=False)[1:-1].replace("<", "\\u003c")

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [i for i in (self.buf.find(m) for m in self.MARKS) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._plain(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i = min(hits)
            if i:
                out.append(self._plain(self.buf[:i]))
                self.buf = self.buf[i:]
            if self.buf.startswith(MM_THINK) or self.buf.startswith(MM_THINK_END):
                end = self.buf.startswith(MM_THINK_END)
                tag = MM_THINK_END if end else MM_THINK
                self.buf = self.buf[len(tag):]
                out.append(self._plain(tag) if self.key is not None else ("</think>" if end else THINK_AGAIN))
                continue
            rest = self.buf[len(MINIMAX_NS):]
            if not rest:
                break                                   # what follows the namespace token: not here yet
            if not rest.startswith("<"):
                out.append(self._plain(MINIMAX_NS))
                self.buf = rest
                continue
            j = rest.find(">")
            if j < 0:
                break                                   # the tag is not whole yet
            tag, self.buf = rest[:j + 1], rest[j + 1:]
            out.append(self._tag(tag))
        return "".join(out)

    def finish(self) -> str:
        rest, self.buf = self.buf, ""
        out = self._plain(rest)
        if self.key is not None:
            out += self._close_value()
        if self.call is not None:
            out += "</tool_call>"
            self.call = None
        return out

    def _plain(self, s: str) -> str:
        if not s:
            return ""
        if self.key is not None:
            if self.vstring and not self.vnested:
                return self._esc(s)
            self.vtext += s
            return ""
        if self.in_calls:
            return ""                                   # (between the calls' tags: whitespace)
        return s

    def _tag(self, tag: str) -> str:
        closing = tag.startswith("</")
        body = tag[2:-1] if closing else tag[1:-1]
        name = body.split(None, 1)[0] if body.strip() else ""
        if self.key is not None:                         # inside a value: only its own closing tag ends it
            if closing and name == self.key and self.depth == 0:
                return self._close_value()
            if self.vstring:
                return self._esc(MINIMAX_NS + tag)       # (a string: the tags are its text)
            self.depth += -1 if closing else 1
            self.vnested = True
            self.vtext += MINIMAX_NS + tag
            return ""
        if name == "tool_call":
            self.in_calls = not closing
            return ""
        if name == "invoke":
            if closing:
                self.call = None
                return "</tool_call>"
            m = re.search(r'name="([^"]*)"', body)
            self.call = m.group(1) if m else ""
            return "<tool_call>" + self.call
        if self.call is not None and not closing:
            self.key, self.depth, self.vtext, self.vnested = name, 0, "", False
            self.vstring = (self.types.get(self.call) or {}).get(name) is True
            return "<arg_key>" + name + "</arg_key><arg_value>" + ('"' if self.vstring else "")
        return self._plain(MINIMAX_NS + tag)

    def _close_value(self) -> str:
        if self.vstring:
            v = '"'
        elif self.vnested:
            v = json.dumps(self._parse(self.vtext), ensure_ascii=False).replace("<", "\\u003c")
        else:
            v = json.dumps(self._scalar(self.vtext), ensure_ascii=False).replace("<", "\\u003c")
        self.key = None
        return v + "</arg_value>"

    @staticmethod
    def _scalar(text: str):
        t = text.strip()
        if t in ("true", "false", "null") or re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", t):
            return json.loads(t)
        return text

    def _parse(self, text: str):
        """The XML a nested value spells (NS<k>..NS</k> elements) -> an object, or an array when every one is `item`;
        text without elements -> a scalar."""
        items, pos, open_tag = [], 0, MINIMAX_NS + "<"
        while True:
            a = text.find(open_tag, pos)
            if a < 0:
                break
            b = text.find(">", a + len(open_tag))        # (past the namespace token's own '>')
            if b < 0:
                break
            name = text[a + len(open_tag):b]
            if name.startswith("/"):
                pos = b + 1
                continue
            # its matching close, past nested elements of the same name
            depth, k, close, opener = 1, b + 1, MINIMAX_NS + "</" + name + ">", MINIMAX_NS + "<" + name + ">"
            while depth:
                c, o = text.find(close, k), text.find(opener, k)
                if c < 0:
                    c = len(text)
                    depth = 0
                    break
                if 0 <= o < c:
                    depth, k = depth + 1, o + len(opener)
                else:
                    depth, k = depth - 1, c + len(close)
            inner = text[b + 1:c]
            items.append((name, self._parse(inner)))
            pos = c + len(close)
        if not items:
            return self._scalar(text)
        if all(n == "item" for n, _ in items):
            return [v for _, v in items]
        return {n: v for n, v in items}


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 dsml: bool = False, strict_tools: bool = False, single_tool: bool = False, minimax: bool = False,
                 token_only_end: bool = False):
        self.state = "reasoning" if thinking else "content"
        # token_only_end: the vocabulary has the end of thinking as a token (DeepSeek's), so only that token closes the
        # reasoning - the text "</think>" in it does not (a model that quotes the tag while it talks about it, as in
        # the server's own code, would have its reasoning cut there and spill into the answer).  The server closes it
        # through close_reasoning(), at the token.  A template that spells the end as text (GLM's, Qwen's) keeps the
        # text search.
        self.token_only_end = token_only_end
        # DeepSeek-V4.1's tool calls, read as GLM's (DsmlRewriter); MiniMax-M3.1's the same way (MinimaxRewriter):
        # both send JSON values, so the parser takes them without the tools' schemas
        self.dsml = DsmlRewriter() if dsml else MinimaxRewriter(tools) if minimax else None
        self.buf = ""
        self._call_resume = 0        # where the CALL_END search in call state resumes (see _feed)
        self.lead = False
        # the declared schemas are kept for every form, DSML/MiniMax included: they are what lets a
        # near-miss tool name (Edit for edit) and a parameter alias (filePath for path) resolve to the
        # declared tool instead of reaching the harness undeclared (llama.cpp resolves names against
        # the same list; an empty map here silently disabled both for those templates)
        self.schemas = {t.get("name"): t for t in tools or [] if isinstance(t, dict) and t.get("name")}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        self.strict_tools, self.single_tool, self.finished = strict_tools, single_tool, False
        # the answer text that has gone out, followed to tell a call from a quoted one (Strata #1058): the open code
        # fence, the current line, and the backticks of the current paragraph
        self.fence, self.line, self.ticks = "", "", 0
        self.malformed: list[str] = []   # the bodies of calls that did not parse (#613), for the server's log
        self._reset_scan()

    def _track(self, text: str) -> str:
        """Follow answer text that goes out (see fence above).  Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence * 3):
                        self.fence = ""
                elif s[:3] in ("```", "~~~") and (s[0] * 3) not in s[3:]:
                    self.fence = s[0]
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks += line.count("`")
            else:
                self.line += part
        return text

    def _in_code(self) -> bool:
        """The answer so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or (self.ticks + self.line.count("`")) % 2 == 1

    def in_code_after(self, text: str) -> bool:
        """Would `text` - the text held back from the stop-marker scan, which has not been fed yet - leave the next
        character inside code?  The scan runs before feed(), so _in_code() alone is the state before this piece.  Tracks
        it on a copy of the state and restores (the answer's own tracking sees the text only in feed)."""
        snap = (self.fence, self.line, self.ticks)
        try:
            self._track(text)
            return self._in_code()
        finally:
            self.fence, self.line, self.ticks = snap

    @property
    def call_opened(self) -> bool:
        """A tool call is being read (its body): inside one, even quoted markers are the call's text."""
        return self.state == "call"

    def _reset_scan(self):
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.skey = ""               # the parameter whose value is being streamed (for its declared type)
        self.glm = False             # the call is in GLM's form (NAME<arg_key>..), not Qwen's (<function=NAME>..)
        self.vend = "</parameter>"   # what ends the value being streamed
        self.vend_alt = None         # ... and the parameter's own close tag (`</oldString>` after `<parameter=oldString>`)

    def _schema_for(self, name: str):
        """The declared schema for `name`: exact, or the one declared tool _tool_name resolves it to."""
        return self.schemas.get(self._tool_name(name))

    def _tool_name(self, name: str) -> str:
        """`name` in its declared form: exact, else the unique declared name differing only by case, else (outside
        strict validation) the unique declared name it is a prefix of (`exec` for `execute` - a name weak models
        invent from other harnesses' tool lists, on every run) or within one edit - a weak model's `ggrep` for
        `grep`, written again and again, is that tool and nothing else; an undeclared name the client would reject
        anyway is the only thing this can change."""
        if name in self.schemas:
            return name
        folded = [k for k in self.schemas if isinstance(k, str) and k.casefold() == name.casefold()]
        if len(folded) == 1:
            return folded[0]
        if not self.strict_tools:
            if len(name) >= 3:
                prefixed = [k for k in self.schemas
                            if isinstance(k, str) and k.casefold().startswith(name.casefold())]
                if len(prefixed) == 1:
                    return prefixed[0]
            close = [k for k in self.schemas
                     if isinstance(k, str) and len(k) >= 3 and _edit1(name.casefold(), k.casefold())]
            if len(close) == 1:
                return close[0]
        return name

    def _start_call(self, name: str, out: list, args) -> None:
        name = self._tool_name(name)
        self.scall = ToolCall(name=name, arguments={})
        if self.dsml is not None and "::" in name:
            self.scall.namespace = name.split("::", 1)[0]
        props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        self.sdeclared = {k: declared_type(v) for k, v in props.items()}
        out.append(Event("tool_start", call=self.scall))
        args("{")

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                lead = rest.lstrip()
                if not lead or FUNC_START.startswith(lead):
                    return out          # which form it is: not known yet
                if lead.startswith(FUNC_START):
                    a = rest.find(FUNC_START)
                    b = rest.find(">", a + len(FUNC_START))
                    name = _qwen_name(rest[a + len(FUNC_START):b]) if b >= 0 else ""
                    if not name:
                        # the `>` after the name was never written: salvage the name token and resume at the
                        # first `<parameter=` (the parameters still follow intact), or wait for more text
                        m = _FUNC_NAME.match(rest[a:])
                        p = rest.find("<parameter=", a) if m else -1
                        if not m or p < 0:
                            return out
                        self._start_call(m.group(1), out, args)
                        self.sp += p
                        self.ss = "between"
                        continue
                    self._start_call(name, out, args)
                    self.sp += b + 1
                    self.ss = "between"
                else:
                    # GLM: the name runs to the first tag (or the line's end); until one has arrived it may go on
                    b = min((i for i in (rest.find("<"), rest.find("\n", len(rest) - len(lead))) if i >= 0),
                            default=-1)
                    if b < 0 or not rest[:b].strip():
                        return out      # (no name before a tag: malformed - the whole call's parse says so)
                    self._start_call(rest[:b].strip(), out, args)
                    self.sp += b
                    self.glm, self.vend, self.ss = True, ARG_VAL_END, "between"
            elif self.ss == "between" and self.glm:
                stripped = rest.lstrip()
                if not stripped.startswith(ARG_KEY):
                    return out          # the next pair still arriving (or the call's end: the caller closes it)
                k1 = stripped.find(ARG_KEY_END)
                if k1 < 0:
                    return out
                after = stripped[k1 + len(ARG_KEY_END):]
                v0 = len(after) - len(after.lstrip())
                if not after[v0:].startswith(ARG_VAL):
                    return out
                pname = stripped[len(ARG_KEY):k1].strip()
                pname = _resolve_param(pname, self.sdeclared)
                self.skey = pname
                args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                self.sfirst = False
                self.sp += (len(rest) - len(stripped)) + k1 + len(ARG_KEY_END) + v0 + len(ARG_VAL)
                if _declares(self.sdeclared.get(pname), "string"):
                    args('"')
                    self.ss, self.sval_started = "str", True     # GLM's values are written as they are
                elif self.dsml is not None:   # DeepSeek's: a string="true" value arrives JSON-quoted, piece by piece
                    self.ss, self.sval_started = "jstr", False
                else:
                    self.ss = "raw"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    key = _resolve_param(pname, self.sdeclared)
                    self.skey = key
                    args(("" if self.sfirst else ",") + json.dumps(key) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.vend, self.vend_alt = "</parameter>", "</" + pname + ">"
                    if _declares(self.sdeclared.get(key), "string"):
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    m = _SHORT_OPEN.match(stripped)     # <NAME> for a parameter the schema declares
                    pname = m.group(1) if m else ""
                    key = _resolve_param(pname, self.sdeclared) if pname else ""
                    if not pname or key not in self.sdeclared:
                        return out          # a tag still arriving (or trailing text): wait
                    self.skey = key
                    args(("" if self.sfirst else ",") + json.dumps(key) + ":")
                    self.sfirst = False
                    self.sp += m.end()
                    self.vend, self.vend_alt = "</" + pname + ">", None
                    if _declares(self.sdeclared.get(key), "string"):
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end, size = self._value_end(rest)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n") and not self.glm:
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + size
                    self.ss = "between"
                    continue
                safe = len(rest) - self._hold(rest, self._value_tags())
                if safe > 0 and rest[safe - 1] == "\n" and not self.glm:   # may be the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "jstr":
                # DsmlRewriter's value: JSON string content between quotes as it is written (its closing quote comes
                # with the end tag), or a string="false" value whole.  A value that is not complete yet is a string's:
                # its pieces go out as they are (issue #403); one that arrives complete takes the raw path.
                end, size = self._value_end(rest)
                if end >= 0 and self.sval_started:
                    args(rest[:end])                 # (its last piece and the closing quote)
                    self.sp += end + size
                    self.ss = "between"
                    continue
                if end >= 0:
                    self.ss = "raw"
                    continue
                if not rest or (not self.sval_started and rest[0] != '"'):
                    return out                       # (a string="false" value: complete at its end tag)
                args(rest)
                self.sp += len(rest)
                self.sval_started = True
                return out
            elif self.ss == "raw":
                end, size = self._value_end(rest)
                if end < 0:
                    return out
                value = rest[:end]
                if not self.glm:
                    if value.startswith("\n"):
                        value = value[1:]
                    if value.endswith("\n"):
                        value = value[:-1]
                v = _recover_value(value, self.sdeclared.get(self.skey))
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + size
                self.ss = "between"
            else:
                return out

    def _value_tags(self) -> tuple[str, ...]:
        """The tags that end the value being streamed."""
        return (self.vend, self.vend_alt) if self.vend_alt else (self.vend,)

    def _value_end(self, rest: str) -> tuple[int, int]:
        """Where the value being streamed ends: (index, tag length) of the earliest end tag, or (-1, 0)."""
        best = (-1, 0)
        for tag in self._value_tags():
            i = rest.find(tag)
            if i >= 0 and (best[0] < 0 or i < best[0]):
                best = (i, len(tag))
        return best

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str" or (self.ss == "jstr" and self.sval_started):
            tail += '"'
        elif self.ss in ("raw", "jstr"):
            v = _recover_value(self.buf[self.sp:].strip("\n"), self.sdeclared.get(self.skey))
            tail += json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else json.dumps(v)
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def close_reasoning(self) -> list[Event]:
        """The model's end-of-thinking token arrived: the reasoning ends there (token_only_end parsers; a text template
        closes its own through the text).  Returns the events this close makes, if any."""
        if self.state != "reasoning" or self.finished:
            return []
        out = [Event("reasoning", self.buf)] if self.buf else []
        self.buf = ""
        self.state, self.lead = "content", True
        self.fence, self.line, self.ticks = "", "", 0
        return out

    def feed(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        if self.dsml is not None:
            delta = self.dsml.feed(delta)
        return self._feed(delta)

    def _feed(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state != "content" and THINK_AGAIN in self.buf:
                self.buf = self.buf.replace(THINK_AGAIN, "")    # (already reasoning; in a call: not an opening)
            if self.state == "reasoning":
                if self.token_only_end:
                    if self.buf:
                        out.append(Event("reasoning", self.buf))
                        self.buf = ""
                    return out
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
            elif self.state == "content":
                if self.lead and self.dsml is None:              # legacy GLM/Qwen newline policy
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                m = self.buf.find(THINK_AGAIN)
                if m >= 0 and CALL_START not in self.buf[:m]:
                    # MiniMax thinks again after an answer part: what follows is reasoning until its next </think>
                    text = self.buf[:m].rstrip("\n")
                    if text:
                        out.append(Event("content", self._track(text)))
                    self.buf, self.state = self.buf[m + len(THINK_AGAIN):], "reasoning"
                    continue
                i = self.buf.find(CALL_START)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # Strata #1058: a <tool_call> inside a code fence or inline code of the answer is a quoted example -
                # text, never a call (an example `rm -rf` must not run).  The text before it decides, so streamed and
                # whole outputs agree; one at the top level, mid-sentence too, is a call as before.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_code = self._in_code()
                self.fence, self.line, self.ticks = snap
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if self.dsml is not None:
                    prefix = self.buf[:i]
                    if prefix.endswith("\n\n"):
                        prefix = prefix[:-2]
                    if prefix:
                        out.append(Event("content", self._track(prefix)))
                elif i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
                self._call_resume = 0
            else:
                # the body accumulates in buf until the call closes, so searching from 0 every
                # delta is O(body) per token.  In call state buf only grows, and a failed search over
                # L chars rules out every start position up to L - len(CALL_END): resume there.
                i = self.buf.find(CALL_END, self._call_resume)
                if i < 0:
                    self._call_resume = max(0, len(self.buf) - len(CALL_END) + 1)
                complete = True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        out += self._scan()
                        if self.strict_tools and self.scall is not None:
                            if self.glm:
                                complete = self.ss == "between" and not self.buf[self.sp:].strip()
                            else:
                                complete = self.ss == "done" and not self.buf[self.sp:].strip()
                        if complete or not self.strict_tools:
                            out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(CALL_END):]
                try:
                    call = parse_tool_call(body, self._schema_for(call_name(body)), self.schemas)
                except MalformedToolCall as e:
                    # a call that does not parse never fails the whole answer (#613: 24K tokens lost to one): one
                    # already announced goes out as written so far, marked incomplete (as one the output ended
                    # inside); one that never got that far is the answer's text, as the model wrote it.  `malformed`
                    # keeps the body for the server's log
                    self.malformed.append(e.body)
                    if self.scall is not None:
                        rest, self.buf = self.buf, body          # (_close_scan reads the body's unscanned rest)
                        out += self._close_scan()
                        self.buf = rest
                        out.append(Event("tool_call", call=self.scall, complete=False))
                    else:
                        out.append(Event("content", self._track(CALL_START + body + CALL_END)))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.dsml is not None and "::" in call.name:
                    call.namespace = call.name.split("::", 1)[0]
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call, complete=complete))
                self._reset_scan()
                self.state, self.lead = "content", True
                if self.single_tool and complete:
                    self.buf, self.finished = "", True
                    return out

    def finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        if self.finished:
            return []
        out = self._feed(self.dsml.finish()) if self.dsml is not None else []
        if self.finished:
            return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if not self.strict_tools:
                out += self._close_scan()
            out.append(Event("tool_call", call=self.scall, complete=not self.strict_tools))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "call" and not self.strict_tools:
            try:
                call = parse_tool_call(self.buf, self._schema_for(call_name(self.buf)), self.schemas)
            except MalformedToolCall:
                pass
            else:
                out.append(Event("tool_call", call=call, complete=False))
                self.buf = ""
                self._reset_scan()
                return out
        if self.buf:
            if self.strict_tools and self.state == "call":
                out.append(Event("tool_incomplete", complete=False))
                self.buf = ""
                return out
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else CALL_START + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
