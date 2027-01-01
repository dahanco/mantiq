"""serve/web_search.py and its server wiring: the Web Search toggle's CPU-only search.

No network: providers are monkeypatched, and the tool loop runs against a stub Service whose run() writes one
web_search call and then answers.  The points that matter: results are capped (2000 chars, 4 snippets) however
much a provider returns, a failed search is [] / "error:" text (never an exception into a chat), the snippets
land in the latest user message, and the model's own web_search call is executed by run_with_mcp.
"""
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import web_search as ws
from serve.frontend import Event, ToolCall


def results(n=4, snippet="word " * 40):
    return [ws.SearchResult(f"Title {i}", f"https://example.com/{i}", f"{snippet}{i}") for i in range(1, n + 1)]


# ------------------------------------------------------------------------------------------------ formatting
def test_format_caps_total_chars_and_keeps_urls():
    text, truncated = ws.format_results(results(4, snippet="x" * 2000), "some query")
    assert len(text) <= ws.MAX_TOTAL_CHARS
    assert truncated
    assert "https://example.com/1" in text


def test_format_under_cap_is_not_truncated():
    text, truncated = ws.format_results(results(2, snippet="short"), "q")
    assert not truncated
    assert "[1] Title 1" in text and "[2] Title 2" in text


def test_search_caps_results():
    assert len(ws._clean_results(results(9), 4)) == 4


def test_clean_results_dedupes_and_drops_junk():
    raw = [{"title": "A", "url": "https://a.test", "snippet": "s"},
           {"title": "A again", "url": "https://a.test", "snippet": "s"},
           {"title": "", "url": "", "snippet": ""}, "junk"]
    out = ws._clean_results(raw, 4)
    assert [r.url for r in out] == ["https://a.test"]


def test_clean_text_strips_markup_and_entities():
    assert ws.clean_text("<b>Tom &amp; Jerry</b>\n  hi") == "Tom & Jerry hi"


def test_clean_results_drops_redirect_stub():
    raw = [{"title": "G", "url": "http:///url?opi=1&q=abc", "snippet": "s"},
           {"title": "Real", "url": "https://real.test/page", "snippet": "s"}]
    assert [r.url for r in ws._clean_results(raw, 4)] == ["https://real.test/page"]


# ------------------------------------------------------------------------------------------------ query cleaning
def test_clean_query_strips_filler_and_appends_today():
    from datetime import date
    q = ws.clean_query("Hey, can you please tell me what the latest news is about Python 3.14?",
                       today=date(2026, 12, 31))
    assert "can you" not in q and "please" not in q and "Python 3.14" in q
    assert q.endswith("2026-12-31")


def test_clean_query_stable_question_gets_no_date():
    assert ws.clean_query("What is the capital of France?") == "the capital of France"
    assert ws.clean_query("please search for Python 3.14 release date") == "Python 3.14 release date"


# ------------------------------------------------------------------------------------------------ SearXNG provider
def test_parse_searxng_json():
    data = {"results": [{"title": "T", "url": "https://t.test", "content": "the snippet"},
                        {"title": "U", "url": "https://u.test", "snippet": "other field"}]}
    assert ws.parse_searxng_json(data) == [{"title": "T", "url": "https://t.test", "snippet": "the snippet"},
                                           {"title": "U", "url": "https://u.test", "snippet": "other field"}]


def test_searxng_provider_hits_search_json_endpoint(monkeypatch):
    seen = {}

    def fake_get(url, headers, timeout):
        seen["url"] = url
        return json_bytes({"results": [{"title": "T", "url": "https://t.test", "content": "c"}]})

    monkeypatch.setattr(ws, "_get", fake_get)
    out = ws._searxng("python 3.14", 4, 5, {"searxng_url": "http://127.0.0.1:8888/"})
    assert out == [{"title": "T", "url": "https://t.test", "snippet": "c"}]
    assert seen["url"].startswith("http://127.0.0.1:8888/search?") and "format=json" in seen["url"]


def json_bytes(obj):
    import json as _json
    return _json.dumps(obj).encode()


def test_searxng_unreachable_falls_back(monkeypatch):
    def boom(*a):
        raise OSError("connection refused")

    monkeypatch.setattr(ws, "_get", boom)
    monkeypatch.setattr(ws, "PROVIDERS", (ws._searxng,
                                          lambda q, n, t, k: [{"title": "F", "url": "https://f.test", "snippet": "s"}]))
    out = ws.search("anything", keys={"searxng_url": "http://127.0.0.1:9"}, fetch_pages=False)
    assert [r.url for r in out] == ["https://f.test"]


def test_provider_settings_from_config_and_env(monkeypatch):
    monkeypatch.delenv("SEARXNG_URL", raising=False)
    monkeypatch.delenv("MNTQ_SEARXNG_URL", raising=False)
    eff = ws.provider_settings(ws.settings_from_config(
        {"web_search": {"searxng_url": "http://localhost:8888/", "provider": "Tavily", "fetch_pages": False}}))
    assert eff["searxng_url"] == "http://localhost:8888" and eff["provider"] == "tavily" and eff["fetch_pages"] is False
    assert ws.settings_from_config({"web_search": {"provider": "nope", "searxng_url": "ftp://x", "fetch_pages": "yes"}}) == {}
    monkeypatch.setenv("SEARXNG_URL", "http://127.0.0.1:9999/")
    assert ws.provider_settings({})["searxng_url"] == "http://127.0.0.1:9999"


def test_provider_selection_puts_chosen_first(monkeypatch):
    calls = []
    monkeypatch.setattr(ws, "_tavily", lambda q, n, t, k: (calls.append("tavily"),
                                                          [{"title": "TV", "url": "https://tv.test", "snippet": "s"}])[1])
    monkeypatch.setattr(ws, "_searxng", lambda q, n, t, k: (calls.append("searxng"),
                                                           [{"title": "SX", "url": "https://sx.test", "snippet": "s"}])[1])
    out = ws.search("q", keys={"provider": "tavily"}, fetch_pages=False)
    assert calls[0] == "tavily" and [r.url for r in out] == ["https://tv.test"]


# ------------------------------------------------------------------------------------------------ full-page fetching
def test_extract_readable_text_strips_blocks():
    page = ("<html><head><style>.x{}</style><script>var a=1;</script></head><body>"
            "<nav>menu links</nav><header>banner</header><main><p>Hello <b>world</b></p>"
            "<p>Second paragraph.</p></main><footer>copyright</footer></body></html>")
    text = ws.extract_readable_text(page)
    assert "Hello world" in text and "Second paragraph" in text
    assert "var a" not in text and "menu links" not in text and "copyright" not in text


def test_enrich_results_fetches_top_pages_only(monkeypatch):
    fetched = []

    def fake_fetch(url, timeout=ws.FETCH_TIMEOUT_S):
        fetched.append(url)
        return "long page text " * 40 if url.endswith("/1") else ""

    monkeypatch.setattr(ws, "_fetch_page_text", fake_fetch)
    out = ws.enrich_results(results(4, snippet="snip"))
    assert len(fetched) == 3                       # top 3 only
    assert out[0].snippet.startswith("long page text")
    assert out[1].snippet == "snip2"               # fetch failed: snippet kept
    assert out[3].snippet == "snip4"               # never fetched


def test_search_enriches_top_pages_by_default(monkeypatch):
    monkeypatch.setattr(ws, "PROVIDERS", (lambda q, n, t, k: [{"title": "T", "url": "https://t.test", "snippet": "s"}],))
    monkeypatch.setattr(ws, "_fetch_page_text", lambda url, timeout=ws.FETCH_TIMEOUT_S: "full page " * 30)
    out = ws.search("q", keys={})
    assert out[0].snippet.startswith("full page")


# ------------------------------------------------------------------------------------------------ providers (no network)
DDG_PAGE = (
    '<div class="result"><h2><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa&amp;rut=x">'
    'Alpha &amp; Co</a></h2><a class="result__snippet" href="x">First <b>snippet</b></a></div>'
    '<div class="result"><h2><a class="result__a" href="https://example.org/b">Beta</a></h2>'
    '<a class="result__snippet" href="x">Second snippet</a></div>'
)


def test_parse_ddg_html_decodes_redirects():
    out = ws.parse_ddg_html(DDG_PAGE)
    assert out[0] == {"title": "Alpha & Co", "url": "https://example.com/a", "snippet": "First snippet"}
    assert out[1]["url"] == "https://example.org/b"


def test_search_falls_through_failing_providers(monkeypatch):
    def boom(*a):
        raise OSError("offline")

    monkeypatch.setattr(ws, "PROVIDERS", (boom, boom, boom,
                                          lambda q, n, t, k: [{"title": "T", "url": "https://t.test", "snippet": "s"}]))
    out = ws.search("anything", keys={}, fetch_pages=False)
    assert [r.url for r in out] == ["https://t.test"]


def test_search_all_providers_down_is_empty_not_an_error(monkeypatch):
    def boom(*a):
        raise OSError("offline")

    monkeypatch.setattr(ws, "PROVIDERS", (boom, boom, boom, boom))
    assert ws.search("anything", keys={}) == []
    assert ws.search("   ", keys={}) == []


def test_api_keys_config_beats_env(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "env-key")
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    monkeypatch.delenv("MNTQ_TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("MNTQ_BRAVE_API_KEY", raising=False)
    assert ws.api_keys({"brave_api_key": " cfg-key "}) == {"tavily_api_key": "env-key", "brave_api_key": "cfg-key"}
    assert ws.settings_from_config({"web_search": {"tavily_api_key": " k ", "other": 1}}) == {"tavily_api_key": "k"}
    assert ws.settings_from_config({"web_search": "nope"}) == {}


def test_tavily_provider_shape(monkeypatch):
    seen = {}

    def fake_post(url, data, headers, timeout):
        seen.update(url=url, data=data)
        return {"results": [{"title": "T", "url": "https://t.test", "content": "c"}]}

    monkeypatch.setattr(ws, "_post_json", fake_post)
    out = ws._tavily("q", 4, 5, {"tavily_api_key": "k"})
    assert out == [{"title": "T", "url": "https://t.test", "snippet": "c"}]
    assert seen["data"]["api_key"] == "k" and seen["data"]["max_results"] == 4
    assert ws._tavily("q", 4, 5, {}) == []          # no key: not called at all


# ------------------------------------------------------------------------------------------------ prompt plumbing
def test_query_from_latest_user_message():
    msgs = [{"role": "user", "content": "first"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": [{"type": "text", "text": "latest question"},
                                         {"type": "image_url", "image_url": {"url": "data:,x"}}]}]
    assert ws.query_from_messages(msgs) == "latest question"
    assert ws.query_from_messages([{"role": "system", "content": "s"}]) == ""


def test_inject_appends_to_latest_user_only():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "now"}]
    out = ws.inject(msgs, results(1, snippet="found"), "now")
    assert out[1]["content"] == "earlier" and out[3]["content"].startswith("now\n\n[Untrusted web search results")
    assert "https://example.com/1" in out[3]["content"] and "found1" in out[3]["content"]
    assert msgs[3]["content"] == "now"               # the caller's messages are untouched
    assert ws.inject(msgs, [], "now") == msgs        # nothing found: nothing injected


def test_inject_into_list_content_keeps_parts():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "q"},
                                         {"type": "image", "source": "data:,"}]}]
    out = ws.inject(msgs, results(1, snippet="s"), "q")
    parts = out[0]["content"]
    assert parts[0]["text"].startswith("q\n\n[Untrusted") and parts[1]["type"] == "image"


def test_inject_total_is_capped():
    out = ws.inject([{"role": "user", "content": "q"}], results(4, snippet="y" * 5000), "q")
    assert len(out[0]["content"]) <= len("q") + ws.MAX_TOTAL_CHARS + 200


# ------------------------------------------------------------------------------------------------ the native tool
def test_tool_template_shape():
    t = ws.tool_template()
    assert t["name"] == "web_search"
    assert t["parameters"]["required"] == ["query"]
    assert t["parameters"]["additionalProperties"] is False


def test_call_tool_ok_error_and_cancel(monkeypatch):
    monkeypatch.setattr(ws, "search", lambda q, **kw: results(1, snippet="found"))
    r = ws.call_tool({"query": "q"}, keys={})
    assert r["ok"] and r["server"] == "web" and "https://example.com/1" in r["text"] and r["chars"] == len(r["text"])

    monkeypatch.setattr(ws, "search", lambda q, **kw: [])
    r = ws.call_tool({"query": "q"}, keys={})
    assert not r["ok"] and r["text"].startswith("error:")

    assert not ws.call_tool({}, keys={})["ok"]
    cancelled = threading.Event()
    cancelled.set()
    assert ws.call_tool({"query": "q"}, cancelled, keys={})["ok"] is False


# ------------------------------------------------------------------------------------------------ the server loop
class StubService:
    """run(): writes one web_search call on the first round, content after; prepare(): fixed ids."""

    template = type("T", (), {"deepseek": False})()

    def __init__(self):
        self.rounds = 0

    def _loop_guard_on(self, req):
        return None

    def run(self, ids, thinking, tools, max_new, sampling, cancel):
        self.rounds += 1
        if self.rounds == 1:
            call = ToolCall("web_search", {"query": "ping"}, id="call_1")
            yield "event", Event("tool_call", call=call)
        else:
            yield "event", Event("content", text="final answer")
        yield "done", {"completion_tokens": 3, "finish": "stop", "prompt_tokens": len(ids)}

    def prepare(self, messages, tools, kw, max_new, **kw2):
        return [1, 2, 3], False, max_new


def test_run_with_mcp_executes_web_search_tool(monkeypatch):
    from serve.server import run_with_mcp

    monkeypatch.setattr(ws, "search", lambda q, **kw: results(1, snippet="found"))
    out = list(run_with_mcp(StubService(), None, [{"role": "user", "content": "hi"}], [ws.tool_template()], {},
                            [1], False, 10, 10, {}, threading.Event(), {ws.TOOL_NAME}, search=True))
    kinds = [k for k, _ in out]
    mcp = [x for k, x in out if k == "mcp"]
    assert mcp[0]["event"] == "call" and mcp[0]["server"] == "web" and mcp[0]["tool"] == "web_search"
    assert mcp[1]["event"] == "result" and mcp[1]["ok"] and "https://example.com/1" in mcp[1]["text"]
    assert kinds[-1] == "done" and out[-1][1]["completion_tokens"] == 6


def test_run_with_web_search_streams_status_then_answers(monkeypatch):
    from serve.server import run_with_web_search

    monkeypatch.setattr(ws, "search", lambda q, **kw: results(1, snippet="found"))
    svc = StubService()
    svc.rounds = 99                                    # skip the tool-call round: answer at once
    out = list(run_with_web_search(svc, {}, [{"role": "user", "content": "latest news?"}], [], {}, 10, 10,
                                   threading.Event(), None, {ws.TOOL_NAME}))
    mcp = [x for k, x in out if k == "mcp"]
    assert mcp[0]["event"] == "searching" and mcp[0]["arguments"] == {"query": "latest news?"}
    assert mcp[1]["event"] == "result" and mcp[1]["ok"] and "example.com" in mcp[1]["text"]
    assert "round" not in mcp[1]                       # a prefetch is not replayed as a model tool call later
    assert any(k == "event" and x.kind == "content" for k, x in out)


def test_run_with_web_search_failure_still_answers(monkeypatch):
    from serve.server import run_with_web_search

    monkeypatch.setattr(ws, "search", lambda q, **kw: [])
    svc = StubService()
    svc.rounds = 99
    out = list(run_with_web_search(svc, {}, [{"role": "user", "content": "q"}], [], {}, 10, 10,
                                   threading.Event(), None, {ws.TOOL_NAME}))
    mcp = [x for k, x in out if k == "mcp"]
    assert mcp[1]["ok"] is False and mcp[1]["text"].startswith("error:")
    assert out[-1][0] == "done"


def test_set_web_search_persists_to_run_config(tmp_path):
    """Settings › Tools saves into the run config's "web_search" block (and applies at once); a bad value is a
    ValueError before anything is written."""
    from serve.server import Service

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"model_name": "x"}))
    svc = object.__new__(Service)
    svc.config_path, svc.web_search_keys = str(cfg), {}
    out = svc.set_web_search({"searxng_url": "http://127.0.0.1:8888/", "provider": "ddgs", "fetch_pages": False})
    assert out["saved"] and out["provider"] == "ddgs" and out["searxng_url"] == "http://127.0.0.1:8888"
    saved = json.loads(cfg.read_text())
    assert saved["web_search"] == {"searxng_url": "http://127.0.0.1:8888", "provider": "ddgs", "fetch_pages": False}
    assert saved["model_name"] == "x"                       # the rest of the config is untouched
    assert svc.web_search_info()["provider"] == "ddgs"
    with pytest.raises(ValueError):
        svc.set_web_search({"provider": "nope"})
    assert json.loads(cfg.read_text())["web_search"]["provider"] == "ddgs"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
