"""--connect / --connect-check: config paths, non-destructive merge + backup, dry-run, and the live
tool-call probe against a local mock HTTP server. No GPU, no model downloads.

    python -m unittest tests.test_connect -v     (pytest-compatible)
"""
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mantiq_core.connect import (
    SUPPORTED_HARNESSES,
    ConnectTarget,
    audit_config,
    config_path_for,
    resolve_target,
    run_connect,
    write_connect_config,
)

try:
    import yaml
except ImportError:                      # Hermes is YAML; without PyYAML its tests skip, not fail
    yaml = None
needs_yaml = unittest.skipUnless(yaml is not None, "PyYAML not installed (Hermes config is YAML)")


def target(base="http://127.0.0.1:7711/v1", model="qwen35moe", context=32768):
    return ConnectTarget(base_url=base, model=model, context=context)


class Handler(BaseHTTPRequestHandler):
    mode = "ok"          # ok | wrong_tool | bad_json
    context = 0          # the /v1/models context_length the mock advertises (0 = omit, as llama.cpp may)

    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    blank_id = False       # the early dashboard's placeholder: /v1/models with an empty id

    def do_GET(self):
        model = {"id": "" if Handler.blank_id else "qwen35moe"}
        if Handler.context:
            model["context_length"] = Handler.context
        self._send({"object": "list", "data": [model]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        if Handler.mode == "wrong_tool":
            calls = [{"id": "c1", "type": "function",
                      "function": {"name": "other_tool", "arguments": "{}"}}]
        elif Handler.mode == "bad_json":
            calls = [{"id": "c1", "type": "function",
                      "function": {"name": "ping_workspace", "arguments": "{oops"}}]
        else:
            calls = [{"id": "c1", "type": "function",
                      "function": {"name": "ping_workspace",
                                   "arguments": json.dumps({"message": "hello"})}}]
        self._send({"choices": [{"message": {"role": "assistant", "content": None,
                                             "tool_calls": calls}, "finish_reason": "tool_calls"}]})


class MockServer:
    def __enter__(self):
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()


def run_capture(**kw):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = run_connect(**kw)
    return rc, buf.getvalue()


class PathResolutionTest(unittest.TestCase):
    def test_opencode_paths(self):
        home = Path("/home/tester")
        self.assertEqual(config_path_for("opencode", home=home, xdg_config_home="/xdg"),
                         Path("/xdg/opencode/opencode.json"))
        self.assertEqual(config_path_for("opencode", home=home),
                         home / ".config" / "opencode" / "opencode.json")

    def test_pi_path(self):
        home = Path("/home/tester")
        self.assertEqual(config_path_for("pi", home=home), home / ".pi" / "agent" / "models.json")

    def test_hermes_path_and_supported_list(self):
        # Hermes' own resolution (hermes_constants): $HERMES_HOME wins, else %LOCALAPPDATA%\hermes
        # on Windows, else ~/.hermes. (Writing ~/.hermes on Windows produced "Unknown provider 'mantiq'"
        # live: the CLI reads the LOCALAPPDATA config only.)
        import os as _os
        from unittest import mock
        home = Path("/home/tester")
        with mock.patch.dict(_os.environ, {"HERMES_HOME": "/hh"}, clear=False):
            self.assertEqual(config_path_for("hermes", home=home), Path("/hh/config.yaml"))
        with mock.patch.dict(_os.environ, {"HERMES_HOME": "", "LOCALAPPDATA": "/lad"}, clear=False):
            self.assertEqual(config_path_for("hermes", home=home),
                             Path("/lad/hermes/config.yaml") if _os.name == "nt"
                             else home / ".hermes" / "config.yaml")
        self.assertEqual(SUPPORTED_HARNESSES, ("opencode", "pi", "hermes"))

    def test_unknown_harness_raises(self):
        with self.assertRaises(ValueError):
            config_path_for("cline", home=Path("/x"))


class ResolveTargetTest(unittest.TestCase):
    def test_from_config_dict(self):
        cfg = {"host": "0.0.0.0", "port": 7722, "model_name": "qwen35moe",
               "args": ["--max-context", "65536"], "api_key": "secret1"}
        t = resolve_target(None, [cfg])
        self.assertEqual(t.base_url, "http://127.0.0.1:7722/v1")
        self.assertEqual((t.model, t.context, t.api_key), ("qwen35moe", 65536, "secret1"))

    def test_url_override_strips_v1(self):
        t = resolve_target("http://127.0.0.1:9999/v1/", [])
        self.assertEqual(t.base_url, "http://127.0.0.1:9999/v1")

    def test_defaults(self):
        t = resolve_target(None, [])
        self.assertEqual((t.base_url, t.model, t.context), ("http://127.0.0.1:7711/v1", "qwen35moe", 32768))
        self.assertEqual(t.input_limit, 32768 - 4096)
        self.assertEqual(t.output_cap, 32768 - 2048)

    def test_output_cap_uses_full_remaining_context(self):
        t = resolve_target("http://127.0.0.1:7711", [])
        big = ConnectTarget(base_url=t.base_url, model=t.model, context=49152)
        self.assertEqual(big.output_cap, 49152 - 2048)
        self.assertEqual(big.input_limit, 49152 - 4096)


class WriteConfigTest(unittest.TestCase):
    def test_fresh_opencode_creation(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            r = write_connect_config("opencode", target(), home=home)
            self.assertEqual(r.action, "created")
            self.assertIsNone(r.backup)
            data = json.loads((home / ".config/opencode/opencode.json").read_text(encoding="utf-8"))
            provider = data["provider"]["mantiq"]
            self.assertEqual(provider["npm"], "@ai-sdk/openai-compatible")
            self.assertEqual(provider["options"]["baseURL"], "http://127.0.0.1:7711/v1")
            self.assertEqual(provider["options"]["apiKey"], "mantiq-local")
            limit = provider["models"]["qwen35moe"]["limit"]
            self.assertEqual(limit["context"], 32768)
            self.assertEqual(limit["input"], 32768 - 4096)
            self.assertEqual(limit["output"], 32768 - 2048)
            self.assertEqual(data["model"], "mantiq/qwen35moe")

    def test_merge_preserves_other_providers_and_backs_up(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            path = home / ".config" / "opencode" / "opencode.json"
            path.parent.mkdir(parents=True)
            original = {"model": "other/thing", "provider": {"other": {"npm": "x", "models": {}}},
                        "theme": "dark"}
            path.write_text(json.dumps(original, indent=2), encoding="utf-8")
            r = write_connect_config("opencode", target(), home=home, now="20260101-120000")
            self.assertEqual(r.action, "merged")
            self.assertEqual(r.backup.name, "opencode.json.bak.20260101-120000")
            self.assertEqual(json.loads(r.backup.read_text(encoding="utf-8")), original)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["provider"]["other"], {"npm": "x", "models": {}})
            self.assertEqual(data["theme"], "dark")
            self.assertEqual(data["model"], "other/thing")           # not overwritten
            self.assertIn("mantiq", data["provider"])

    def test_pi_merge_preserves_other_providers(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            path = home / ".pi" / "agent" / "models.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"providers": {"other": {"baseUrl": "http://x/v1"}}}),
                            encoding="utf-8")
            r = write_connect_config("pi", target("http://127.0.0.1:7711/v1", "qwen35moe", 65536),
                                     home=home, now="20260101-120000")
            self.assertEqual(r.action, "merged")
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["providers"]["other"], {"baseUrl": "http://x/v1"})
            model = data["providers"]["mantiq"]["models"][0]
            self.assertEqual((model["id"], model["contextWindow"], model["reasoning"]), ("qwen35moe", 65536, True))
            self.assertEqual(data["providers"]["mantiq"]["api"], "openai-completions")
            self.assertTrue((path.parent / "models.json.bak.20260101-120000").is_file())

    @needs_yaml
    def test_hermes_merge_preserves_defaults_and_other_providers(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            path = home / ".hermes" / "config.yaml"
            path.parent.mkdir(parents=True)
            path.write_text(
                "model:\n"
                "    api_key: ollama\n"
                "    base_url: http://127.0.0.1:11434/v1\n"
                "    default: gemma4\n"
                "    provider: ollama-launch\n"
                "providers:\n"
                "    ollama-launch:\n"
                "        api: http://127.0.0.1:11434/v1\n"
                "        default_model: gemma4\n"
                "        models:\n"
                "            - gemma4\n"
                "        name: Ollama\n",
                encoding="utf-8")
            r = write_connect_config("hermes", target(), home=home, hermes_home=home / ".hermes", now="20260101-120000")
            self.assertEqual(r.action, "merged")
            self.assertEqual(r.backup.name, "config.yaml.bak.20260101-120000")
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(data["providers"]["ollama-launch"]["default_model"], "gemma4")
            entry = data["providers"]["mantiq"]
            self.assertEqual(entry["api"], "http://127.0.0.1:7711/v1")
            self.assertEqual(entry["default_model"], "qwen35moe")
            self.assertEqual(entry["models"], [{"id": "qwen35moe", "context_length": 32768}])
            self.assertEqual(entry["api_key"], "mantiq-local")
            # the existing default route is untouched: mantiq is opt-in via --provider
            self.assertEqual((data["model"]["provider"], data["model"]["default"]), ("ollama-launch", "gemma4"))
            self.assertTrue((path.parent / "config.yaml.bak.20260101-120000").is_file())

    @needs_yaml
    def test_hermes_fresh_creation_sets_mantiq_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            r = write_connect_config("hermes", target(), home=home, hermes_home=home / ".hermes")
            self.assertEqual(r.action, "created")
            data = yaml.safe_load((home / ".hermes" / "config.yaml").read_text(encoding="utf-8"))
            self.assertEqual(data["providers"]["mantiq"]["models"],
                             [{"id": "qwen35moe", "context_length": 32768}])
            self.assertEqual(data["model"]["provider"], "mantiq")
            self.assertEqual(data["model"]["default"], "qwen35moe")
            self.assertEqual(data["model"]["context_length"], 32768)

    @needs_yaml
    def test_hermes_audit_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            write_connect_config("hermes", target("http://127.0.0.1:7712/v1", "qwen35moe", 65536), home=home, hermes_home=home / ".hermes")
            result, saved = audit_config("hermes", home / ".hermes" / "config.yaml")
            self.assertTrue(result.ok, result.detail)
            self.assertEqual((saved.base_url, saved.model, saved.api_key),
                             ("http://127.0.0.1:7712/v1", "qwen35moe", "mantiq-local"))
            self.assertEqual(saved.context, 65536)   # read back from the entry's per-model context_length

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            r = write_connect_config("pi", target(), home=home, dry_run=True)
            self.assertEqual(r.action, "would_create")
            self.assertFalse((home / ".pi" / "agent" / "models.json").exists())
            # and against an existing file: content and backup set untouched
            path = home / ".pi" / "agent" / "models.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"providers": {}}', encoding="utf-8")
            r = write_connect_config("pi", target(), home=home, dry_run=True)
            self.assertEqual(r.action, "would_merge")
            self.assertEqual(path.read_text(encoding="utf-8"), '{"providers": {}}')
            self.assertEqual(list(path.parent.glob("*.bak.*")), [])


class RunConnectCheckTest(unittest.TestCase):
    def _write(self, home, base, harness="opencode"):
        kw = {"hermes_home": home / ".hermes"} if harness == "hermes" else {}
        return write_connect_config(harness, target(base), home=home, **kw)

    def test_missing_config_fails_with_hint(self):
        with tempfile.TemporaryDirectory() as td:
            rc, out = run_capture(harness="opencode", check=True, home=Path(td))
        self.assertEqual(rc, 1)
        self.assertIn("[FAIL] config", out)
        self.assertIn("--connect opencode", out)

    def test_placeholder_server_says_not_loaded(self):
        # the dashboard is up before the model loads: /v1/models answers with an empty id and the
        # placeholder engine would fake a {} tool call - the check must name the real cause
        with MockServer() as srv:
            Handler.blank_id = True
            try:
                from mantiq_core.connect import probe_server
                r = probe_server(target(f"http://127.0.0.1:{srv.port}/v1"))
            finally:
                Handler.blank_id = False
        self.assertFalse(r.ok)
        self.assertIn("no model is loaded yet", r.detail)

    def test_server_offline_fails(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            self._write(home, "http://127.0.0.1:1/v1")   # nothing listens on port 1
            rc, out = run_capture(harness="opencode", check=True, home=home)
        self.assertEqual(rc, 1)
        self.assertIn("[OK] config", out)
        self.assertIn("[FAIL] server", out)

    def test_valid_tool_call_passes(self):
        with MockServer() as srv:
            Handler.mode = "ok"
            with tempfile.TemporaryDirectory() as td:
                home = Path(td)
                self._write(home, f"http://127.0.0.1:{srv.port}/v1")
                rc, out = run_capture(harness="opencode", check=True, home=home)
        self.assertEqual(rc, 0, out)
        self.assertIn("[OK] config", out)
        self.assertIn("[OK] server", out)
        self.assertIn("[OK] tool call", out)
        self.assertIn("ping_workspace", out)

    @needs_yaml
    def test_hermes_valid_tool_call_passes(self):
        with MockServer() as srv:
            Handler.mode = "ok"
            with tempfile.TemporaryDirectory() as td:
                home = Path(td)
                self._write(home, f"http://127.0.0.1:{srv.port}/v1", harness="hermes")
                rc, out = run_capture(harness="hermes", check=True, home=home, hermes_home=home / ".hermes")
        self.assertEqual(rc, 0, out)
        self.assertIn("[OK] config", out)
        self.assertIn("[OK] tool call", out)

    def test_wrong_tool_and_bad_json_fail(self):
        with MockServer() as srv:
            with tempfile.TemporaryDirectory() as td:
                home = Path(td)
                self._write(home, f"http://127.0.0.1:{srv.port}/v1", harness="pi")
                for mode in ("wrong_tool", "bad_json"):
                    Handler.mode = mode
                    rc, out = run_capture(harness="pi", check=True, home=home)
                    self.assertEqual(rc, 1, (mode, out))
                    self.assertIn("[FAIL] tool call", out)

    def test_audit_prefers_the_named_model_when_several_are_saved(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            path = home / ".config" / "opencode" / "opencode.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"provider": {"mantiq": {
                "npm": "@ai-sdk/openai-compatible",
                "options": {"baseURL": "http://127.0.0.1:7711/v1", "apiKey": "mantiq-local"},
                "models": {"qwen35moe": {"limit": {"context": 8192}},
                           "qwen4exp": {"limit": {"context": 49152}}}}}}), encoding="utf-8")
            _r, first = audit_config("opencode", path)
            self.assertEqual((first.model, first.context), ("qwen35moe", 8192))
            _r, preferred = audit_config("opencode", path, "qwen4exp")
            self.assertEqual((preferred.model, preferred.context), ("qwen4exp", 49152))

    def test_audit_rejects_broken_provider(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            path = home / ".pi" / "agent" / "models.json"
            path.parent.mkdir(parents=True)
            path.write_text('{"providers": {"mantiq": {"baseUrl": "http://x/v1"}}}', encoding="utf-8")
            result, saved = audit_config("pi", path)
            self.assertFalse(result.ok)
            self.assertIsNone(saved)

    def test_connect_learns_the_context_from_the_live_server(self):
        # a fresh machine has no saved config, so the context would default to 32768 and OpenCode would compact
        # far too early; the running server knows its real window - --connect must write that
        with MockServer() as srv:
            Handler.context = 65536
            try:
                with tempfile.TemporaryDirectory() as td:
                    home = Path(td)
                    rc, out = run_capture(harness="opencode", url=f"http://127.0.0.1:{srv.port}", home=home)
                    self.assertEqual(rc, 0, out)
                    data = json.loads((home / ".config/opencode/opencode.json").read_text(encoding="utf-8"))
                    limit = data["provider"]["mantiq"]["models"]["qwen35moe"]["limit"]
                    self.assertEqual(limit["context"], 65536)
                    self.assertEqual(limit["input"], 65536 - 4096)
                    self.assertEqual(limit["output"], 65536 - 2048)
            finally:
                Handler.context = 0

    def test_connect_offline_keeps_the_config_default(self):
        # writing a config does not need the server: when nothing answers, the resolved/default context stands
        with tempfile.TemporaryDirectory() as td:
            home = Path(td)
            rc, out = run_capture(harness="opencode", url="http://127.0.0.1:1", home=home)
            self.assertEqual(rc, 0, out)
            data = json.loads((home / ".config/opencode/opencode.json").read_text(encoding="utf-8"))
            limit = data["provider"]["mantiq"]["models"]["qwen35moe"]["limit"]
            self.assertEqual(limit["context"], 32768)


if __name__ == "__main__":
    unittest.main()
