"""Dashboard connect endpoints: GET /api/connect/status, POST /api/connect/apply,
POST /api/connect/check - against the real serve.server (mock engine) with a temporary
HOME/XDG_CONFIG_HOME, and a stub upstream for the tool-call probe. No GPU.

    python -m unittest tests.test_connect_api -v     (pytest-compatible)
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class StubHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj):
        body = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send({"object": "list", "data": [{"id": "qwen35moe"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        self._send({"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function",
             "function": {"name": "ping_workspace", "arguments": '{"message": "hello"}'}}]},
            "finish_reason": "tool_calls"}]})


class ProgressLineTest(unittest.TestCase):
    def test_thinking_shows_the_active_cap_and_context(self):
        from serve.server import _progress_text
        self.assertEqual(_progress_text("thinking", 1987, 16384, 5999, 49152, 87.7, 23),
                         "thinking: 1987 / 5999 cap (ctx 49152), 87.7 tok/s, 23 s")

    def test_thinking_without_a_cap_names_max_tokens_as_max(self):
        from serve.server import _progress_text
        self.assertEqual(_progress_text("thinking", 1987, 16384, 0, 49152, 87.7, 23),
                         "thinking: 1987 / 16384 max (ctx 49152), 87.7 tok/s, 23 s")

    def test_thinking_without_context_omits_the_ctx_segment(self):
        from serve.server import _progress_text
        self.assertEqual(_progress_text("thinking", 10, 512, 1024, 0, 5.0, 2),
                         "thinking: 10 / 1024 cap, 5.0 tok/s, 2 s")

    def test_other_phases_keep_the_output_limit_wording(self):
        from serve.server import _progress_text
        self.assertEqual(_progress_text("answering", 500, 16384, 5999, 49152, 87.7, 23),
                         "answering: 500 of max 16384 tokens, 87.7 tok/s, 23 s")
        # generation tokens held by the tool-call parser never reclassified the phase from its
        # request-start value: the line must not claim the prompt is still being read
        self.assertEqual(_progress_text("reading the prompt", 69, 120652, 0, 131072, 66.4, 1),
                         "generating: 69 of max 120652 tokens, 66.4 tok/s, 1 s")

    def test_prompt_reading_follows_the_pp_position_not_generated_tokens(self):
        # a resumed call re-reads its prompt (read < total) while the request already has generated tokens:
        # the progress line must say "reading the prompt", not freeze the stale thinking count
        from serve.server import _prompt_reading
        self.assertTrue(_prompt_reading((2048, 22593, 1024, 1200.0)))
        self.assertFalse(_prompt_reading((22593, 22593, 1024, 25000.0)))   # read complete: decoding
        self.assertFalse(_prompt_reading(None))                            # no PP yet (restore/queue)
        self.assertFalse(_prompt_reading((0, 0, 0, 0.0)))


class ConnectApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="mntq-connect-api-"))
        cls.home = cls.tmp / "home"
        cls.xdg = cls.tmp / "xdg"
        cls.home.mkdir(parents=True)
        cls.stub = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
        cls.stub_port = cls.stub.server_address[1]
        threading.Thread(target=cls.stub.serve_forever, daemon=True).start()
        cls.port = free_port()
        env = dict(os.environ, HOME=str(cls.home), USERPROFILE=str(cls.home),
                   XDG_CONFIG_HOME=str(cls.xdg))
        cls.proc = subprocess.Popen(
            [sys.executable, "-m", "serve.server", "--engine", "mock",
             "--host", "127.0.0.1", "--port", str(cls.port)],
            cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        deadline = time.time() + 60
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{cls.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                if cls.proc.poll() is not None:
                    break
                time.sleep(0.3)
        raise RuntimeError("mock server did not come up")

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate()
        try:
            cls.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            cls.proc.kill()
        cls.stub.shutdown()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        for p in (self.xdg / "opencode" / "opencode.json", self.home / ".pi" / "agent" / "models.json",
                  self.home / ".config" / "opencode" / "opencode.json"):
            p.unlink(missing_ok=True)
        for bak in list(self.xdg.rglob("*.bak.*")) + list(self.home.rglob("*.bak.*")):
            bak.unlink(missing_ok=True)

    def call(self, method, path, body=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode()
            e.close()
            return e.code, json.loads(body)

    def test_status_fresh(self):
        code, data = self.call("GET", "/api/connect/status")
        self.assertEqual(code, 200)
        self.assertEqual(set(data["harnesses"]), {"opencode", "pi", "hermes"})
        card = data["harnesses"]["opencode"]
        self.assertFalse(card["exists"])
        self.assertFalse(card["configured"])
        self.assertEqual(card["state"], "not-configured")
        self.assertEqual(card["snippet"]["provider"]["mantiq"]["npm"], "@ai-sdk/openai-compatible")
        self.assertGreater(card["target"]["input_limit"], 0)
        self.assertIn("opencode.json", card["path"])

    def test_status_hermes_card_shape(self):
        code, data = self.call("GET", "/api/connect/status")
        self.assertEqual(code, 200)
        card = data["harnesses"]["hermes"]
        self.assertIn("config.yaml", card["path"])
        self.assertIn("hermes", card["path"].lower())   # %LOCALAPPDATA%\hermes\ on Windows, ~/.hermes else
        entry = card["snippet"]["providers"]["mantiq"]
        self.assertTrue(entry["api"].endswith("/v1"))
        self.assertEqual(entry["models"][0]["id"], entry["default_model"])
        self.assertGreater(entry["models"][0]["context_length"], 0)   # what Hermes honors per model

    def test_apply_invalid_harness_is_400(self):
        code, data = self.call("POST", "/api/connect/apply", {"harness": "cline"})
        self.assertEqual(code, 400)
        self.assertIn("harness", data["error"]["message"])

    def test_apply_creates_then_merges_with_backup(self):
        stub_base = f"http://127.0.0.1:{self.stub_port}/v1"
        code, data = self.call("POST", "/api/connect/apply", {"harness": "opencode", "url": stub_base})
        self.assertEqual(code, 200, data)
        self.assertTrue(data["ok"])
        self.assertEqual(data["action"], "created")
        self.assertIsNone(data["backup_path"])
        path = Path(data["path"])
        self.assertTrue(path.is_file())
        saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved["provider"]["mantiq"]["options"]["baseURL"], stub_base)
        code, data2 = self.call("POST", "/api/connect/apply", {"harness": "opencode", "url": stub_base})
        self.assertEqual(code, 200, data2)
        self.assertEqual(data2["action"], "merged")
        backup = Path(data2["backup_path"])
        self.assertTrue(backup.is_file())
        self.assertEqual(json.loads(backup.read_text(encoding="utf-8")), saved)

    def test_check_passes_against_stub(self):
        stub_base = f"http://127.0.0.1:{self.stub_port}/v1"
        code, applied = self.call("POST", "/api/connect/apply", {"harness": "pi", "url": stub_base})
        self.assertEqual(code, 200, applied)
        code, data = self.call("POST", "/api/connect/check", {"harness": "pi"})
        self.assertEqual(code, 200, data)
        self.assertTrue(data["ok"])
        self.assertEqual([s["name"] for s in data["steps"]], ["Config", "Server", "Tool call"])
        self.assertTrue(all(s["ok"] for s in data["steps"]))
        self.assertIn("ping_workspace", data["steps"][2]["detail"])
        self.assertIsInstance(data["elapsed_ms"], int)

    def test_check_offline_and_missing_config_fail_in_order(self):
        code, data = self.call("POST", "/api/connect/check", {"harness": "opencode"})
        self.assertEqual(code, 200, data)
        self.assertFalse(data["ok"])
        self.assertFalse(data["steps"][0]["ok"])
        self.assertIn("--connect opencode", data["steps"][0]["detail"])
        # configured but pointing at a dead port: Server fails, Tool call not attempted
        code, applied = self.call("POST", "/api/connect/apply",
                                  {"harness": "opencode", "url": "http://127.0.0.1:1/v1"})
        self.assertEqual(code, 200, applied)
        code, data = self.call("POST", "/api/connect/check", {"harness": "opencode"})
        self.assertFalse(data["ok"])
        self.assertTrue(data["steps"][0]["ok"])
        self.assertFalse(data["steps"][1]["ok"])
        self.assertIn("not attempted", data["steps"][2]["detail"])


if __name__ == "__main__":
    unittest.main()
