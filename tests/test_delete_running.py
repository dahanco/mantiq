"""Deleting the running model (serve/server.py's delete_model): unloaded in place, files deleted at once,
no replacement model loaded, no auto-reload afterwards.  A fake service with a scripted engine - no GPU,
no engine process:

    python -m unittest tests.test_delete_running -v     (from the repo root)
"""
import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import FairLock, RequestStat, Service


def fake_service(engine, config_path, **kw):
    svc = object.__new__(Service)
    svc.engine = engine
    svc.config_path = str(config_path)
    svc.model = kw.get("model", "qwen4exp")
    svc.model_label = kw.get("model_label", "Qwen4 · Q4_K_M")
    svc.vision = kw.get("vision")
    svc.fifo = FairLock()
    svc.status_lock = threading.Lock()
    svc.status = kw.get("status", {"busy": False, "queued": 0})
    svc.active = kw.get("active", 0)
    svc.unloaded = False
    svc._load_cancelled = False
    svc.model_restart = None
    return svc


def write_cfg(d: Path, name="mntq-test.json"):
    p = d / name
    p.write_text(json.dumps({"model_name": "qwen4exp", "args": ["--max-context", "8192"],
                             "installer": {"family": "qwen"}}), encoding="utf-8")
    return p


class DeleteRunningTest(unittest.TestCase):
    def test_running_model_unloads_and_deletes_without_switching(self):
        closed = []
        eng = SimpleNamespace(alive=lambda: True, close=lambda: closed.append(True),
                              proc=SimpleNamespace(pid=4242))
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cfg = write_cfg(d)
            vision_closed = []
            svc = fake_service(eng, cfg, vision=SimpleNamespace(close=lambda: vision_closed.append(True)))
            with mock.patch("serve.server.wait_gpu_release", lambda pid: None):
                out = svc.delete_model(cfg.name, files=False)
            self.assertTrue(out["unloaded"])
            self.assertFalse(out["running"])
            self.assertEqual(closed, [True])              # (the engine was ended)
            self.assertEqual(vision_closed, [True])       # (the encoder holding its files was ended too)
            self.assertFalse(cfg.exists())                # (the config is deleted at once - no restart note)
            self.assertIsNone(svc.config_path)            # (no active model reference left)
            self.assertEqual((svc.model, svc.model_label), ("", ""))
            self.assertTrue(svc.unloaded)
            self.assertTrue(svc._load_cancelled)          # (ensure_engine refuses: nothing auto-loads)
            self.assertIsNone(svc.vision)
            self.assertEqual(svc.deleted["deleted"], cfg.name)
            self.assertFalse((d / ".mntq-delete.json").exists())   # (no switch note for a next server)
            self.assertFalse((d / ".mntq-switch.json").exists())

    def test_busy_refuses_and_keeps_everything(self):
        closed = []
        eng = SimpleNamespace(alive=lambda: True, close=lambda: closed.append(True),
                              proc=SimpleNamespace(pid=4242))
        with tempfile.TemporaryDirectory() as td:
            cfg = write_cfg(Path(td))
            svc = fake_service(eng, cfg, status={"busy": True, "queued": 0})
            with self.assertRaises(ValueError):
                svc.delete_model(cfg.name, files=False)
            self.assertEqual(closed, [])
            self.assertTrue(cfg.exists())
            self.assertEqual(svc.config_path, str(cfg))

    def test_dead_engine_still_deletes(self):
        eng = SimpleNamespace(alive=lambda: False, close=lambda: None, proc=None)
        with tempfile.TemporaryDirectory() as td:
            cfg = write_cfg(Path(td))
            svc = fake_service(eng, cfg)
            out = svc.delete_model(cfg.name, files=False)
            self.assertTrue(out["unloaded"])
            self.assertFalse(cfg.exists())

    def test_dry_run_changes_nothing(self):
        eng = SimpleNamespace(alive=lambda: True, close=lambda: None, proc=None)
        with tempfile.TemporaryDirectory() as td:
            cfg = write_cfg(Path(td))
            svc = fake_service(eng, cfg)
            out = svc.delete_model(cfg.name, files=True, dry_run=True)
            self.assertTrue(out["running"])
            self.assertTrue(cfg.exists())
            self.assertEqual(svc.config_path, str(cfg))


class ProgressLogTest(unittest.TestCase):
    def _svc(self, capacity=2):
        svc = object.__new__(Service)
        svc.status_lock = threading.Lock()
        now = time.time()
        svc.status = {"busy": True, "queued": 0, "phase": "answering", "generated": 500,
                      "started": now - 10, "prompt_tokens": 51, "reused": 0, "max_tokens": 1000,
                      "think_budget": 0}
        svc.engine = SimpleNamespace(progress=None, max_context=32768)
        svc.fifo = SimpleNamespace(capacity=capacity)
        svc.log_style = ""
        svc._slots_used = set()
        svc._log_tls = threading.local()
        return svc

    def _stat(self, first_ago=10.0, tokens=500):
        st = RequestStat()
        now = time.time()
        st.first_token = now - first_ago
        st.note(now - first_ago, 0)
        st.note(now, tokens)
        return st

    def test_progress_falls_back_to_a_current_request(self):
        # (B finished while A still runs: latest_request points at B's discarded stat. The progress line
        # must follow a current request (answering), not print B's stale prompt-read line forever.)
        svc = self._svc()
        a = self._stat()
        svc.current_requests = {a}
        svc.latest_request = RequestStat()          # (B's, already discarded)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc._progress(0)
        text = out.getvalue()
        self.assertIn("answering:", text)
        self.assertNotIn("reading the prompt", text)

    def test_progress_prefers_the_calling_threads_request(self):
        # (B started last, so latest_request is B - but A's thread must still print as [mntq1] with A's
        # own max/clock, not B's: regression for every line flipping to [mntq2] once B started)
        svc = self._svc(capacity=2)
        a, b = self._stat(first_ago=30.0), self._stat(first_ago=2.0)
        a.max_tokens, b.max_tokens = 1111, 2222
        svc.current_requests = {a, b}
        svc.latest_request = b
        with svc.status_lock:
            svc._take_slot(a)                 # (this thread is A's: slot 1, tls stat A)
        b.slot = 2                            # (B's slot, as its own thread's _take_slot assigned it)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            svc._progress(0)
        text = out.getvalue()
        self.assertIn("[mntq1]", text)
        self.assertIn("of max 1111 tokens", text)
        self.assertNotIn("[mntq2]", text)

    def test_slot_tags_and_release(self):
        svc = self._svc(capacity=2)
        s1, s2, s3 = RequestStat(), RequestStat(), RequestStat()
        with svc.status_lock:
            self.assertEqual(svc._take_slot(s1), 1)
            self.assertEqual(svc._take_slot(s2), 2)
            self.assertEqual(svc._take_slot(s3), 0)     # (all slots taken: untagged, never negative)
        self.assertEqual(svc._log_tag(s2), "[mntq2]")   # (by stat)
        self.assertEqual(svc._log_tag(s1), "[mntq1]")
        with svc.status_lock:
            svc._release_slot(s1)
        s4 = RequestStat()
        with svc.status_lock:
            self.assertEqual(svc._take_slot(s4), 1)     # (the freed slot is reused)
        svc2 = self._svc(capacity=1)
        self.assertEqual(svc2._log_tag(s4), "[mntq]")   # (parallel=1 keeps the plain tag)


if __name__ == "__main__":
    unittest.main()
