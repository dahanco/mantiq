"""Deleting the running model (serve/server.py's delete_model): unloaded in place, files deleted at once,
no replacement model loaded, no auto-reload afterwards.  A fake service with a scripted engine - no GPU,
no engine process:

    python -m unittest tests.test_delete_running -v     (from the repo root)
"""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import FairLock, Service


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


if __name__ == "__main__":
    unittest.main()
