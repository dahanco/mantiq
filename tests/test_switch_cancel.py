"""The load bar's Cancel for a switch (serve/server.py's Service.cancel_restart).

Two phases: pending here (the restart thread stands down once the answer in flight finishes, the model
keeps running, the switch note is gone - and a cancelled restart standing down late cannot abort the next
restart, each restart has its own event), and loading in the next server (it leaves a note naming the
config to go back to, stops the loading engine, and ends with RESTART_EXIT for mntq.py).  Too late and
simply running refuse.  A fake service, no process exits:

    python -m unittest tests.test_switch_cancel -v     (from the repo root)
"""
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

from serve import server as srv
from serve.server import Service


class FakeFifo:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeProc:
    def __init__(self):
        self.killed = False

    def kill(self):
        self.killed = True


class FakeTimer:
    started = None

    def __init__(self, delay, fn):
        self.delay, self.fn = delay, fn

    def start(self):
        FakeTimer.started = self


def fake_svc(root: Path, **kw):
    svc = object.__new__(Service)
    svc.status_lock = threading.Lock()
    svc.fifo = FakeFifo()
    svc.model_restart = kw.get("model_restart")
    svc.switch_from = kw.get("switch_from")
    svc.config_path = kw.get("config_path")
    svc.listen = kw.get("listen", ("127.0.0.1", 7799))
    svc.engine = kw.get("engine", SimpleNamespace(load_progress=None, proc=None))
    svc.models_root = lambda: root                      # (the method, shadowed: cancel_restart's note folder)
    svc.close_for_restart = lambda: (_ for _ in ()).throw(AssertionError("the restart exited"))
    return svc


class CancelPendingTest(unittest.TestCase):
    def test_pending_cancel_stands_the_restart_down(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            note = root / ".mntq-switch.json"
            note.write_text(json.dumps({"config": "x", "why": "switch"}), encoding="utf-8")
            svc = fake_svc(root, model_restart={"to": "mntq-x.json", "why": "switch", "started": time.time()})
            ev = svc._new_restart_event()
            out = svc.cancel_restart()
            self.assertEqual(out, {"cancelled": True, "phase": "pending", "why": "switch"})
            self.assertIsNone(svc.model_restart)
            self.assertFalse(note.exists())
            svc._restart_for_models("mntq-x.json", "switch", ev)   # (returns: no exit, no close_for_restart)

    def test_a_cancelled_restart_cannot_abort_the_next(self):
        with tempfile.TemporaryDirectory() as d:
            svc = fake_svc(Path(d), model_restart={"to": "mntq-x.json", "why": "switch", "started": time.time()})
            ev1 = svc._new_restart_event()
            ev1.set()                                                # (restart 1 cancelled)
            ev2 = svc._new_restart_event()                           # (restart 2 started in its place)
            self.assertTrue(svc._restart_aborted(ev1))
            self.assertFalse(svc._restart_aborted(ev2))              # (restart 2 proceeds)


class CancelLoadingTest(unittest.TestCase):
    def test_loading_cancel_settles_with_no_model(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prev, target = root / "mntq-prev.json", root / "mntq-target.json"
            proc = FakeProc()
            engine = SimpleNamespace(proc=proc, load_progress={
                "state": "loading", "stage": "cache", "label": "Filling…", "done": 3, "total": 9,
                "unit": "experts", "detail": None, "started": time.time()})
            svc = fake_svc(root, switch_from=str(prev), config_path=str(target), engine=engine)
            FakeTimer.started = None
            with mock.patch.object(srv.threading, "Timer", FakeTimer):
                out = svc.cancel_restart()
            self.assertEqual(out, {"cancelled": True, "phase": "loading"})
            note = json.loads((root / ".mntq-switch.json").read_text(encoding="utf-8"))
            self.assertIsNone(note["config"])          # (no reload of the previous model)
            self.assertTrue(note["cancelled"])         # (the wrapper starts this one with no way forward)
            self.assertEqual(note["from"], str(target.resolve()))
            self.assertEqual(note["port"], 7799)
            self.assertTrue(proc.killed)                             # (the loading engine stops)
            self.assertIsNotNone(FakeTimer.started)                  # (the exit is armed, not fired here)

    def test_failed_load_can_still_go_back(self):
        # (the first engine attempt died - load state "failed", nothing running: cancelling goes back too)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            prev, target = root / "mntq-prev.json", root / "mntq-target.json"
            engine = SimpleNamespace(proc=FakeProc(), load_progress={
                "state": "failed", "stage": "starting", "label": "The engine did not start", "done": None,
                "total": None, "unit": None, "detail": None, "started": time.time(), "ended": time.time()})
            svc = fake_svc(root, switch_from=str(prev), config_path=str(target), engine=engine)
            FakeTimer.started = None
            with mock.patch.object(srv.threading, "Timer", FakeTimer):
                out = svc.cancel_restart()
            self.assertEqual(out, {"cancelled": True, "phase": "loading"})
            note = json.loads((root / ".mntq-switch.json").read_text(encoding="utf-8"))
            self.assertIsNone(note["config"])

    def test_cancel_back_to_a_dashboard_only_start(self):
        # (the switch came from a server with no model running: "-" - going back is the dashboard again)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            target = root / "mntq-target.json"
            engine = SimpleNamespace(proc=FakeProc(), load_progress={
                "state": "loading", "stage": "weights", "label": "Reading…", "done": None, "total": None,
                "unit": None, "detail": None, "started": time.time()})
            svc = fake_svc(root, switch_from="-", config_path=str(target), engine=engine)
            FakeTimer.started = None
            with mock.patch.object(srv.threading, "Timer", FakeTimer):
                out = svc.cancel_restart()
            self.assertEqual(out, {"cancelled": True, "phase": "loading"})
            note = json.loads((root / ".mntq-switch.json").read_text(encoding="utf-8"))
            self.assertIsNone(note["config"])
            self.assertEqual(note["from"], str(target.resolve()))

    def test_loaded_and_not_a_switch_refuse_with_their_phase(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            done = SimpleNamespace(load_progress={"state": "done", "stage": "done", "label": "Ready",
                                                  "done": None, "total": None, "unit": None, "detail": None,
                                                  "started": time.time(), "ended": time.time()}, proc=None)
            svc = fake_svc(root, switch_from=str(root / "mntq-prev.json"), engine=done)
            self.assertEqual(svc.cancel_restart(), {"cancelled": False, "phase": "loaded"})
            loading = SimpleNamespace(load_progress={"state": "loading", "stage": "cache", "label": "Filling…",
                                                     "done": None, "total": None, "unit": None, "detail": None,
                                                     "started": time.time()}, proc=None)
            svc = fake_svc(root, engine=loading)             # (loading, but not a switch's target)
            self.assertEqual(svc.cancel_restart(), {"cancelled": False, "phase": "running"})

    def test_running_and_exiting_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            svc = fake_svc(Path(d))
            self.assertEqual(svc.cancel_restart(), {"cancelled": False, "phase": "running"})
            svc._restart_exiting = True
            svc.model_restart = {"to": "mntq-x.json", "why": "switch", "started": time.time()}
            self.assertEqual(svc.cancel_restart(), {"cancelled": False, "phase": "exiting"})


class SwitchUnloadedTest(unittest.TestCase):
    def _svc(self, root: Path, alive: bool):
        pack = root / "pack"; pack.mkdir(exist_ok=True)
        cfgp = root / "mntq-x.json"
        cfgp.write_text(json.dumps({"exe": "engine.exe", "args": ["--pack", str(pack)],
                                    "model_name": "fake-x"}), encoding="utf-8")
        svc = fake_svc(root, config_path=str(cfgp),
                       engine=SimpleNamespace(alive=(lambda: alive), load_progress=None, proc=None))
        svc.reload = None
        svc.updater = SimpleNamespace(busy=lambda: False)
        return svc

    def test_switch_to_unloaded_running_config_is_allowed(self):
        # (its card then shows as a normal model: Switch to this restarts into it and loads it)
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(srv.models, "own_defaults", return_value=False):
            svc = self._svc(Path(d), alive=False)
            out = svc.switch_model("mntq-x.json")
            self.assertEqual(out["to"], "mntq-x.json")

    def test_switch_to_loaded_running_config_is_refused(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(srv.models, "own_defaults", return_value=False):
            svc = self._svc(Path(d), alive=True)
            with self.assertRaises(ValueError):
                svc.switch_model("mntq-x.json")


if __name__ == "__main__":
    unittest.main()
