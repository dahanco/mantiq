"""The dashboard's load bar: the engine load's stages, counts and percent (serve/server.py's load tracker).

`load_progress_apply` turns the engine's own start lines (narrate_start's feed) into the tracked progress -
weights, experts into RAM, filling the GPU's expert cache (the counts the engine itself reports: its slots,
its pre-fill), almost ready - and `load_snapshot` adds the percent and elapsed seconds the dashboard shows.
Service.load_info picks the snapshot up (else a context reload's, else a pending switch's).  The placeholder
engine (main's early dashboard: serve() answers /health while the engine loads on the same object) reads
not-alive with no context.  No GPU, no engine process:

    python -m unittest tests.test_load_progress -v     (from the repo root)
"""
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import (LlamaServerEngine, Service, StrataEngine, _placeholder_engine, load_progress_apply,
                          load_snapshot, new_load_progress)

# a real engine start's lines, in order (the Qwen native lane's log)
LINES = [
    "mntq generate: PCIe probe: 13.1 GB/s host->device -> pcie_frac 0.00 (default 0.55)",
    "mntq generate: native pack: C:\\packs\\x experts (largest blob 0.84 MB), token embedding type 20",
    "mntq generate: 772 MiB of weights loaded from C:\\packs\\x (252 canonical tensors skipped: served natively)",
    "mntq generate: 250 native projection matrices, 801.25 MiB of weights",
    "mntq generate: PLE on, table 160003584 rows of C:\\gguf\\m.gguf",
    "mntq generate: expert arena: cudaHostRegister PORTABLE ok; using 4 KB pages",
    "mntq generate: loaded 6.89 GiB at 1.19 GiB/s",
    "mntq generate: expert cache 5554 slots, 3.74 GiB of VRAM; policy is",
    "mntq generate: pre-filled 5554 of 5554 slots from the profile; slot 0 verified",
    "mntq generate: session is up (engine 1.9.0)",
]


class LoadStagesTest(unittest.TestCase):
    def feed(self, lines):
        p = new_load_progress()
        for line in lines:
            load_progress_apply(p, line)
        return p

    def test_stages_follow_the_engine(self):
        p = self.feed(LINES[:1])
        self.assertEqual(p["stage"], "starting")            # (a probe line says nothing yet)
        p = self.feed(LINES[:3])
        self.assertEqual(p["stage"], "weights")
        self.assertEqual(p["detail"], "772 MiB of weights read")
        p = self.feed(LINES[:5])                            # (PLE on: the experts' turn)
        self.assertEqual(p["stage"], "experts")
        self.assertEqual(p["label"], "Loading the experts into RAM")
        p = self.feed(LINES[:7])                            # (the arena read in bulk, then reported)
        self.assertEqual(p["detail"], "6.89 GiB of experts loaded into RAM")
        p = self.feed(LINES[:8])                            # (the cache sized: the counts begin)
        self.assertEqual((p["stage"], p["done"], p["total"], p["unit"]), ("cache", None, 5554, "experts"))
        p = self.feed(LINES[:9])
        self.assertEqual((p["done"], p["total"]), (5554, 5554))
        p = self.feed(LINES)                                # (session up: almost ready)
        self.assertEqual(p["stage"], "up")
        self.assertIsNone(p["done"])

    def test_percent_interpolates_only_reported_counts(self):
        p = self.feed(LINES[:8])                            # (cache sized, nothing filled: its base)
        self.assertEqual(load_snapshot(p)["pct"], 62)
        p = self.feed(LINES[:4])                            # (weights: no counts, the stage's base)
        self.assertEqual(load_snapshot(p)["pct"], 8)
        p = self.feed(LINES[:9])                            # (filled: the cache band's top)
        self.assertEqual(load_snapshot(p)["pct"], 88)
        p = self.feed(LINES)
        self.assertEqual(load_snapshot(p)["pct"], 92)

    def test_snapshot_elapsed_and_a_finished_load_is_left_alone(self):
        t0 = time.time()
        p = new_load_progress()
        p["started"] = t0
        snap = load_snapshot(p, now=t0 + 42)
        self.assertEqual(snap["elapsed_s"], 42.0)
        p.update(state="done", stage="done", label="Ready")
        load_progress_apply(p, LINES[4])                    # (a late log line cannot reopen a finished load)
        self.assertEqual((p["state"], p["stage"]), ("done", "done"))
        self.assertEqual(load_snapshot(p, now=t0 + 1)["pct"], 100)
        self.assertIsNone(load_snapshot(None))

    def test_auto_cache_line_is_not_the_final_fill(self):
        p = self.feed(["mntq generate: expert cache auto: 4.64 GiB free, 700 MiB reserved -> 5035 slots"])
        self.assertNotEqual(p["total"], 5035)               # (auto's estimate, shrunk right after)


def fake_service(engine, **kw):
    svc = object.__new__(Service)
    svc.engine = engine
    svc.status_lock = threading.Lock()
    svc.reload = kw.get("reload")
    svc.model_restart = kw.get("model_restart")
    return svc


class LoadInfoTest(unittest.TestCase):
    def test_engine_load_wins(self):
        p = new_load_progress()
        load_progress_apply(p, LINES[7])
        svc = fake_service(SimpleNamespace(load_progress=p))
        snap = svc.load_info()
        self.assertEqual((snap["state"], snap["stage"], snap["pct"]), ("loading", "cache", 62))

    def test_failed_load_is_reported(self):
        p = new_load_progress()
        p.update(state="failed", label="The engine did not start")
        snap = fake_service(SimpleNamespace(load_progress=p)).load_info()
        self.assertEqual(snap["state"], "failed")

    def test_done_load_is_none(self):
        p = new_load_progress()
        p.update(state="done", stage="done")
        self.assertIsNone(fake_service(SimpleNamespace(load_progress=p)).load_info())

    def test_reload_then_switch_fallbacks(self):
        svc = fake_service(SimpleNamespace(), reload={"state": "running", "to": 32768, "started": time.time()})
        snap = svc.load_info()
        self.assertEqual((snap["stage"], snap["pct"]), ("reload", 10))
        self.assertIn("32768", snap["label"])
        svc = fake_service(SimpleNamespace(), model_restart={"to": "mntq-x.json", "started": time.time()})
        self.assertEqual(svc.load_info()["stage"], "switch")
        self.assertIsNone(fake_service(SimpleNamespace()).load_info())


class FakeProc2:
    def __init__(self):
        self.killed = False

    def kill(self):
        self.killed = True


class CancelLoadTest(unittest.TestCase):
    def test_cancel_kills_the_loading_engine_and_leaves_no_bar(self):
        p = new_load_progress()
        load_progress_apply(p, LINES[4])                     # (experts stage: loading)
        proc = FakeProc2()
        svc = fake_service(SimpleNamespace(load_progress=p, proc=proc))
        self.assertEqual(svc.cancel_load(), {"cancelled": True, "phase": "loading"})
        self.assertTrue(proc.killed)
        self.assertTrue(svc._load_cancelled)
        p.update(state="failed", label="The engine did not start", ended=time.time())
        self.assertIsNone(svc.load_info())                   # (no bar left behind: simply unloaded)

    def test_cancelled_load_stays_unloaded_until_explicit_load(self):
        # (a queued or retrying request must not restart the engine behind the cancel's back)
        svc = fake_service(SimpleNamespace(alive=lambda: False, load_progress=None))
        svc._engine_start = threading.Lock()
        svc._load_cancelled = True
        with self.assertRaises(RuntimeError):
            svc.ensure_engine()

    def test_cancel_refuses_when_nothing_is_loading(self):
        svc = fake_service(SimpleNamespace(load_progress=None, proc=FakeProc2()))
        self.assertFalse(svc.cancel_load()["cancelled"])
        p = new_load_progress()
        p.update(state="done", stage="done", label="Ready", ended=time.time())
        svc = fake_service(SimpleNamespace(load_progress=p, proc=FakeProc2()))
        self.assertFalse(svc.cancel_load()["cancelled"])


class PlaceholderTest(unittest.TestCase):
    def test_placeholder_reads_not_alive_without_a_context(self):
        for cls in (StrataEngine, LlamaServerEngine):
            e = _placeholder_engine(cls)
            self.assertFalse(e.alive())
            self.assertEqual(e.max_context, 0)
            self.assertEqual(e.load_progress["state"], "loading")
            self.assertEqual(load_snapshot(e.load_progress)["pct"], 2)


if __name__ == "__main__":
    unittest.main()
