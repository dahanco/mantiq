"""The dashboard's load bar: the engine load's stages, counts and percent (serve/server.py's load tracker).

`load_progress_apply` turns the engine's own start lines (narrate_start's feed) into the tracked progress -
weights, experts into RAM, filling the GPU's expert cache (the counts the engine itself reports: its slots,
its pre-fill), almost ready - and `load_snapshot` adds the percent and elapsed seconds the dashboard shows.
Service.load_info picks the snapshot up (else a context reload's, else a pending switch's).  The placeholder
engine (main's early dashboard: serve() answers /health while the engine loads on the same object) reads
not-alive with no context.  No GPU, no engine process:

    python -m unittest tests.test_load_progress -v     (from the repo root)
"""
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import (ByteTokenizer, FairLock, LlamaServerEngine, MockEngine, Service, StrataEngine,
                          _mb_delta, _placeholder_engine, load_progress_apply, load_snapshot,
                          load_total_bytes, narrate_start, new_load_progress)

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
        p = self.feed(LINES[:8])                            # (cache sized: the arena anchor already read
        self.assertEqual(load_snapshot(p)["pct"], 97)       #  every megabyte in - only the fill remains)
        p = self.feed(LINES[:4])                            # (weights: no counts, the stage's base)
        self.assertEqual(load_snapshot(p)["pct"], 8)
        p = self.feed(LINES[:9])                            # (filled: still capped below ready)
        self.assertEqual(load_snapshot(p)["pct"], 97)
        p = self.feed(LINES)
        self.assertEqual(load_snapshot(p)["pct"], 97)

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

    def test_stale_snapshot_on_a_running_engine_is_healed(self):
        # (a start path that never rewrote its snapshot leaves loading/failed standing on an engine
        # that is up and answering: load_info heals it to done instead of reporting a load forever,
        # unless a start is in flight right now)
        for state in ("loading", "failed"):
            p = new_load_progress()
            p.update(state=state, label="The engine did not start")
            svc = fake_service(SimpleNamespace(load_progress=p, alive=lambda: True, max_context=8192))
            self.assertIsNone(svc.load_info(), state)
            self.assertEqual(p["state"], "done")
            self.assertEqual(p["stage"], "done")
        # (a start in flight: _engine_start held, as main/ensure_engine hold it across a start)
        p = new_load_progress()
        svc = fake_service(SimpleNamespace(load_progress=p, alive=lambda: True, max_context=8192))
        svc._engine_start = threading.Lock()
        svc._engine_start.acquire()
        try:
            self.assertEqual(svc.load_info()["state"], "loading")
        finally:
            svc._engine_start.release()
        # (up but no context yet: still the start's own snapshot)
        p = new_load_progress()
        svc = fake_service(SimpleNamespace(load_progress=p, alive=lambda: True, max_context=0))
        self.assertEqual(svc.load_info()["state"], "loading")
        self.assertEqual(p["state"], "loading")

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


class MegaBytesTest(unittest.TestCase):
    def test_mapped_experts_line_starts_the_experts_stage(self):
        # (the from-GGUF path has no PLE/arena line: without this the label sat on "weights"
        # while the whole file was already being faulted in)
        p = new_load_progress()
        load_progress_apply(p, "mntq generate: experts read from the model file (1 mapped), a staging ring of 520")
        self.assertEqual(p["stage"], "experts")
    def test_total_from_pack_and_native_files(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack"; pack.mkdir()
            with open(pack / "experts.bin", "wb") as f:
                f.truncate(10 * 1024 * 1024)
            native = Path(d) / "model.gguf"
            with open(native, "wb") as f:
                f.truncate(4 * 1024 * 1024)
            self.assertEqual(load_total_bytes(["--pack", str(pack), "--native", str(native)]), 10 * 1024 * 1024)
            self.assertEqual(load_total_bytes(["--native", str(native)]), 4 * 1024 * 1024)
            self.assertIsNone(load_total_bytes([]))
            self.assertIsNone(load_total_bytes(["--pack", str(Path(d) / "nope")]))

    def test_pct_follows_megabytes_not_stages(self):
        p = new_load_progress()
        p.update(stage="experts", mb_done=500, mb_total=1000)
        self.assertEqual(load_snapshot(p)["pct"], 50)
        p["mb_done"] = 1000                                # (all read, still loading: capped below 100;
        self.assertEqual(load_snapshot(p, now=p["started"] + 30)["pct"], 97)   #  the display catches up)
        p2 = new_load_progress()
        p2.update(stage="experts")                         # (no reading yet: the stage share stands)
        self.assertEqual(load_snapshot(p2)["pct"], 30)

    def test_split_gguf_total_sums_every_shard(self):
        with tempfile.TemporaryDirectory() as d:
            for name, size in (("model-00001-of-00002.gguf", 4), ("model-00002-of-00002.gguf", 6),
                               ("model-00001-of-00003.gguf", 99)):
                with open(Path(d) / name, "wb") as f:
                    f.truncate(size * 1024 * 1024)
            first = str(Path(d) / "model-00001-of-00002.gguf")
            self.assertEqual(load_total_bytes(["--native", first]), 10 * 1024 * 1024)

    def test_completed_cache_keeps_the_megabyte_percent(self):
        # (after the fill the RAM tier still copies: the bar must keep following megabytes read,
        # not sit frozen at the cache band's top)
        p = new_load_progress()
        p.update(stage="cache", done=8, total=8, unit="experts", mb_done=450, mb_total=1000)
        self.assertEqual(load_snapshot(p)["pct"], 45)

    def test_mb_delta_takes_reads_when_memory_stays_flat(self):
        # (the from-GGUF RAM-tier copy: pinned pages grow as mapped source pages are trimmed, so
        # memory alone sits still while gigabytes are read)
        self.assertEqual(_mb_delta(0, 14 * 1024 * 1024 * 1024), 14 * 1024)
        self.assertEqual(_mb_delta(500 * 1024 * 1024, 10 * 1024 * 1024), 500)
        self.assertEqual(_mb_delta(-1024, None), 0)
        # (and when reads are memcpy page faults, not ReadFile: private working set still climbs)
        self.assertEqual(_mb_delta(0, 0, 11 * 1024 * 1024 * 1024), 11 * 1024)

    def test_resident_line_anchors_megabytes(self):
        p = new_load_progress()
        p["mb_total"] = 40000
        load_progress_apply(p, "mntq generate: experts: 4444 experts (13.83 GiB of 31.88) resident in RAM (8.00 GiB pinned)")
        self.assertEqual(p["mb_done"], int(31.88 * 1024))
        self.assertEqual(p["detail"], "4,444 experts resident in RAM")

    def test_silent_copy_eases_between_anchors(self):
        # (after the fill completes the RAM-tier copy has no moving counter: the bar eases by elapsed
        # time from the measured reading toward the cap, never backwards, never past it)
        p = new_load_progress()
        p.update(stage="cache", done=8, total=8, unit="experts", mb_done=450, mb_total=1000,
                 _seg_from_mb=450, _seg_t0=1000.0)
        self.assertEqual(load_snapshot(p, now=1000.0)["pct"], 45)
        mid = load_snapshot(p, now=1018.0)
        self.assertTrue(45 < mid["pct"] < 97, mid)
        self.assertGreater(mid["mb_done"], 450)
        self.assertEqual(load_snapshot(p, now=1000.0 + 3600)["pct"], 97)

    def test_pct_never_goes_backwards_at_the_seam(self):
        p = new_load_progress()
        p.update(stage="weights")
        t0 = p["started"]
        self.assertEqual(load_snapshot(p, now=t0)["pct"], 8)
        p.update(stage="experts", mb_done=0, mb_total=1000)   # (first megabyte reading: 0%)
        self.assertEqual(load_snapshot(p, now=t0 + 1)["pct"], 8)
        p["mb_done"] = 500
        self.assertTrue(45 <= load_snapshot(p, now=t0 + 31)["pct"] <= 50)
        self.assertNotIn("_pct_hi", load_snapshot(p, now=t0 + 32))

    def test_engine_anchors_set_megabytes(self):
        p = new_load_progress()
        p["mb_total"] = 20000
        load_progress_apply(p, "mntq generate: 772 MiB of weights loaded from x")
        self.assertEqual(p["mb_done"], 772)
        load_progress_apply(p, "mntq generate: loaded 6.89 GiB at 3.88 GiB/s")
        self.assertEqual(p["mb_done"], int(6.89 * 1024))

    def test_narrator_sets_total_and_samples(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack"; pack.mkdir()
            with open(pack / "experts.bin", "wb") as f:
                f.truncate(10 * 1024 * 1024)
            log = Path(d) / "engine.log"; log.write_text("", encoding="utf-8")
            p = new_load_progress()
            done = threading.Event()
            th = threading.Thread(target=narrate_start,
                                  args=(str(log), 0, ["--pack", str(pack)], done),
                                  kwargs={"progress": p, "proc_pid": os.getpid}, daemon=True)
            th.start()
            time.sleep(1.2)
            done.set(); th.join(5)
            self.assertEqual(p["mb_total"], 10)
            self.assertIsNotNone(p["mb_done"])


class WarmupTest(unittest.TestCase):
    def _svc(self, engine):
        svc = object.__new__(Service)
        svc.engine = engine
        svc.tok = SimpleNamespace(encode=lambda text: [7, 8, 9])
        svc.fifo = FairLock()
        return svc

    def test_warmup_generates_one_token_through_the_engine(self):
        calls = []

        def gen(ids, max_new, sampling, cancel, embeddings=None):
            calls.append((list(ids), max_new))
            yield 42

        svc = self._svc(SimpleNamespace(max_context=8192, generate=gen))
        svc.warmup_engine()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], 1)
        self.assertTrue(1 <= len(calls[0][0]) <= 256)

    def test_warmup_skips_the_mock_engine(self):
        tok = ByteTokenizer()
        mock = MockEngine(tok, "scripted answer")
        svc = self._svc(mock)
        svc.warmup_engine()
        self.assertEqual(mock._runs, 0)              # (its scripted answers are not spent on warm-up)

    def test_warmup_failure_is_swallowed(self):
        def gen(ids, max_new, sampling, cancel, embeddings=None):
            raise RuntimeError("boom")
            yield  # noqa: unreachable - makes it a generator
        svc = self._svc(SimpleNamespace(max_context=8192, generate=gen))
        svc.warmup_engine()                          # (no raise: the engine stays as loaded)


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
