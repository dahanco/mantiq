"""The Monitor's "Model Tiering & Memory Fill" join-up (serve/memory_tiers.py, GET /metrics'
memory_tiers): VRAM's parts and fill, the expert cache's slots, the RAM tier inside system RAM,
the model's VRAM / RAM / SSD split (the engine's reported trio, else the model file's remainder),
and the graceful empty state with no model loaded.  Pure dicts in, no GPU or engine process:

    python -m unittest tests.test_memory_tiers -v     (from the repo root)
"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.memory_tiers import GIB, build
from serve.server import Service, StrataEngine

NOW = 1_700_000_000.0
ENG = {"experts": 10240, "vram_slots": 2485, "vram_gb": 3.0, "ram_slots": 4000, "ram_gb": 9.0,
       "engine_kind": "qwen"}
STAT = {"time": NOW - 2, "vram_used": 2000, "vram_slots": 2485, "ram_used": 3000, "ram_slots": 4000,
        "vram_gb": 2.7, "ram_gb": 9.0, "disk_gb": 7.3, "vram_hit": 0.62, "ram_fetch": 38.0, "disk": 12.0,
        "disk_mb": 11.4, "tok_s": 20.0}
GMAP = [{"total": 16 * GIB, "free": 2 * GIB, "slots": 2485, "kv_ram": 2 * GIB,
         "parts": {"weights": 5 * GIB, "kv": 1 * GIB, "pool": 3 * GIB, "act": GIB,
                   "rest": 3 * GIB, "other": GIB}}]
HW = {"gpu_mem_used": 14 * GIB, "gpu_mem_total": 16 * GIB, "ram_used": 20 * GIB, "ram_total": 32 * GIB,
      "disk_read_mb": 42.0}


class FillTest(unittest.TestCase):
    def test_engine_trio_split_and_slots(self):
        mt = build(ENG, dict(STAT), GMAP, HW, model_bytes=None, loaded=True, now=NOW)
        self.assertTrue(mt["loaded"] and mt["live"])
        d = mt["distribution"]
        self.assertEqual(d["basis"], "engine")
        self.assertAlmostEqual(d["total_bytes"] / GIB, 19.0)
        self.assertEqual((d["vram_pct"], d["ram_pct"], d["ssd_pct"]), (14.2, 47.4, 38.4))
        self.assertEqual(mt["expert_slots"], {"used": 2000, "total": 2485, "pct": 80.5})
        self.assertEqual(mt["total_experts"], 10240)
        self.assertEqual(mt["vram_hit"], 0.62)

    def test_vram_breakdown_from_gpu_map(self):
        mt = build(ENG, dict(STAT), GMAP, HW, None, True, NOW)
        v = mt["vram"]
        self.assertEqual((v["static_bytes"], v["kv_bytes"], v["expert_cache_bytes"]), (5 * GIB, GIB, 3 * GIB))
        self.assertEqual(v["used_bytes"], 14 * GIB)
        self.assertEqual(v["other_bytes"], 5 * GIB)          # (act + rest + other, lumped)
        self.assertEqual(v["pct"], 87.5)

    def test_ram_tier_inside_system_ram(self):
        mt = build(ENG, dict(STAT), GMAP, HW, None, True, NOW)
        r = mt["ram"]
        self.assertEqual(r["tier_bytes"], 11 * GIB)          # (9 GB expert tier + 2 GB streamed KV)
        self.assertEqual(r["tier_pct_of_system"], 34.4)
        self.assertEqual(r["system_pct"], 62.5)
        self.assertEqual(r["experts_resident"], 3000)
        self.assertAlmostEqual(r["serve_share"], 38 / 50)

    def test_ssd_remainder_and_streaming(self):
        mt = build(ENG, dict(STAT), GMAP, HW, None, True, NOW)
        self.assertEqual(mt["ssd"]["remaining_bytes"], int(round(7.3 * GIB)))
        self.assertEqual(mt["ssd"]["pct_of_model"], 38.4)
        self.assertEqual(mt["ssd"]["disk_read_mb_s"], 42.0)
        self.assertEqual(mt["ssd"]["experts_per_tok"], 12.0)
        self.assertEqual(mt["ssd"]["mb_s"], 228.0)           # (11.4 MB/tok at 20 tok/s)

    def test_file_remainder_when_engine_reports_no_disk_gb(self):
        stat = {k: v for k, v in STAT.items() if k != "disk_gb"}
        mt = build(ENG, stat, GMAP, HW, model_bytes=24 * GIB, loaded=True, now=NOW)
        d = mt["distribution"]
        self.assertEqual(d["basis"], "file")
        self.assertEqual(d["ssd_bytes"], 24 * GIB - int(round(2.7 * GIB)) - 9 * GIB - 5 * GIB)
        self.assertEqual(d["vram_bytes"], int(round(2.7 * GIB)) + 5 * GIB)   # (pool + static weights)

    def test_hardware_only_without_gpu_map_or_stat_gb(self):
        mt = build({"experts": 10240, "vram_slots": 2485}, None, None, HW, 19 * GIB, True, NOW)
        self.assertFalse(mt["live"])
        self.assertEqual(mt["vram"]["pct"], 87.5)
        self.assertIsNone(mt["vram"]["static_bytes"])
        self.assertEqual(mt["expert_slots"]["total"], 2485)
        self.assertIsNone(mt["expert_slots"]["used"])
        self.assertIsNone(mt["distribution"])                # (no tier GBs reported: nothing invented)
        self.assertEqual(mt["ram"]["system_pct"], 62.5)

    def test_stale_stat_is_not_live_but_keeps_its_counts(self):
        stat = dict(STAT, time=NOW - 3600)
        mt = build(ENG, stat, GMAP, HW, None, True, NOW)
        self.assertFalse(mt["live"])
        self.assertEqual(mt["expert_slots"]["used"], 2000)

    def test_start_log_facts_fill_the_gb_less_lane(self):
        # (the Qwen native serve lane: INFO has slots but no GB, no STAT, no GPU map - the start
        # log's cache/RAM/weights figures arrive as engine facts instead)
        eng = {"experts": 10240, "vram_slots": 2483, "vram_gb": 1.67, "ram_gb": 6.89,
               "static_gb": 1.54, "engine_kind": "qwen"}
        mt = build(eng, None, None, HW, model_bytes=13 * GIB, loaded=True, now=NOW)
        self.assertEqual(mt["vram"]["expert_cache_bytes"], int(round(1.67 * GIB)))
        self.assertEqual(mt["vram"]["static_bytes"], int(round(1.54 * GIB)))
        self.assertEqual(mt["ram"]["tier_bytes"], int(round(6.89 * GIB)))
        d = mt["distribution"]
        self.assertEqual(d["basis"], "file")
        self.assertEqual(d["total_bytes"], 13 * GIB)
        self.assertEqual(d["ssd_bytes"], 13 * GIB - int(round(1.67 * GIB)) - int(round(6.89 * GIB))
                         - int(round(1.54 * GIB)))

    def test_ple_and_arena_copies_are_not_counted_as_ssd(self):
        # (the Qwen arena lane: the arena holds every expert incl. the VRAM cache's copies, and the
        # PLE table is warmed into the file cache - resident in RAM.  Model 19.8 GiB: static 1.54 +
        # VRAM cache 1.67 + arena-only RAM 5.22 + PLE 10.7 leaves ~0.67 GiB genuinely elsewhere)
        eng = {"experts": 10240, "vram_slots": 2483, "vram_gb": 1.67, "ram_gb": 6.89,
               "ram_includes_vram": 1, "static_gb": 1.54, "ple_ram_gb": 10.7, "emb_ram_gb": 0.27,
               "engine_kind": "qwen"}
        mt = build(eng, None, None, HW, model_bytes=round(19.8 * GIB), loaded=True, now=NOW)
        d = mt["distribution"]
        self.assertEqual(d["basis"], "file")
        self.assertEqual(d["total_bytes"], round(19.8 * GIB))
        self.assertAlmostEqual(d["ram_bytes"] / GIB, 6.89 - 1.67 + 10.7 + 0.27, places=1)
        self.assertAlmostEqual(d["ssd_bytes"] / GIB, 19.8 - 1.54 - 1.67 - (6.89 - 1.67 + 10.7 + 0.27), places=1)
        self.assertAlmostEqual(mt["ram"]["tier_bytes"] / GIB, 16.19, places=1)
        self.assertEqual(mt["ram"]["ple_bytes"], int(round(10.7 * GIB)))
        self.assertEqual(mt["ram"]["emb_bytes"], int(round(0.27 * GIB)))

    def test_partial_ple_warm_counts_only_the_warmed_prefix(self):
        # (Q4_K_M shape: arena 18.77 GiB of experts, a 38.1 GiB PLE table of which only a prefix was
        # warmed - the widget's RAM tier gains exactly that prefix, the rest stays in the remainder)
        eng = {"experts": 10240, "vram_slots": 264, "vram_gb": 0.49, "ram_gb": 18.77,
               "ram_includes_vram": 1, "static_gb": 2.14, "ple_ram_gb": 8.0, "emb_ram_gb": 0.33,
               "engine_kind": "qwen"}
        mt = build(eng, None, None, HW, model_bytes=round(60.2 * GIB), loaded=True, now=NOW)
        d = mt["distribution"]
        self.assertAlmostEqual(d["ram_bytes"] / GIB, 18.77 - 0.49 + 8.0 + 0.33, places=1)
        self.assertAlmostEqual(d["ssd_bytes"] / GIB, 60.2 - 2.14 - 0.49 - (18.77 - 0.49 + 8.0 + 0.33), places=1)
        self.assertAlmostEqual(mt["ram"]["tier_bytes"] / GIB, 26.61, places=1)

    def test_from_gguf_resident_line_gives_ram_gb(self):
        # (the from-GGUF lane's startup line - the Q6_K case that left the widget without a distribution:
        # "8756 experts (20.13 GiB of 23.55) resident in RAM (14.34 GiB pinned)" - the resident figure is
        # the RAM tier, and it is the GPU tiers' complement, so NOT ram_includes_vram)
        log = (
            "mntq generate: native pack: X experts (largest blob 2.58 MB), token embedding type 14 in "
            "mapped host memory (398 MiB)\n"
            "mntq generate: experts: 8756 experts (20.13 GiB of 23.55) resident in RAM (14.34 GiB pinned), "
            "the rest read from the model file when routed\n"
            "mntq generate: expert cache 181 slots, 0.41 GiB of VRAM; policy is\n"
            "mntq generate: PLE table: 10.7 GiB warmed into the file cache (12.8 s)\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "engine.log"
            p.write_text(log, encoding="utf-8")
            ns = SimpleNamespace(log_path=str(p), info={})
            StrataEngine._context_cost(ns, 0)
        self.assertAlmostEqual(ns.tier_facts["ram_gb"], 20.13, places=2)
        self.assertNotIn("ram_includes_vram", ns.tier_facts)
        self.assertAlmostEqual(ns.tier_facts["ple_ram_gb"], 10.7, places=2)
        self.assertAlmostEqual(ns.tier_facts["emb_ram_gb"], 398 / 1024, places=3)

    def _svc(self, weights_file=None, model_dir=None, spawn=None):
        svc = object.__new__(Service)
        svc.weights_file = weights_file
        svc.model_dir = model_dir
        svc.engine = SimpleNamespace(spawn=spawn)
        return svc

    def test_model_size_sums_split_gguf_shards(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model-00001-of-00002.gguf").write_bytes(b"x" * 1000)
            (d / "model-00002-of-00002.gguf").write_bytes(b"y" * 2000)
            svc = self._svc(weights_file=d / "model-00001-of-00002.gguf")
            self.assertEqual(svc._model_size_bytes(), 3000)

    def test_model_size_sums_a_pack_directory(self):
        # (a directory model - DS4/MM3 pack: no weights file, the spawn's --pack folder holds the shards)
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / "pack"
            pack.mkdir()
            (pack / "model-00001-of-00002.safetensors").write_bytes(b"x" * 3000)
            (pack / "model-00002-of-00002.safetensors").write_bytes(b"y" * 4000)
            (pack / "config.json").write_bytes(b"{}")
            svc = self._svc(model_dir=Path(d), spawn=("exe", ["--pack", str(pack)], None, None, {}))
            self.assertEqual(svc._model_size_bytes(), 7002)

    def test_model_size_resolves_relative_spawn_paths(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model.gguf").write_bytes(b"x" * 1234)
            svc = self._svc(model_dir=d, spawn=("exe", ["--native", "model.gguf"], str(d), None, {}))
            self.assertEqual(svc._model_size_bytes(), 1234)

    def test_no_model_loaded_is_an_empty_state(self):
        mt = build({}, None, None, HW, None, loaded=False, now=NOW)
        self.assertFalse(mt["loaded"])
        self.assertIsNone(mt["distribution"])
        self.assertIsNone(mt["expert_slots"]["total"])
        self.assertIsNone(mt["ssd"]["remaining_bytes"])
        self.assertEqual(mt["vram"]["pct"], 87.5)            # (the machine's own use still reads)
        mt2 = build({}, None, None, {}, None, loaded=False, now=NOW)
        self.assertIsNone(mt2["vram"]["pct"])
        self.assertIsNone(mt2["ram"]["system_pct"])


if __name__ == "__main__":
    unittest.main()
