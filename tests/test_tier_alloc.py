"""Manual memory tiering (serve/tier_alloc.py + serve/models.py's apply + serve/server.py's launch):
a VRAM/RAM target in GB becomes the reserve / RAM-cap flags each engine lane accepts, clamped to
96% of the physical tier and never below the manual 300 MiB reserve floor, and stored on the config
as tier_mode/manual_*_target_gb.  No GPU or engine process: the machine probe is patched.

    python -m unittest tests.test_tier_alloc -v     (from the repo root)
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import models, tier_alloc
from serve.server import _raise_vram_reserve, engine_args


def flag(args, name):
    return args[args.index(name) + 1] if name in args[:-1] else None


class ClampTest(unittest.TestCase):
    def test_vram_ceiling_96pct_and_reserve(self):
        c = tier_alloc.clamp_targets(99.0, 16.0, vram_total_gb=8.0, ram_total_gb_v=32.0)
        self.assertEqual(c["vram_gb"], 7.68)                       # (96% of 8 GB)
        self.assertEqual(c["reserve_mib"], round((8.0 - 7.68) * 1024))
        self.assertEqual(c["ram_gb"], 16.0)
        self.assertEqual(c["clamped"], ["vram"])

    def test_reserve_floor_300_mib(self):
        c = tier_alloc.clamp_targets(7.9, 0.0, vram_total_gb=8.0, ram_total_gb_v=32.0,
                                     static_gb=1.5, kv_gb=0.3)
        self.assertEqual(c["vram_gb"], 7.68)
        self.assertGreaterEqual(c["reserve_mib"], tier_alloc.MIN_RESERVE_MIB)
        self.assertEqual(tier_alloc.MIN_RESERVE_MIB, 300)

    def test_vram_floor_is_static_plus_kv(self):
        c = tier_alloc.clamp_targets(0.6, None, vram_total_gb=8.0, ram_total_gb_v=32.0,
                                     static_gb=1.5, kv_gb=0.3)
        self.assertEqual(c["vram_gb"], 1.8)

    def test_ram_clamps_to_96pct_of_system(self):
        c = tier_alloc.clamp_targets(None, 999.0, vram_total_gb=8.0, ram_total_gb_v=32.0)
        self.assertEqual(c["ram_gb"], 30.72)
        self.assertIsNone(c["vram_gb"])
        self.assertEqual(c["clamped"], ["ram"])

    def test_unknown_totals_clamp_only_at_sanity_bounds(self):
        c = tier_alloc.clamp_targets(7.5, 12.0)
        self.assertEqual((c["vram_gb"], c["ram_gb"]), (7.5, 12.0))
        self.assertIsNone(c["reserve_mib"])                        # (no total: no reserve invented)


class PreviewTest(unittest.TestCase):
    def test_ssd_remainder(self):
        p = tier_alloc.preview(19.8, 7.5, 12.0, static_gb=1.5, kv_gb=0.3)
        # (VRAM weights = target - KV - 300 MiB reserve = 6.907 GB; SSD = 19.8 - 6.907 - 12)
        self.assertAlmostEqual(p["vram_weights_gb"], 6.91, places=1)
        self.assertAlmostEqual(p["ssd_gb"], 0.89, places=1)
        self.assertAlmostEqual(p["ssd_pct"], 4.5, places=0)

    def test_ram_weights_capped_by_resident_experts(self):
        # (a 12 GB RAM target over a 6.9 GB expert arena: the preview counts 6.9 GB of RAM weights)
        p = tier_alloc.preview(19.8, 4.9, 12.5, static_gb=1.5, kv_gb=0.0, ram_resident_gb=6.9)
        self.assertAlmostEqual(p["ssd_gb"], 19.8 - (4.9 - 300 / 1024) - 6.9, places=1)

    def test_ssd_never_negative_and_static_is_the_floor(self):
        p = tier_alloc.preview(10.0, 7.5, 16.0, static_gb=1.5, kv_gb=0.3)
        self.assertEqual(p["ssd_gb"], 0.0)
        p2 = tier_alloc.preview(10.0, 2.0, 0.0, static_gb=1.5, kv_gb=0.3)
        self.assertEqual(p2["vram_weights_gb"], 1.5)               # (weights never below static)


class FlagTranslationTest(unittest.TestCase):
    def test_qwen_glm(self):
        c = tier_alloc.clamp_targets(7.5, 12.0, 8.0, 32.0)
        args, env, _ = tier_alloc.manual_flags("qwen", c)
        self.assertEqual(args["--vram-reserve-mib"], str(c["reserve_mib"]))
        self.assertEqual(args["--expert-cache"], "auto")
        self.assertEqual(env["STRATA_SERVE_FREE_FLOOR_MIB"], str(c["reserve_mib"]))
        self.assertEqual(env["MNTQ_EXPERT_RAM_GB"], "12")

    def test_deepseek(self):
        c = tier_alloc.clamp_targets(7.5, 16.0, 8.0, 32.0)
        args, env, _ = tier_alloc.manual_flags("deepseek", c)
        self.assertEqual(args["--reserve-mib"], str(c["reserve_mib"]))
        self.assertEqual(args["--ssd-cache"], "16")
        self.assertEqual(env, {})

    def test_minimax_reserve_gb_only(self):
        c = tier_alloc.clamp_targets(7.5, 16.0, 8.0, 32.0)
        args, env, _ = tier_alloc.manual_flags("minimax", c)
        self.assertEqual(float(args["--reserve-gb"]), c["reserve_gb"])
        self.assertNotIn("--cache-gb", args)


def _qwen_cfg():
    return {"args": ["--pack", "packdir", "--native", "model.gguf", "--max-context", "32768",
                     "--vram-reserve-mib", "500", "--expert-cache", "999", "--kv", "fp16"],
            "gpu": [0], "model_name": "qwen4exp", "installer": {"family": "qwen"}, "env": {}}


class ApplyTest(unittest.TestCase):
    def _apply(self, cfg, **tier):
        s = dict(models.shown_settings(cfg))
        s.update(tier)
        with mock.patch.object(models, "machine_gpus", return_value=[{"index": 0, "name": "GPU", "vram_gb": 8.0}]), \
             mock.patch.object(tier_alloc, "ram_total_gb", return_value=32.0):
            return models.apply(cfg, s)

    def test_manual_save_writes_targets_and_flags(self):
        out = self._apply(_qwen_cfg(), tier_mode="manual", manual_vram_target_gb=7.5,
                          manual_ram_target_gb=12.0)
        self.assertEqual(out["tier_mode"], "manual")
        self.assertEqual(out["manual_vram_target_gb"], 7.5)
        self.assertEqual(out["manual_ram_target_gb"], 12.0)
        self.assertEqual(flag(out["args"], "--vram-reserve-mib"), str(round((8.0 - 7.5) * 1024)))
        self.assertEqual(flag(out["args"], "--expert-cache"), "auto")   # (the calibrated 999 gives way)
        self.assertEqual(out["env"]["MNTQ_EXPERT_RAM_GB"], "12")
        self.assertEqual(out["env"]["STRATA_SERVE_FREE_FLOOR_MIB"], flag(out["args"], "--vram-reserve-mib"))

    def test_manual_save_clamps_unsafe_targets(self):
        out = self._apply(_qwen_cfg(), tier_mode="manual", manual_vram_target_gb=99.0,
                          manual_ram_target_gb=999.0)
        self.assertEqual(out["manual_vram_target_gb"], 7.68)       # (96% of the 8 GB card)
        self.assertEqual(out["manual_ram_target_gb"], 30.72)       # (96% of 32 GB)

    def test_manual_save_replaces_stale_env_aliases(self):
        cfg = _qwen_cfg()
        cfg["env"] = {"MNTQ_SERVE_FREE_FLOOR_MIB": "9999", "MNTQ_EXPERT_RAM_GB": "3"}
        out = self._apply(cfg, tier_mode="manual", manual_vram_target_gb=7.5, manual_ram_target_gb=10.5)
        env = out["env"]
        floors = {k: v for k, v in env.items() if "SERVE_FREE_FLOOR" in k}
        self.assertEqual(floors, {"STRATA_SERVE_FREE_FLOOR_MIB": str(round((8.0 - 7.5) * 1024))})
        self.assertEqual(env["MNTQ_EXPERT_RAM_GB"], "10.5")
        self.assertNotIn("STRATA_EXPERT_RAM_GB", env)

    def test_manual_needs_a_vram_target(self):
        with self.assertRaises(ValueError):
            self._apply(_qwen_cfg(), tier_mode="manual", manual_vram_target_gb="",
                        manual_ram_target_gb=12.0)

    def test_auto_removes_manual_keys_and_env(self):
        cfg = _qwen_cfg()
        cfg.update(tier_mode="manual", manual_vram_target_gb=7.5, manual_ram_target_gb=12.0)
        cfg["env"] = {"MNTQ_SERVE_FREE_FLOOR_MIB": "512"}    # (on disk the name users see)
        out = self._apply(cfg, tier_mode="auto")
        for k in models.TIER_KEYS:
            self.assertNotIn(k, out)
        self.assertNotIn("MNTQ_SERVE_FREE_FLOOR_MIB", out.get("env") or {})
        self.assertNotIn("STRATA_SERVE_FREE_FLOOR_MIB", out.get("env") or {})

    def test_settings_round_trip(self):
        out = self._apply(_qwen_cfg(), tier_mode="manual", manual_vram_target_gb=7.5,
                          manual_ram_target_gb=12.0)
        shown = models.shown_settings(out)
        self.assertEqual(shown["tier_mode"], "manual")
        self.assertEqual(shown["manual_vram_target_gb"], 7.5)


class LaunchTest(unittest.TestCase):
    def test_manual_floor_is_300_not_the_auto_500(self):
        args = ["--vram-reserve-mib", "100"]
        self.assertEqual(flag(_raise_vram_reserve(list(args), tier_alloc.MIN_RESERVE_MIB),
                              "--vram-reserve-mib"), "300")
        self.assertEqual(flag(_raise_vram_reserve(list(args)), "--vram-reserve-mib"), "500")

    def test_engine_args_reasserts_manual_over_calibrated_args(self):
        cfg = {"args": ["--vram-reserve-mib", "500", "--expert-cache", "999"],
               "gpu": [0], "backend": "cuda", "installer": {"family": "qwen"},
               "tier_mode": "manual", "manual_vram_target_gb": 7.5, "manual_ram_target_gb": 12.0}
        with mock.patch.object(models, "machine_gpus", return_value=[{"index": 0, "name": "GPU", "vram_gb": 8.0}]), \
             mock.patch.object(tier_alloc, "ram_total_gb", return_value=32.0):
            out = engine_args(cfg)
        self.assertEqual(flag(out, "--vram-reserve-mib"), str(round((8.0 - 7.5) * 1024)))
        self.assertEqual(flag(out, "--expert-cache"), "auto")


class QwenParallelTest(unittest.TestCase):
    def test_qwen_keys_expose_parallel_1_to_4(self):
        self.assertIn("parallel", models.QWEN_KEYS)
        cfg = _qwen_cfg()
        shown = models.shown_settings(cfg)
        self.assertEqual(shown["parallel"], 1)                    # (the engine default, read from no flag)
        out = models.apply(cfg, {**shown, "parallel": 2})
        self.assertEqual(flag(out["args"], "--parallel"), "2")
        self.assertEqual(models.shown_settings(out)["parallel"], 2)
        out4 = models.apply(cfg, {**shown, "parallel": 4})
        self.assertEqual(flag(out4["args"], "--parallel"), "4")
        out1 = models.apply(cfg, {**shown, "parallel": 1})
        self.assertIsNone(flag(out1["args"], "--parallel"))       # (1 is the default: no flag written)
        for bad in (0, 5, "x"):
            with self.assertRaises(ValueError):
                models.apply(cfg, {**shown, "parallel": bad})


if __name__ == "__main__":
    unittest.main()
