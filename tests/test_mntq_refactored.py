"""Refactored mntq root: re-export integrity, menu index binding, flag extraction, hardware fallbacks.

    python -m unittest tests.test_mntq_refactored -v     (from the repo root; pytest-compatible)
"""
import argparse
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mantiq_core.builder as builder_mod
import mantiq_core.constants as constants_mod
import mantiq_core.downloader as downloader_mod
import mantiq_core.hardware as hardware_mod
import mantiq_core.runtime as runtime_mod
import mantiq_core.utils as utils_mod
import mntq


def fake_args(**over):
    a = argparse.Namespace(model=None, gguf_dir=None, draft=None, model_dir=None, backend=None,
                           yes=True, no_start=False, calibrate=False)
    for k, v in over.items():
        setattr(a, k, v)
    return a


class ReexportTest(unittest.TestCase):
    def test_core_symbols_are_the_same_objects(self):
        self.assertIs(mntq.MODELS, constants_mod.MODELS)
        self.assertIs(mntq.check_pc, hardware_mod.check_pc)
        self.assertIs(mntq.get_build_paths, builder_mod.get_build_paths)
        self.assertIs(mntq.fetch_files, downloader_mod.fetch_files)
        self.assertIs(mntq.server_command, runtime_mod.server_command)
        self.assertIs(mntq.atomic_write_json, utils_mod.atomic_write_json)

    def test_every_all_name_resolves(self):
        for name in mntq.__all__:
            self.assertTrue(hasattr(mntq, name), name)

    def test_headline_names_present(self):
        for name in ("MODELS", "configs", "config_family", "set_up", "set_up_ds4", "choose_family",
                     "main", "PY_PACKAGES", "S", "Q", "_number", "_await_port_free"):
            self.assertTrue(hasattr(mntq, name), name)

    def test_new_abstractions_reexported(self):
        for name in ("MenuChoice", "present_menu", "extract_flag_str", "extract_flag_int",
                     "SetupContext", "_resolve_previous_config", "_resolve_models_directory"):
            self.assertTrue(hasattr(mntq, name), name)


class MenuChoiceTest(unittest.TestCase):
    def test_row_binds_title_badge_description(self):
        c = utils_mod.MenuChoice(("glm", None), "GLM-5.3-Flash", None, "about it")
        self.assertEqual(c.row(), ("GLM-5.3-Flash", None, "about it"))
        self.assertEqual(c.value, ("glm", None))

    def test_frozen_and_slotted(self):
        c = utils_mod.MenuChoice(1, "one")
        with self.assertRaises(FrozenInstanceError):
            c.title = "two"  # frozen dataclass

    def test_present_menu_returns_payload_by_index(self):
        choices = [utils_mod.MenuChoice(v, str(v)) for v in ("a", "b", "c")]
        with mock.patch.object(utils_mod, "choose", return_value=2) as ch:
            self.assertEqual(utils_mod.present_menu("Q?", ["pick:"], choices, "c", True), "c")
        self.assertEqual(ch.call_args.args[3], 2)  # default index points at "c"

    def test_present_menu_default_fallback_is_first(self):
        choices = [utils_mod.MenuChoice(v, str(v)) for v in ("a", "b")]
        with mock.patch.object(utils_mod, "choose", return_value=1) as ch:
            self.assertEqual(utils_mod.present_menu("Q?", [], choices, "missing", True), "b")
        self.assertEqual(ch.call_args.args[3], 0)

    def test_present_menu_empty_raises(self):
        with self.assertRaises(ValueError):
            utils_mod.present_menu("Q?", [], [], "x", True)

    def test_choose_family_default_is_distill_and_rows_bound(self):
        seen = {}

        def fake_choose(question, intro, options, default, yes, outro=()):
            seen.update(rows=options, default=default)
            return default

        with mock.patch.object(utils_mod, "choose", fake_choose):
            family = mntq.choose_family(fake_args(), {})
        self.assertEqual(family, ("qwen", mntq.QWEN_DISTILL))
        self.assertEqual(len(seen["rows"]), 6)
        self.assertEqual(seen["default"], 0)  # first setup preselects the distill row
        self.assertIn("GLM-5.3-Flash", [r[0] for r in seen["rows"]])

    def test_choose_family_glm_pick_by_index(self):
        with mock.patch.object(utils_mod, "choose", return_value=2):
            self.assertEqual(mntq.choose_family(fake_args(), {}), ("glm", None))

    def test_choose_draft_returns_mtp_by_default(self):
        pc = {"backend": "cuda", "gpus": [], "archs": [86]}
        with mock.patch.object(utils_mod, "choose", return_value=0):
            self.assertEqual(mntq.choose_draft(fake_args(), pc, {}), "mtp")


class FlagExtractionTest(unittest.TestCase):
    def test_space_and_equals_forms(self):
        self.assertEqual(utils_mod.extract_flag_str(["--max-context", "32768"], "--max-context"), "32768")
        self.assertEqual(utils_mod.extract_flag_str(["--max-context=32768"], "--max-context"), "32768")
        self.assertIsNone(utils_mod.extract_flag_str(["--other", "1"], "--max-context"))

    def test_trailing_flag_and_first_occurrence(self):
        self.assertIsNone(utils_mod.extract_flag_str(["--max-context"], "--max-context"))
        self.assertEqual(
            utils_mod.extract_flag_str(["--max-context", "1", "--max-context", "2"], "--max-context"), "1")

    def test_int_default_on_malformed(self):
        self.assertEqual(utils_mod.extract_flag_int(["--max-context", "32768"], "--max-context"), 32768)
        self.assertEqual(utils_mod.extract_flag_int(["--max-context=8192"], "--max-context"), 8192)
        self.assertIsNone(utils_mod.extract_flag_int(["--max-context", "abc"], "--max-context"))
        self.assertEqual(utils_mod.extract_flag_int(["--max-context", "abc"], "--max-context", 4096), 4096)
        self.assertEqual(utils_mod.extract_flag_int([], "--max-context", 7), 7)

    def test_flag_value_parity_with_old_indexing(self):
        args = ["--pack", "/somewhere", "--max-context", "16384"]
        self.assertEqual(utils_mod.flag_value(args, "--max-context"), "16384")
        self.assertIsNone(utils_mod.flag_value(args, "--missing"))


class HardwareFallbackTest(unittest.TestCase):
    def test_gpu_query_failure_is_empty_list_and_no_limit_match(self):
        with mock.patch.object(hardware_mod.S, "gpus", side_effect=OSError("no nvidia-smi")):
            self.assertEqual(hardware_mod._safe_query_gpus(), [])
            self.assertFalse(hardware_mod._all_gpus_within_vram_limit(24.5))
            self.assertIsNone(hardware_mod._total_vram_and_ram_gb())

    def test_ram_failure_is_none(self):
        with mock.patch.object(hardware_mod, "mem_gb", side_effect=OSError("unreadable")):
            self.assertIsNone(hardware_mod._safe_total_system_memory_gb())

    def test_vram_limit_true_only_for_small_cards(self):
        small = [{"index": 0, "name": "x", "vram_gb": 8.0}]
        big = [{"index": 0, "name": "x", "vram_gb": 24.0}]
        with mock.patch.object(hardware_mod.S, "gpus", return_value=small):
            self.assertTrue(hardware_mod._all_gpus_within_vram_limit(24.5))
        with mock.patch.object(hardware_mod.S, "gpus", return_value=big + small[:0]):
            self.assertTrue(hardware_mod._all_gpus_within_vram_limit(24.5))
        with mock.patch.object(hardware_mod.S, "gpus", return_value=[{**big[0], "vram_gb": 32.0}]):
            self.assertFalse(hardware_mod._all_gpus_within_vram_limit(24.5))


class SetupContextTest(unittest.TestCase):
    def test_previous_context_and_parallel(self):
        ctx = mntq.SetupContext(args=fake_args(), prev={"args": ["--max-context", "65536", "--parallel=2"]})
        self.assertEqual(ctx.previous_context(), 65536)
        self.assertEqual(ctx.previous_parallel(), 2)

    def test_previous_context_malformed_is_none_not_crash(self):
        ctx = mntq.SetupContext(args=fake_args(), prev={"args": ["--max-context", "soon"]})
        self.assertIsNone(ctx.previous_context())
        self.assertEqual(ctx.previous_parallel(), 1)

    def test_resolve_models_directory_chain(self):
        a = fake_args(models_dir="/tmp/models-x")
        self.assertEqual(mntq._resolve_models_directory(a, {}), Path("/tmp/models-x").expanduser().resolve())
        a2 = fake_args(models_dir=None)
        self.assertEqual(mntq._resolve_models_directory(a2, {"models_dir": "/data/models"}), Path("/data/models"))


if __name__ == "__main__":
    unittest.main()
