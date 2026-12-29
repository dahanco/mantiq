"""Source-level guard for the rows chunked-prefill pre-funding.

The engine has no unit harness for the serve loop, so this pins the
contract the live tests rely on: the autosizer reserves one Prefill
module (floor-protected at 512 steady slots, env-configurable), and
creation keeps its free-VRAM safety gate instead of a second charge.
If these strings disappear, multi-row prompt reads silently regress
to the verify-window fallback under VRAM pressure.
"""

import pathlib
import unittest

SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "program" / "generate.cpp"


class TestRowsPrefillFunding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SRC.read_text(encoding="utf-8", errors="replace")

    def test_autosizer_prefunds_module(self):
        self.assertIn("MNTQ_ROWS_PREFILL_MODULE_MB", self.text)
        self.assertIn("rows_prefill_reserved_mib", self.text)
        self.assertIn("chunked-prefill module pre-funded", self.text)
        self.assertIn("floor protection", self.text)  # never below 512 steady slots

    def test_creation_keeps_safety_gate(self):
        # The live free-VRAM gate stays as a guard even when pre-funded.
        self.assertIn("need_b + (128ull << 20)", self.text)

    def test_no_second_module_charge(self):
        # Pre-funding lives in the autosizer shrink only: the rows charge
        # must not also add the module per-row (double accounting).
        self.assertNotIn("rows_mib + rows_prefill_reserved_mib", self.text)
        self.assertNotIn("n_rows_pre * rows_prefill_reserved_mib", self.text)


if __name__ == "__main__":
    unittest.main()
