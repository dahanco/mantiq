"""Rolling-checkpoint CLI surface (src/program/generate.cpp): the --max-checkpoints /
--checkpoint-stride / --checkpoint-ram-mib aliases exist, and nonsense values are refused
before any model load.  The GPU branch-restore behaviour itself (Turn 3 restoring the
Turn 2 checkpoint at matched>=2000 on Qwen4Exp/Qwen35Moe) needs a loaded model and is
verified against the live server log's CHECKPOINT_RESTORE lines, not here.

    python -m pytest tests/test_checkpoint_config.py -q
"""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / "mntq.exe"


@unittest.skipUnless(EXE.exists(), "build/mntq.exe not built (run build-mntq.bat)")
class CheckpointCliTest(unittest.TestCase):
    def run_exe(self, *args):
        return subprocess.run([str(EXE), *args], capture_output=True, text=True, timeout=120)

    def test_help_lists_the_checkpoint_options(self):
        r = self.run_exe("--help")
        for flag in ("--max-checkpoints", "--checkpoint-stride", "--checkpoint-ram-mib"):
            self.assertIn(flag, r.stdout + r.stderr)

    def test_bad_stride_is_refused(self):
        r = self.run_exe("--serve", "--checkpoint-stride", "-1")
        self.assertEqual(r.returncode, 2)
        self.assertIn("--checkpoint-stride", r.stdout + r.stderr)

    def test_bad_ram_is_refused(self):
        r = self.run_exe("--serve", "--checkpoint-ram-mib", "-5")
        self.assertEqual(r.returncode, 2)


if __name__ == "__main__":
    unittest.main()
