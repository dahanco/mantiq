"""Greedy-identity test logic (tools/greedy_identity.py), no GPU / no model.

Two things are pinned here:
  1. compare_runs() verdicts on synthetic token sequences.
  2. Speed-neutrality by construction: build_command() must launch the engine
     with EXACTLY server.engine_args(cfg) / server.child_env(cfg) - the normal
     serve launch - adding no flag and no environment variable. If anyone
     later wires timing/profiling knobs into this tool, this test fails.

    python -m unittest tests.test_greedy_identity -v     (from the repo root)
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.greedy_identity as gi
from tools.greedy_identity import build_command, compare_runs, load_runs, main, run_engine
from serve import server


def cfg():
    return {"exe": "fake-engine.exe",
            "args": ["--pack", "model.gguf", "--prefill", "4096", "--spec", "4"],
            "gpu": [0], "backend": "cuda", "env": {}, "lib_dirs": [], "cwd": "."}


class CompareRunsTest(unittest.TestCase):
    def test_identical_runs(self):
        v = compare_runs([[1, 2, 3], [1, 2, 3], [1, 2, 3]])
        self.assertTrue(v["identical"])
        self.assertIsNone(v["first_divergence"])
        self.assertEqual(v["agreement"], 1.0)
        self.assertEqual(v["lengths"], [3, 3, 3])

    def test_divergence_position_and_values(self):
        v = compare_runs([[1, 2, 3, 4], [1, 2, 9, 4]])
        self.assertFalse(v["identical"])
        self.assertEqual(v["first_divergence"], {"run": 1, "index": 2, "expected": 3, "got": 9})
        self.assertEqual(v["agreement"], 0.75)

    def test_length_mismatch_is_a_divergence(self):
        v = compare_runs([[1, 2, 3], [1, 2]])
        self.assertFalse(v["identical"])
        self.assertEqual(v["first_divergence"]["index"], 2)

    def test_single_run_is_trivially_identical(self):
        self.assertTrue(compare_runs([[7]])["identical"])


class SpeedNeutralLaunchTest(unittest.TestCase):
    def test_command_is_the_verbatim_serve_launch(self):
        c = cfg()
        argv, env = build_command(c)
        self.assertEqual(argv, [c["exe"], "--serve"] + server.engine_args(c))
        self.assertEqual(env, server.child_env(c))

    def test_no_timing_env_added(self):
        _, env = build_command(cfg())
        # child_env's own keys are the config's business; the tool adds none.
        for key in ("STRATA_DECODE_TIMING", "MNTQ_PREFILL_PROF", "MNTQ_PROFILE"):
            self.assertNotIn(key, env)


FAKE_ENGINE = '''
import sys
print("READY", flush=True)
for line in sys.stdin:
    parts = line.split()
    if not parts:
        continue
    if parts[0] == "QUIT":
        break
    if parts[0] == "GEN":
        n = int(parts[1])
        ids = [int(x) for x in parts[-1].split(",") if x]
        base = sum(ids) % 1000
        for k in range(n):
            print("T %d" % ((base + k) % 1000), flush=True)
        print("DONE x %d 1.0 2.0 x x x 0" % len(ids), flush=True)
'''


class FakeEngineRunTest(unittest.TestCase):
    """run_engine against a scripted engine speaking the GEN protocol."""

    def fake_cfg(self, d):
        script = Path(d) / "fake_engine.py"
        script.write_text(FAKE_ENGINE, encoding="utf-8")
        c = cfg()
        c.update({"exe": sys.executable, "args": [str(script)], "gpu": [],
                  "backend": "cpu", "cwd": d})
        return c

    def run_fake(self, c, fresh):
        # build_command is pinned verbatim by SpeedNeutralLaunchTest; here we
        # only exercise run_engine's protocol/spawn logic, so point it at the
        # script directly (python would reject the real argv's "--serve").
        orig = gi.build_command
        gi.build_command = lambda _cfg: ([sys.executable, _cfg["args"][0]],
                                         dict(os.environ))
        try:
            return run_engine(c, [1, 2, 3], 4, 3, timeout=30, fresh=fresh)
        finally:
            gi.build_command = orig

    def test_in_session_repeats_are_identical(self):
        with tempfile.TemporaryDirectory() as d:
            rows = self.run_fake(self.fake_cfg(d), fresh=False)
        self.assertEqual([r["output_tokens"] for r in rows],
                         [[6, 7, 8, 9], [6, 7, 8, 9], [6, 7, 8, 9]])
        self.assertTrue(all(r["reused"] == 0 for r in rows))

    def test_fresh_repeats_are_identical(self):
        with tempfile.TemporaryDirectory() as d:
            rows = self.run_fake(self.fake_cfg(d), fresh=True)
        self.assertEqual([r["output_tokens"] for r in rows],
                         [[6, 7, 8, 9], [6, 7, 8, 9], [6, 7, 8, 9]])
        self.assertEqual([r["turn"] for r in rows], [0, 1, 2])


class OfflineCheckTest(unittest.TestCase):
    def test_check_mode_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.json"
            b = Path(d) / "b.json"
            a.write_text(json.dumps({"runs": [{"output_tokens": [1, 2, 3]}]}), encoding="utf-8")
            b.write_text(json.dumps({"runs": [{"output_tokens": [1, 2, 3]}]}), encoding="utf-8")
            self.assertEqual(main(["--check", str(a), str(b)]), 0)
            b.write_text(json.dumps({"runs": [{"output_tokens": [1, 9, 3]}]}), encoding="utf-8")
            self.assertEqual(main(["--check", str(a), str(b)]), 1)
            self.assertEqual(load_runs(a), [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
