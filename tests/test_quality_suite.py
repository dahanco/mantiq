"""tools/quality_suite.py: cross-config greedy agreement on fixed prompts.

Scoring logic only (no GPU in the pure tests; one fake-engine protocol test).
The launch path is tools.greedy_identity.build_command, pinned verbatim by
tests/test_greedy_identity.py - this tool adds no flags or env of its own.

    python -m unittest tests.test_quality_suite -v     (from the repo root)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools.greedy_identity as gi
import tools.quality_suite as qs
from tools.quality_suite import load_suite, run_suite, score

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


def rows(pairs):
    return [{"prompt": name, "output_tokens": toks} for name, toks in pairs]


class ScoreTest(unittest.TestCase):
    def test_identical_suites(self):
        s = score(rows([("a", [1, 2]), ("b", [3])]), rows([("a", [1, 2]), ("b", [3])]))
        self.assertEqual(s["token_agreement"], 1.0)
        self.assertEqual(s["exact_prompts"], 2)
        self.assertTrue(all(p["identical"] for p in s["per_prompt"]))

    def test_weighted_agreement_and_divergence(self):
        s = score(rows([("a", [1, 2, 3, 4]), ("b", [5, 6])]),
                  rows([("a", [1, 2, 9, 4]), ("b", [5, 7])]))
        self.assertAlmostEqual(s["token_agreement"], 4 / 6)
        self.assertEqual(s["exact_prompts"], 0)
        self.assertEqual(s["prompts"], 2)
        self.assertEqual(s["per_prompt"][0]["first_divergence"], 2)
        self.assertEqual(s["per_prompt"][1]["first_divergence"], 1)

    def test_length_mismatch_counts_as_not_identical(self):
        s = score(rows([("a", [1, 2, 3])]), rows([("a", [1, 2])]))
        self.assertFalse(s["per_prompt"][0]["identical"])
        self.assertEqual(s["per_prompt"][0]["first_divergence"], 2)

    def test_mismatched_prompt_sets_raise(self):
        with self.assertRaises(ValueError):
            score(rows([("a", [1])]), rows([("b", [1])]))


class FakeEngineSuiteTest(unittest.TestCase):
    def test_run_suite_against_itself_agrees_fully(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "fake_engine.py"
            script.write_text(FAKE_ENGINE, encoding="utf-8")
            cfg = {"exe": sys.executable, "args": [str(script)], "gpu": [],
                   "backend": "cpu", "cwd": d}
            orig = gi.build_command
            gi.build_command = lambda _cfg: ([sys.executable, _cfg["args"][0]],
                                             dict(os.environ))
            try:
                prompts = {"p1": [1, 2, 3], "p2": [4, 5]}
                a = run_suite(cfg, prompts, 4, timeout=30)
                b = run_suite(cfg, prompts, 4, timeout=30)
            finally:
                gi.build_command = orig
        self.assertEqual([r["prompt"] for r in a], ["p1", "p2"])
        self.assertEqual(load_suite.__module__, qs.__name__)
        s = score(a, b)
        self.assertEqual(s["token_agreement"], 1.0)
        self.assertEqual(s["exact_prompts"], 2)


if __name__ == "__main__":
    unittest.main()
