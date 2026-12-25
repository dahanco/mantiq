"""Adding a model of your own: the add's stages for the dashboard's bar (serve/model_add.py).

`_add_stage` turns the setup's own output lines into the tracked stage (the setup's steps, building the
pack, the MTP drafter - its experts count interpolated into its band - finishing), and Add.snapshot carries
the stage, label, counts, percent and elapsed seconds the bar shows (GET /metrics' add, the status route).
Fed a real add's lines, no subprocess:

    python -m unittest tests.test_add_progress -v     (from the repo root)
"""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.model_add import Add, _add_stage

# a fresh PC's first add: the setup's steps, the pack, the drafter (the lines mntq.py and its tools print)
SETUP_LINES = [
    "=== Step 3: Python packages and llama.cpp's source ===",
    "llama.cpp abcdef1234: C:\\mantiq\\third_party\\llama.cpp",
    "=== Step 4: the engine ===",
    "[12/340] Building CXX object CMakeFiles/x.dir/y.cpp.o",
    "  Building the pack of MyModel-00001-of-00002.gguf in C:\\mantiq\\models_cfg\\packs\\MyModel (a few minutes) ...",
    "index.txt: 901 tensors, 252 served natively, 0 in extra.bin, arena 0.75 GiB",
    "  The MTP drafter from MyModel-00002-of-00002.gguf's NextN block (requantized for the drafts; about a minute) ...",
    "experts 128/256 (28 s)",
    "experts 256/256 (46 s)",
    "[ok] pack: C:\\mantiq\\models_cfg\\packs\\MyModel",
    "[ok] config: C:\\mantiq\\models_cfg\\mntq-MyModel.json",
]


def fake_add(setup=True):
    """An Add without its child process: the fields _line and snapshot read, as __init__ sets them."""
    a = object.__new__(Add)
    a.path, a.name, a.setup = r"C:\models\MyModel-00001-of-00002.gguf", "MyModel-00001-of-00002.gguf", setup
    a.started, a.state, a.error = time.time(), "starting", None
    a.stage, a.label, a.ended = "starting", "Setting up Mantiq first…" if setup else "Starting…", None
    a.done = a.total = a.unit = None
    a.log, a._lock = [], threading.Lock()
    return a


class AddStagesTest(unittest.TestCase):
    def test_stage_function(self):
        self.assertEqual(_add_stage("experts 128/256 (28 s)", "pack"),
                         ("mtp", "Building the MTP drafter", 128, 256, "experts"))
        self.assertEqual(_add_stage("=== Step 4: the engine ===", "setup")[0], "compile")
        self.assertEqual(_add_stage("[12/340] Building CXX object x.cpp.o", "compile"),
                         ("compile", "Setting up Mantiq: compiling the engine", 12, 340, "files"))
        self.assertIsNone(_add_stage("[12/340] Building CXX object x.cpp.o", "pack"))   # (only while compiling)
        self.assertEqual(_add_stage("  Building the pack of x.gguf in y (a few minutes) ...", "compile")[0], "pack")
        self.assertIsNone(_add_stage("index.txt: 901 tensors", "pack"))

    def test_snapshot_follows_the_add(self):
        a = fake_add()
        seen = []
        for line in SETUP_LINES:
            a._line(line)
            s = a.snapshot()
            seen.append((s["stage"], s["pct"]))
            if line.startswith("experts 128"):
                self.assertEqual((s["done"], s["total"], s["unit"]), (128, 256, "experts"))
                self.assertEqual(s["pct"], 85)            # (halfway through the mtp band)
                self.assertEqual(s["label"], "Building the MTP drafter")
        self.assertEqual([s for s, _ in seen][:2], ["setup", "setup"])
        self.assertIn("compile", [s for s, _ in seen])
        self.assertIn("pack", [s for s, _ in seen])
        self.assertEqual(seen[-1], ("finishing", 96))
        pcts = [p for _, p in seen]
        self.assertEqual(pcts, sorted(pcts))              # (the bar never runs backwards)

    def test_no_setup_starts_at_the_pack(self):
        a = fake_add(setup=False)
        a._line("=== Step 6: the pack (the engine's index of the model files) ===")
        self.assertEqual(a.snapshot()["stage"], "pack")
        a._line("  Writing the index of every tensor, the small float weights (about 1 GB) and the tokenizer; the experts")
        self.assertEqual(a.snapshot()["stage"], "pack")
        self.assertIsNone(a.snapshot()["total"])

    def test_finished_add_is_done_at_100(self):
        a = fake_add(setup=False)
        a._line("[ok] pack: C:\\packs\\x")
        a.state, a.stage, a.label = "success", "done", "Done"      # (what _read sets at the process's end)
        a.ended = a.started + 30
        s = a.snapshot()
        self.assertEqual((s["stage"], s["pct"], s["elapsed_s"]), ("done", 100, 30.0))


if __name__ == "__main__":
    unittest.main()
