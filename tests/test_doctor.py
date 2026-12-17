"""tools/doctor.py: one line per problem, with its fix. No engine, no GPU.

    python -m unittest tests.test_doctor -v     (from the repo root)
"""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.doctor import check_config, is_pathlike, main


def make_tree(base):
    gguf1 = base / "Model-00001-of-00002.gguf"
    gguf2 = base / "Model-00002-of-00002.gguf"
    gguf1.write_bytes(b"x")
    gguf2.write_bytes(b"x")
    exe = base / "mntq.exe"
    exe.write_bytes(b"x")
    tok = base / "tokenizer"
    tok.mkdir(exist_ok=True)
    return gguf1, exe, tok


def clean_cfg(base):
    gguf1, exe, tok = make_tree(base)
    return {"exe": str(exe), "tokenizer": str(tok), "cwd": str(base),
            "args": ["--gguf", str(gguf1), "--max-context", "8192",
                     "--suffix-draft", "3", "--ple-io", "mmap"]}


class CheckConfigTest(unittest.TestCase):
    def test_clean_config_has_no_problems(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(check_config("clean", clean_cfg(Path(d))), [])

    def test_missing_exe_is_an_error_with_a_fix(self):
        with tempfile.TemporaryDirectory() as d:
            c = clean_cfg(Path(d))
            c["exe"] = str(Path(d) / "gone.exe")
            problems = check_config("bad", c)
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["level"], "error")
        self.assertEqual(problems[0]["check"], "exe")
        self.assertIn("gone.exe", problems[0]["message"])
        self.assertTrue(problems[0]["fix"])

    def test_missing_tokenizer_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            c = clean_cfg(Path(d))
            c["tokenizer"] = str(Path(d) / "no-tok")
            problems = check_config("bad", c)
        self.assertEqual([p["check"] for p in problems], ["tokenizer"])

    def test_missing_second_shard_flagged_by_name(self):
        with tempfile.TemporaryDirectory() as d:
            c = clean_cfg(Path(d))
            (Path(d) / "Model-00002-of-00002.gguf").unlink()
            problems = check_config("bad", c)
        self.assertEqual(len(problems), 1)
        self.assertEqual(problems[0]["check"], "shards")
        self.assertIn("Model-00002-of-00002.gguf", problems[0]["message"])

    def test_missing_arg_path_flagged(self):
        with tempfile.TemporaryDirectory() as d:
            c = clean_cfg(Path(d))
            c["args"] += ["--expert-profile", str(Path(d) / "profile.bin")]
            problems = check_config("bad", c)
        self.assertEqual([p["check"] for p in problems], ["args"])

    def test_check_is_pure_cfg_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            c = clean_cfg(Path(d))
            before = copy.deepcopy(c)
            check_config("clean", c)
            self.assertEqual(c, before)


class PathlikeTest(unittest.TestCase):
    def test_pathlike(self):
        self.assertTrue(is_pathlike(r"C:\gguf\model.gguf"))
        self.assertTrue(is_pathlike("models/x.gguf"))
        self.assertTrue(is_pathlike(r"models_cfg\packs\X"))
        self.assertFalse(is_pathlike("auto"))
        self.assertFalse(is_pathlike("4096"))
        self.assertFalse(is_pathlike("--gguf"))
        self.assertFalse(is_pathlike("mmap"))
        self.assertFalse(is_pathlike("https://example.com/x"))


class MainTest(unittest.TestCase):
    def test_exit_codes_and_json(self):
        with tempfile.TemporaryDirectory() as d:
            good = Path(d) / "good.json"
            good.write_text(json.dumps(clean_cfg(Path(d))), encoding="utf-8")
            self.assertEqual(main([str(good)]), 0)

            bad_cfg = clean_cfg(Path(d))
            bad_cfg["exe"] = str(Path(d) / "gone.exe")
            bad = Path(d) / "bad.json"
            bad.write_text(json.dumps(bad_cfg), encoding="utf-8")
            self.assertEqual(main([str(bad)]), 1)
            self.assertEqual(main(["--json", str(bad)]), 1)


if __name__ == "__main__":
    unittest.main()
