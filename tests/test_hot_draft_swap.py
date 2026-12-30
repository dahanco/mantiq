"""Hot/live draft settings + the in-engine draft hot-swap (serve/server.py, serve/models.py):

  python -m unittest tests.test_hot_draft_swap -v     (pytest-compatible)

Covered without a GPU or a real engine:
  - models._classify / save: which Engine Settings changes are hot (per-request GEN keys, no restart),
    which are a draft swap, and which still need the reload (context, --parallel slots, spec raised).
  - StrataEngine.sampling_keys: the draft_conf=/mtp_drafts=/dflash_drafts=/prompt_lookup= keys and
    their validation/clamping; _with_hot: the run config's scalars under the request's own values.
  - Service._draft_target / _try_swap_draft against a fake engine: the DRAFT line's framing and the
    eligibility rules (draft_swap advertised, single-conversation, spec not wider than loaded).
The engine side (src/program/generate.cpp's DRAFT command + the per-round clamps) is exercised by a
live serve; see docs in the PR/commit message.
"""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import models
from serve.server import Service, StrataEngine, Vision, hot_draft_from_cfg


def _cfg(args):
    return {"args": list(args), "gpu": [0], "model_name": "qwen4exp",
            "installer": {"family": "qwen"}}


GGUF_ARGS = ["--pack", "packdir", "--native", "model.gguf", "--max-context", "32768",
             "--spec", "4", "--suffix-draft", "4",
             "--dflash", "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
             "--spec-draft-n-max", "3", "--draft-conf", "0.7"]
MTP_ARGS = ["--pack", "packdir", "--native", "model.gguf", "--max-context", "32768",
            "--spec", "6", "--suffix-draft", "4", "--mtp", "packdir/mtp", "--mtp-max-t", "2"]


class SaveClassifyTest(unittest.TestCase):
    def _save(self, args, **changes):
        # (normalize through apply() first: a setup-written config already carries apply's defaults,
        # so the classification measures only the change under test)
        cfg = models.apply(_cfg(args), models.shown_settings(_cfg(args)))
        s = dict(models.shown_settings(cfg))
        s.update(changes)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            return models.save(p, s)

    def _classify_args(self, old_args, new_args):
        return models._classify(_cfg(old_args), _cfg(new_args))

    def test_draft_conf_is_hot_only(self):
        out = self._save(GGUF_ARGS, draft_conf=0.4)
        self.assertTrue(out["hot"])
        self.assertFalse(out["changed"])
        self.assertFalse(out["swap"])

    def test_prompt_lookup_toggle_is_hot_only(self):
        out = self._save(GGUF_ARGS, prompt_lookup=False)
        self.assertTrue(out["hot"])
        self.assertFalse(out["changed"])
        self.assertFalse(out["swap"])

    def test_mtp_drafts_within_spec_is_hot(self):
        # (hand-built: apply() would need a built <pack>/mtp on disk; _classify reads args only)
        args = list(MTP_ARGS)                             # --mtp-max-t 2 -> 4 (3 drafts), --spec stays 6
        args[args.index("--mtp-max-t") + 1] = "4"
        reload_needed, hot, swap = self._classify_args(MTP_ARGS, args)
        self.assertTrue(hot)
        self.assertFalse(reload_needed)

    def test_mtp_drafts_forcing_spec_up_reloads(self):
        args = list(MTP_ARGS)
        args[args.index("--mtp-max-t") + 1] = "6"         # 5 drafts needs --spec 7 (apply's drafts+2)
        args[args.index("--spec") + 1] = "7"
        reload_needed, hot, swap = self._classify_args(MTP_ARGS, args)
        self.assertTrue(reload_needed)

    def test_dflash_drafts_gguf_is_hot(self):
        out = self._save(GGUF_ARGS, dflash_drafts=5)      # --spec-draft-n-max 5 (spec 6 > 4 also raised!)
        # (apply raises --spec to drafts+1 = 6: wider than loaded, so this one is a reload)
        self.assertTrue(out["changed"])

    def test_pack_dflash_drafts_lower_hot_raise_reloads(self):
        pack = Path(r"C:\gguf\Dflash\dflash2-q4_0-sel4.pack")
        if not pack.is_file():
            self.skipTest("DF2P pack not on this PC")
        args = ["--pack", "packdir", "--native", "model.gguf", "--max-context", "32768",
                "--spec", "4", "--suffix-draft", "4", "--draft", "dflash2",
                "--draft-model", str(pack), "--draft-conf", "0.7"]
        low = self._save(args, dflash_drafts=2)           # --spec 3 <= 4: live-clamped down
        self.assertTrue(low["hot"])
        self.assertFalse(low["changed"])
        high = self._save(args, dflash_drafts=6)          # --spec 7 > 4: the window widens at load
        self.assertTrue(high["changed"])

    def test_context_change_reloads(self):
        shown = models.shown_settings(_cfg(GGUF_ARGS))
        other = next(c for c in models.CONTEXTS if c != shown["context"])
        out = self._save(GGUF_ARGS, context=other)
        self.assertTrue(out["changed"])
        self.assertFalse(out["hot"])

    def test_parallel_change_reloads(self):
        out = self._save(GGUF_ARGS, parallel=2)
        self.assertTrue(out["changed"])
        self.assertFalse(out["hot"])

    def test_draft_off_is_hot_not_reload(self):
        args = list(MTP_ARGS)                             # draft "none" is --mtp-max-t 1 (apply's form)
        args[args.index("--mtp-max-t") + 1] = "1"
        reload_needed, hot, swap = self._classify_args(MTP_ARGS, args)
        self.assertFalse(reload_needed)                   # the hot key mtp_drafts=0 carries it live
        self.assertTrue(hot)
        self.assertFalse(swap)

    def test_draft_file_change_is_swap(self):
        args = list(MTP_ARGS)
        args[args.index("--mtp") + 1] = "packdir/mtp-v2"
        reload_needed, hot, swap = self._classify_args(MTP_ARGS, args)
        self.assertFalse(reload_needed)
        self.assertTrue(swap)


class VisionGpuTest(unittest.TestCase):
    def _cfg_vision(self, gpu):
        cfg = _cfg(GGUF_ARGS)
        cfg["vision"] = {"exe": "mntq-vision.exe", "mmproj": "mm.gguf", "model": "t.gguf", "gpu": gpu}
        return cfg

    def test_shown_and_apply_round_trip(self):
        cfg = self._cfg_vision(True)
        shown = models.shown_settings(cfg)
        self.assertTrue(shown["vision_gpu"])
        out = models.apply(cfg, {**shown, "vision_gpu": False})
        self.assertFalse(out["vision"]["gpu"])

    def test_gpu_flip_is_reload_class(self):
        cfg = self._cfg_vision(True)
        new = models.apply(cfg, {**models.shown_settings(cfg), "vision_gpu": False})
        reload_needed, hot, swap = models._classify(cfg, new)
        self.assertTrue(reload_needed)   # vis_cap sizing + encoder launch flags change at start
        self.assertFalse(hot)

    def test_choice_rides_in_vision_off(self):
        cfg = self._cfg_vision(True)
        out = models.apply(cfg, {**models.shown_settings(cfg), "vision_gpu": False, "images": False})
        self.assertFalse(out["vision_off"]["gpu"])


def _synth_gguf(path, kvs):
    """A minimal GGUF header (version 3, no tensors): kvs = [(key, type, value)] with type 8=string, 4=uint32."""
    import struct
    out = [b"GGUF", struct.pack("<IQQ", 3, 0, len(kvs))]
    for k, t, v in kvs:
        kb = k.encode()
        out.append(struct.pack("<Q", len(kb)) + kb)
        out.append(struct.pack("<I", t))
        if t == 8:
            vb = v.encode()
            out.append(struct.pack("<Q", len(vb)) + vb)
        elif t == 4:
            out.append(struct.pack("<I", v))
        else:
            raise AssertionError(t)
    data = b"".join(out)
    data += b"\x00" * (-len(data) % 32)
    Path(path).write_bytes(data)


class MmprojCompatTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.text = self.dir / "model.gguf"
        _synth_gguf(self.text, [("general.architecture", 8, "qwen4exp"),
                                ("qwen4exp.embedding_length", 4, 2048)])
        self.good = self.dir / "mmproj-good.gguf"
        _synth_gguf(self.good, [("general.architecture", 8, "clip"),
                                ("clip.has_vision_encoder", 4, 1),
                                ("clip.vision.projection_dim", 4, 2048)])
        self.bad = self.dir / "mmproj-2560.gguf"
        _synth_gguf(self.bad, [("general.architecture", 8, "clip"),
                               ("clip.has_vision_encoder", 4, 1),
                               ("clip.vision.projection_dim", 4, 2560)])

    def test_matching_projection_accepted(self):
        from mantiq_core.utils import validate_mmproj_compat
        validate_mmproj_compat(self.good, self.text)   # (no raise)

    def test_mismatched_projection_rejected_with_numbers(self):
        from mantiq_core.utils import validate_mmproj_compat
        with self.assertRaises(ValueError) as cm:
            validate_mmproj_compat(self.bad, self.text)
        msg = str(cm.exception)
        self.assertIn("2560", msg)
        self.assertIn("2048", msg)
        self.assertIn("incompatible vision projector", msg)

    def test_llm_file_and_ple_sidecar_rejected_as_mmproj(self):
        from mantiq_core.utils import validate_mmproj_compat
        with self.assertRaises(ValueError):
            validate_mmproj_compat(self.text, self.text)          # a text model is not an mmproj
        ple = self.dir / "ple.gguf"
        _synth_gguf(ple, [("general.architecture", 8, "strata-ple"),
                          ("clip.vision.projection_dim", 4, 2048)])
        with self.assertRaises(ValueError):
            validate_mmproj_compat(ple, self.text)

    def test_apply_rejects_mismatch_and_save_leaves_config_untouched(self):
        cfg = _cfg(GGUF_ARGS)
        cfg["args"] = [str(self.text) if a == "model.gguf" else a for a in cfg["args"]]
        cfg["vision"] = {"exe": "mntq-vision.exe", "mmproj": str(self.bad),
                         "model": str(self.text), "gpu": True}
        s = dict(models.shown_settings(cfg))
        s["images"] = True
        with self.assertRaises(ValueError) as cm:
            models.apply(cfg, s)
        self.assertIn("2560", str(cm.exception))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            before = p.read_bytes()
            with self.assertRaises(ValueError):
                models.save(p, s)
            self.assertEqual(p.read_bytes(), before)   # (nothing was written)

    REAL_TEXT = r"C:\gguf\Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
    REAL_GOOD = r"C:\gguf\vision\Qwen4-35B-A3B-mmproj-Q4_K_S.gguf"
    REAL_BAD = r"C:\gguf\vision\mmproj-F16.gguf"

    @unittest.skipUnless(Path(REAL_TEXT).is_file() and Path(REAL_GOOD).is_file()
                         and Path(REAL_BAD).is_file(), "real Qwen4/mmproj files not on this PC")
    def test_real_mmproj_files(self):
        from mantiq_core.utils import validate_mmproj_compat
        validate_mmproj_compat(Path(self.REAL_GOOD), Path(self.REAL_TEXT))
        with self.assertRaises(ValueError) as cm:
            validate_mmproj_compat(Path(self.REAL_BAD), Path(self.REAL_TEXT))
        self.assertIn("2560", str(cm.exception))
        self.assertIn("2048", str(cm.exception))


class VisionStubTest(unittest.TestCase):
    def _src(self, d, split=True):
        src = Path(d) / "model-00001-of-00002.gguf"
        kvs = [("general.architecture", 8, "qwen4exp"), ("qwen4exp.embedding_length", 4, 2048),
               ("tokenizer.ggml.tokens", 9, None)]
        # (synthetic writer only supports scalar/string KVs: tokens array added manually below)
        import struct as _st
        out = [b"GGUF", _st.pack("<IQQ", 3, 0, 5)]
        def kv(k, t, v):
            kb = k.encode()
            seg = _st.pack("<Q", len(kb)) + kb + _st.pack("<I", t)
            if t == 8:
                vb = v.encode(); seg += _st.pack("<Q", len(vb)) + vb
            elif t == 4:
                seg += _st.pack("<I", v)
            elif t == 9:   # string array ["a", "b"]
                seg += _st.pack("<IQ", 8, 2)
                for s in v:
                    sb = s.encode(); seg += _st.pack("<Q", len(sb)) + sb
            return seg
        out.append(kv("general.architecture", 8, "qwen4exp"))
        out.append(kv("qwen4exp.embedding_length", 4, 2048))
        out.append(kv("tokenizer.ggml.tokens", 9, ["a", "b"]))
        if split:
            out.append(kv("split.no", 8, "0000"))
            out.append(kv("split.count", 8, "0200"))
        data = b"".join(out)
        data += b"\x00" * (-len(data) % 32) + b"\x00" * 64   # (tensor infos: none; padding + slack)
        src.write_bytes(data)
        return src

    def test_stub_strips_split_drops_tensors_keeps_metadata(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from make_vision_stub import make_stub
        from mantiq_core.utils import gguf_metadata
        with tempfile.TemporaryDirectory() as d:
            src = self._src(d)
            out = Path(d) / "build" / "qwen4-35b-vision-stub.gguf"
            make_stub(src, out)
            meta = gguf_metadata(out)
            self.assertEqual(meta.get("general.architecture"), "qwen4exp")
            self.assertEqual(meta.get("qwen4exp.embedding_length"), 2048)
            self.assertEqual(meta.get("tokenizer.ggml.tokens"), ["a", "b"])
            self.assertFalse([k for k in meta if k.startswith("split.")])
            self.assertLess(out.stat().st_size, 4096)

    def test_vision_resolves_split_model_to_stub_beside_exe(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = self._src(str(d))
            bindir = d / "bin"; bindir.mkdir()
            stub = bindir / "qwen4-35b-vision-stub.gguf"
            _synth_gguf(stub, [("general.architecture", 8, "qwen4exp"),
                               ("qwen4exp.embedding_length", 4, 2048)])
            mm = d / "mmproj.gguf"
            _synth_gguf(mm, [("general.architecture", 8, "clip"),
                             ("clip.has_vision_encoder", 4, 1),
                             ("clip.vision.projection_dim", 4, 2048)])
            cfg = {"exe": str(bindir / "mntq-vision.exe"), "mmproj": str(mm),
                   "model": str(src), "gpu": False}
            v = Vision(cfg, start=False)
            self.assertIn(str(stub), v.args)   # (split shard -> stub)
            v2 = Vision({**cfg, "model": str(stub)}, start=False)
            self.assertIn(str(stub), v2.args)  # (already the stub: stands)

    def test_ensure_generates_once_and_reuses(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from make_vision_stub import ensure_vision_stub
        from mantiq_core.utils import gguf_metadata
        with tempfile.TemporaryDirectory() as d:
            src = self._src(d)                    # split shard, synthetic
            cache = Path(d) / "vision-stubs"
            mm = Path(d) / "mmproj.gguf"
            _synth_gguf(mm, [("general.architecture", 8, "clip"),
                             ("clip.has_vision_encoder", 4, 1),
                             ("clip.vision.projection_dim", 4, 2048)])
            first = ensure_vision_stub(src, cache, mm)
            self.assertIsNotNone(first)
            self.assertTrue(first.is_file())
            self.assertEqual(first.parent, cache)
            meta = gguf_metadata(first)
            self.assertEqual(meta.get("qwen4exp.embedding_length"), 2048)
            self.assertFalse([k for k in meta if k.startswith("split.")])
            mtime = first.stat().st_mtime_ns
            second = ensure_vision_stub(src, cache, mm)   # (cached: same file, not regenerated)
            self.assertEqual(second, first)
            self.assertEqual(first.stat().st_mtime_ns, mtime)
            # (a missing source falls back to the cached stub matched by projection width)
            third = ensure_vision_stub(Path(d) / "gone.gguf", cache, mm)
            self.assertEqual(third, first)
            # (no match anywhere: None)
            self.assertIsNone(ensure_vision_stub(Path(d) / "gone.gguf", Path(d) / "empty", None))


class SamplingKeysTest(unittest.TestCase):
    def test_hot_scalars_emitted(self):
        keys = StrataEngine.sampling_keys({"temperature": 0.7, "draft_conf": 0.4, "mtp_drafts": 2,
                                           "dflash_drafts": 3, "prompt_lookup": False})
        self.assertIn("draft_conf=0.4", keys)
        self.assertIn("mtp_drafts=2", keys)
        self.assertIn("dflash_drafts=3", keys)
        self.assertIn("prompt_lookup=0", keys)

    def test_hot_scalars_on_greedy_path_too(self):
        keys = StrataEngine.sampling_keys({"temperature": 0, "mtp_drafts": 0, "prompt_lookup": True})
        self.assertIn("mtp_drafts=0", keys)               # 0 = drafting off, a deliberate ask
        self.assertIn("prompt_lookup=1", keys)
        self.assertNotIn("draft_conf=", keys)

    def test_out_of_range_values_skipped(self):
        keys = StrataEngine.sampling_keys({"draft_conf": 1.5, "mtp_drafts": 99, "dflash_drafts": 9,
                                           "prompt_lookup": "yes"})
        self.assertNotIn("draft_conf=", keys)
        self.assertNotIn("mtp_drafts=", keys)
        self.assertNotIn("dflash_drafts=", keys)
        self.assertNotIn("prompt_lookup=", keys)

    def test_absent_by_default(self):
        self.assertNotIn("draft_conf=", StrataEngine.sampling_keys({}))
        self.assertNotIn("mtp_drafts=", StrataEngine.sampling_keys({"temperature": 0}))


class HotFromArgsTest(unittest.TestCase):
    def test_derivation(self):
        hot = StrataEngine.hot_from_args(GGUF_ARGS)
        self.assertEqual(hot["draft_conf"], 0.7)
        self.assertEqual(hot["dflash_drafts"], 3)
        self.assertTrue(hot["prompt_lookup"])
        self.assertNotIn("mtp_drafts", hot)

    def test_mtp_args(self):
        hot = StrataEngine.hot_from_args(MTP_ARGS)
        self.assertEqual(hot["mtp_drafts"], 1)            # --mtp-max-t 2 = 1 draft a round
        self.assertNotIn("dflash_drafts", hot)

    def test_pack_spec_maps_to_drafts(self):
        hot = StrataEngine.hot_from_args(
            ["--draft", "dflash2", "--draft-model", "x.pack", "--spec", "5"])
        self.assertEqual(hot["dflash_drafts"], 4)


class WithHotTest(unittest.TestCase):
    def _engine(self, info):
        e = object.__new__(StrataEngine)
        e.hot_draft = {"draft_conf": 0.3, "mtp_drafts": 2}
        e.info = info
        return e

    def test_merged_under_request_values(self):
        merged = self._engine({"draft_swap": 1})._with_hot({"temperature": 0.7, "mtp_drafts": 4})
        self.assertEqual(merged["draft_conf"], 0.3)
        self.assertEqual(merged["mtp_drafts"], 4)         # (the request's own wins)

    def test_not_sent_to_engines_without_draft_swap(self):
        e = self._engine({})
        self.assertEqual(e._with_hot({"temperature": 0.7}), {"temperature": 0.7})

    def test_none_values_do_not_override(self):
        merged = self._engine({"draft_swap": 1})._with_hot({"draft_conf": None})
        self.assertEqual(merged["draft_conf"], 0.3)


class FakeEngine:
    def __init__(self, info=None, multi=0, error=None):
        self.info = info if info is not None else {"draft_swap": 1, "spec": 4}
        self.multi = multi
        self.error = error
        self.sent = []
        self.hot = None

    def command(self, line, expect, timeout=60):
        if self.error:
            raise ValueError(self.error)
        self.sent.append((line, expect))
        return "DRAFTED mtp"

    def set_hot_draft(self, hot):
        self.hot = hot


class SwapDraftTest(unittest.TestCase):
    def _svc(self, engine):
        svc = object.__new__(Service)
        svc.engine = engine
        svc.fifo = threading.Lock()
        return svc

    def test_target_from_args(self):
        self.assertEqual(Service._draft_target(_cfg(MTP_ARGS)), ("mtp", "packdir/mtp", "", 6))
        none_cfg = _cfg(["--mtp", "packdir/mtp", "--mtp-max-t", "1", "--spec", "4"])
        self.assertEqual(Service._draft_target(none_cfg), ("none", "packdir/mtp", "", 4))
        pack_cfg = _cfg(["--draft", "dflash2", "--draft-model", "x.pack",
                         "--mtp-draft-vocab", "v.bin", "--spec", "4"])
        self.assertEqual(Service._draft_target(pack_cfg), ("dflash2", "x.pack", "v.bin", 4))
        gguf_cfg = _cfg(["--dflash", "d.gguf", "--spec", "4"])
        self.assertEqual(Service._draft_target(gguf_cfg), ("dflash", "d.gguf", "", 4))

    def test_swap_sends_tabbed_draft_line(self):
        eng = FakeEngine()
        svc = self._svc(eng)
        cfg = _cfg(["--mtp", "packdir/mtp", "--mtp-max-t", "2", "--spec", "4"])
        self.assertTrue(svc._try_swap_draft(cfg))
        line, expect = eng.sent[0]
        self.assertEqual(line, "DRAFT\tmtp\tpackdir/mtp")
        self.assertEqual(expect, "DRAFTED")
        self.assertIsNotNone(eng.hot)                     # (the hot scalars follow the swap)

    def test_wider_spec_declined_without_sending(self):
        eng = FakeEngine()
        svc = self._svc(eng)
        cfg = _cfg(["--mtp", "packdir/mtp", "--spec", "9"])   # engine loaded a 4-wide window
        self.assertFalse(svc._try_swap_draft(cfg))
        self.assertEqual(eng.sent, [])

    def test_multi_row_engine_declined(self):
        eng = FakeEngine(multi=4)
        self.assertFalse(self._svc(eng)._try_swap_draft(_cfg(MTP_ARGS)))

    def test_engine_without_draft_swap_declined(self):
        eng = FakeEngine(info={"spec": 4})
        self.assertFalse(self._svc(eng)._try_swap_draft(_cfg(MTP_ARGS)))
        self.assertEqual(eng.sent, [])

    def test_engine_err_declined(self):
        eng = FakeEngine(error="pack hidden does not match target n_embd (previous drafter restored)")
        self.assertFalse(self._svc(eng)._try_swap_draft(_cfg(MTP_ARGS)))

    def test_hot_from_cfg(self):
        hot = hot_draft_from_cfg(_cfg(MTP_ARGS))
        self.assertEqual(hot["mtp_drafts"], 1)
        self.assertTrue(hot["prompt_lookup"])


if __name__ == "__main__":
    unittest.main()
