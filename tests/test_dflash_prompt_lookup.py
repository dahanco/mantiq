"""Prompt lookup (--suffix-draft) and DFlash2 drafting are independent settings: toggling the
lookup in Engine Settings must never strip --spec or the drafter flags (--dflash / --draft-model),
and a save whose payload does not name a dflash_kind must keep the config's existing drafter kind.

    python -m unittest tests.test_dflash_prompt_lookup -v     (pytest-compatible)
"""
import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import models


def _cfg(args):
    return {"args": list(args), "gpu": [0], "model_name": "qwen4exp",
            "installer": {"family": "qwen"}}


def _rel(args):
    out = {}
    for i, a in enumerate(args):
        if a in ("--spec", "--suffix-draft", "--draft", "--draft-model", "--dflash",
                 "--spec-draft-n-max", "--draft-conf", "--mtp", "--mtp-max-t"):
            out[a] = args[i + 1] if i + 1 < len(args) else None
    return out


REAL_PACK = r"C:\gguf\Dflash\dflash2-q4_0-sel4.pack"
needs_pack = unittest.skipUnless(Path(REAL_PACK).is_file(), "DF2P pack not on this PC")

PACK_ARGS = ["--pack", "packdir", "--native", "model.gguf", "--max-context", "32768",
             "--spec", "4", "--suffix-draft", "4", "--mtp-max-t", "2",
             "--draft", "dflash2", "--draft-model", REAL_PACK,
             "--draft-conf", "0.7"]
GGUF_ARGS = ["--pack", "packdir", "--native", "model.gguf", "--max-context", "32768",
             "--spec", "4", "--suffix-draft", "4",
             "--dflash", "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf",
             "--spec-draft-n-max", "3", "--draft-conf", "0.7"]


class PromptLookupIndependenceTest(unittest.TestCase):
    def _apply_lookup(self, args, lookup, drop_kind=False):
        cfg = _cfg(args)
        shown = models.shown_settings(cfg)
        s = dict(shown)
        s["prompt_lookup"] = lookup
        if drop_kind:
            s.pop("dflash_kind", None)
        return models.apply(cfg, s)

    @needs_pack
    def test_pack_lookup_off_keeps_dflash_and_spec(self):
        out = self._apply_lookup(PACK_ARGS, False)
        rel = _rel(out["args"])
        self.assertEqual(rel.get("--suffix-draft"), "0")
        self.assertEqual(rel.get("--spec"), "4")
        self.assertEqual(rel.get("--draft"), "dflash2")
        self.assertEqual(rel.get("--draft-model"), REAL_PACK)
        self.assertEqual(rel.get("--draft-conf"), "0.7")
        # (VRAM hygiene: solo pack strips the MTP flags entirely - no idle ~359 MiB layer at startup)
        self.assertNotIn("--mtp", rel)
        self.assertNotIn("--mtp-max-t", rel)

    def test_gguf_lookup_off_keeps_dflash_and_spec(self):
        out = self._apply_lookup(GGUF_ARGS, False)
        rel = _rel(out["args"])
        self.assertEqual(rel.get("--suffix-draft"), "0")
        self.assertEqual(rel.get("--spec"), "4")
        self.assertEqual(rel.get("--dflash"), "Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf")
        self.assertEqual(rel.get("--spec-draft-n-max"), "3")
        self.assertNotIn("--mtp", rel)
        self.assertNotIn("--mtp-max-t", rel)

    @needs_pack
    def test_lookup_toggle_changes_only_the_suffix_flag(self):
        def without_suffix(argv):
            out, skip = [], False
            for a in argv:
                if skip:
                    skip = False
                    continue
                if a == "--suffix-draft":
                    skip = True
                    continue
                out.append(a)
            return out

        for args in (PACK_ARGS, GGUF_ARGS):
            on = self._apply_lookup(args, True)["args"]
            off = self._apply_lookup(args, False)["args"]
            self.assertEqual(without_suffix(on), without_suffix(off))
            diff = [(a, b) for a, b in zip(on, off) if a != b]
            self.assertEqual(diff, [("4", "0")])   # only the --suffix-draft value

    @needs_pack
    def test_missing_kind_keeps_the_configs_existing_drafter(self):
        # a stale payload (no dflash_kind) toggling only the lookup must not flip gguf<->pack
        out = self._apply_lookup(GGUF_ARGS, False, drop_kind=True)
        rel = _rel(out["args"])
        self.assertIn("--dflash", rel)
        self.assertNotIn("--draft-model", rel)
        out = self._apply_lookup(PACK_ARGS, False, drop_kind=True)
        rel = _rel(out["args"])
        self.assertEqual(rel.get("--draft-model"), REAL_PACK)
        self.assertNotIn("--dflash", rel)


class HermesAffinityTest(unittest.TestCase):
    def test_hermes_fragment_declares_session_affinity_header(self):
        # Hermes only sends a session header when the provider entry opts in by NAME
        # (get_custom_provider_session_affinity_header); without it Mantiq's ledger sees every
        # turn as anonymous and cannot pin the paused session's checkpoints (keep=).
        from mantiq_core.connect import ConnectTarget, provider_config

        frag = provider_config("hermes", ConnectTarget("http://127.0.0.1:7711/v1", "qwen4exp", 131072))
        entry = frag["providers"]["mantiq"]
        self.assertEqual(entry["session_affinity_header"], "x-opencode-session")

    def test_sessioncache_recognizes_hermes_and_opencode_headers(self):
        from serve.sessioncache import resolve_identity

        self.assertEqual(resolve_identity({"x-opencode-session": "abc"}), ("abc", "x-opencode-session"))
        self.assertEqual(resolve_identity({"X-Hermes-Session-Id": "xyz"}), ("xyz", "x-hermes-session-id"))


class RefreshSpawnTest(unittest.TestCase):
    def test_spawn_refreshes_args_and_env_from_the_written_config(self):
        # the reload after a drafter switch reuses engine.spawn: it must carry the NEW config's flags,
        # not the command captured at server start (the "set to pack, still drafts with the old GGUF" bug)
        from types import SimpleNamespace

        from serve.server import Service, engine_args

        svc = object.__new__(Service)
        svc.engine = SimpleNamespace(spawn=("mntq.exe", ["--dflash", "old.gguf", "--spec", "9"],
                                            "cwd", "log", {"OLD": "1"}))
        cfg = {"args": ["--draft", "dflash2", "--draft-model", "new.pack", "--spec", "4"],
               "gpu": [0], "exe": "mntq.exe"}
        svc._refresh_spawn(cfg)
        exe, args, cwd, log, env = svc.engine.spawn
        self.assertEqual(args, engine_args(cfg))
        self.assertIn("--draft-model", args)
        self.assertNotIn("--dflash", args)
        self.assertNotIn("OLD", env)

    def test_spawn_refresh_noop_without_spawn(self):
        from types import SimpleNamespace

        from serve.server import Service

        svc = object.__new__(Service)
        svc.engine = SimpleNamespace()
        svc._refresh_spawn({"args": [], "gpu": [0]})   # must not raise
        self.assertFalse(hasattr(svc.engine, "spawn"))


if __name__ == "__main__":
    unittest.main()
