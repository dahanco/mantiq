"""The dashboard's browser opening (serve/server.py's open_dashboard): a fresh window and fresh code on
every start, on the stable profile whose IndexedDB/localStorage keep the chats - in place, never copied
per start.  A still-open dashboard window of the previous start is closed first (else Chrome folds the
launch into it: old window, old tab, old cache), the profile's HTTP/code caches are cleared, and the
address carries a per-start ?fresh=.  Storage a throwaway profile still holds is carried over only when
the stable profile has none for the origin yet.

    python -m unittest tests.test_open_dashboard -v     (from the repo root)
"""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import _dashboard_pids, _fresh_url, _seed_dashboard_profile, open_dashboard
from mantiq_core.utils import port_is_free

ORIGIN_DB = "http_127.0.0.1_7711.indexeddb.leveldb"


def seed_storage(profile: Path, text: str) -> Path:
    db = profile / "Default" / "IndexedDB" / ORIGIN_DB
    db.mkdir(parents=True)
    (db / "chat.txt").write_text(text)
    ls = profile / "Default" / "Local Storage" / "leveldb"
    ls.mkdir(parents=True)
    (ls / "prefs.txt").write_text(text)
    return db


class FreshUrlTest(unittest.TestCase):
    def test_bare_and_fragment_urls(self):
        u = _fresh_url("http://127.0.0.1:7711/")
        self.assertTrue(u.startswith("http://127.0.0.1:7711/?fresh="), u)
        u = _fresh_url("http://127.0.0.1:7711/#models")
        self.assertTrue(u.startswith("http://127.0.0.1:7711/?fresh="), u)
        self.assertTrue(u.endswith("#models"), u)
        # (a stale fresh= is replaced, not stacked)
        u = _fresh_url(u)
        self.assertEqual(u.count("fresh="), 1)

    def test_each_start_differs(self):
        self.assertNotEqual(_fresh_url("http://127.0.0.1:7711/"),
                            _fresh_url("http://127.0.0.1:7711/"))


class SeedProfileTest(unittest.TestCase):
    def test_newest_storage_wins_when_missing(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            old, new, dst = d / "old", d / "new", d / "stable"
            seed_storage(old, "old chats")
            db = seed_storage(new, "new chats")
            os.utime(db, (2_000_000_000, 2_000_000_000))
            os.utime(old / "Default" / "IndexedDB" / ORIGIN_DB, (1_000_000_000, 1_000_000_000))
            _seed_dashboard_profile("http://127.0.0.1:7711/", dst, [old, new])
            got = dst / "Default" / "IndexedDB" / ORIGIN_DB / "chat.txt"
            self.assertEqual(got.read_text(), "new chats")
            ls = dst / "Default" / "Local Storage" / "leveldb" / "prefs.txt"
            self.assertEqual(ls.read_text(), "new chats")

    def test_existing_storage_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            dst, src = d / "stable", d / "throwaway"
            seed_storage(dst, "my chats")
            seed_storage(src, "throwaway chats")
            _seed_dashboard_profile("http://127.0.0.1:7711/", dst, [src])
            got = dst / "Default" / "IndexedDB" / ORIGIN_DB / "chat.txt"
            self.assertEqual(got.read_text(), "my chats")

    def test_default_without_origin_storage_is_seeded(self):
        # (recovery: the profile was used, but holds no storage for this origin - a throwaway from a
        # brief fresh-profile start still has the chats)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            dst, src = d / "stable", d / "throwaway"
            (dst / "Default").mkdir(parents=True)
            seed_storage(src, "kept chats")
            _seed_dashboard_profile("http://127.0.0.1:7711/", dst, [src])
            got = dst / "Default" / "IndexedDB" / ORIGIN_DB / "chat.txt"
            self.assertEqual(got.read_text(), "kept chats")

    def test_no_storage_no_copy(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _seed_dashboard_profile("http://127.0.0.1:7711/", d / "stable", [d / "none"])
            self.assertFalse((d / "stable").exists())


class PortIsFreeTest(unittest.TestCase):
    def test_listening_port_is_busy_even_with_reuse_addr(self):
        # (Windows lets a second SO_REUSEADDR bind succeed beside an active listener: a bind probe
        # says "free" while a leftover engine holds the port, and both then listen at once.  The
        # connect probe must say busy.)
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        try:
            self.assertFalse(port_is_free(port))
        finally:
            s.close()
        self.assertTrue(port_is_free(port))


class LlamaLabelTest(unittest.TestCase):
    def test_dense_lane_label_and_quant(self):
        from serve.models import llama_label, llama_parts, quant_label
        cfg = {"engine": "llama", "model_name": "Qwopus3.5-9B-Coder-MTP-Q4_K_M",
               "args": ["-m", "Qwopus3.5-9B-Coder-MTP-Q4_K_M.gguf"]}
        self.assertEqual(llama_parts(cfg), ("Qwopus3.5-9B-Coder-MTP", "Q4_K_M"))
        self.assertEqual(llama_label(cfg), "Qwopus3.5-9B-Coder-MTP · Q4_K_M")
        self.assertEqual(quant_label(cfg, Path("mntq-Qwopus3.5-9B-Coder-MTP-Q4_K_M.json")), "Q4_K_M")
        cfg2 = {"engine": "llama", "model_name": "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002"}
        self.assertEqual(llama_label(cfg2), "Qwen4-35B-A3B · UD-Q4_K_M")
        # (a config without model_name falls back to its -m file)
        cfg3 = {"engine": "llama", "args": ["-m", "Dense-Model-IQ1_S.gguf"]}
        self.assertEqual(llama_parts(cfg3), ("Dense-Model", "IQ1_S"))
        self.assertEqual(llama_label(cfg3), "Dense-Model · IQ1_S")


class DenseLaneRoutingTest(unittest.TestCase):
    """A dense (separate) llama lane always runs behind the Mantiq dashboard (serve/server.py driving
    llama-server on a private port): every start path - run script, --config, dashboard switch - serves
    Mantiq on the public port, never llama-server's own UI with its 404 route."""

    def _cfg(self, d: Path) -> Path:
        cfg = d / "mntq-dense.json"
        cfg.write_text('{"engine": "llama", "exe": "llama-server.exe", "args": '
                       '["-m", "m.gguf", "--host", "127.0.0.1", "--port", "7711"], "cwd": ".", '
                       '"model_name": "dense"}')
        return cfg

    def _start(self, td, env):
        from types import SimpleNamespace as NS
        import mantiq_core.runtime as rt
        calls = {"direct": 0, "server": 0}
        with mock.patch.dict(os.environ, env, clear=False), \
             mock.patch.object(rt, "start_llama", lambda c, a: calls.__setitem__("direct", calls["direct"] + 1) or 0), \
             mock.patch.object(rt, "setup_screen", return_value=False), \
             mock.patch.object(rt, "server_command", lambda c, a: (["cmd"], {}, {})), \
             mock.patch.object(rt, "run_server", lambda cmd, env=None: calls.__setitem__("server", calls["server"] + 1) or 0):
            rc = rt.start(self._cfg(Path(td)), NS(host=None, port=7711, api_key=None, gpu=None, gpus=None))
        self.assertEqual(rc, 0)
        return calls

    def test_switch_start_goes_through_the_dashboard(self):
        with tempfile.TemporaryDirectory() as td:
            calls = self._start(td, {"MNTQ_SWITCH_FROM": "-"})
        self.assertEqual(calls, {"direct": 0, "server": 1})

    def test_plain_start_also_goes_through_the_dashboard(self):
        env = {k: v for k, v in os.environ.items() if k != "MNTQ_SWITCH_FROM"}
        with tempfile.TemporaryDirectory() as td:
            calls = self._start(td, env)
        self.assertEqual(calls, {"direct": 0, "server": 1})

    def test_dashboard_command_exports_tokenizer_from_the_model_itself(self):
        # (a dense-lane config names no installer record and no tokenizer: the wrapped start exports
        # the tokenizer from the config's own -m GGUF, like an installer lane's would)
        import socket
        from types import SimpleNamespace as NS
        import mantiq_core.runtime as rt
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            exe = d / "llama-server.exe"; exe.write_text("")
            model = d / "m.gguf"; model.write_text("")
            cfg_path = d / "mntq-testdense999.json"
            cfg = {"engine": "llama", "exe": str(exe),
                   "args": ["-m", str(model), "--host", "127.0.0.1", "--port", "7712", "-c", "2048"],
                   "cwd": str(d), "model_name": "dense999"}
            cfg_path.write_text("{}")
            pack = rt.ROOT / "models_cfg" / "packs" / "testdense999"
            self.addCleanup(shutil.rmtree, pack, True)

            def fake_run(cmd, env=None):
                tok = Path(cmd[cmd.index("--out") + 1]) / "tokenizer"
                tok.mkdir(parents=True, exist_ok=True)
                (tok / "vocab.json").write_text("{}")
                return 0

            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                free_port_no = s.getsockname()[1]
            with mock.patch.object(rt, "run", fake_run):
                cmd, _env, _info = rt.external_server_command(
                    cfg_path, cfg, NS(port=free_port_no, host=None, api_key=None))
            self.assertIn("--engine", cmd)
            self.assertEqual(cmd[cmd.index("--engine") + 1], "llama")
            self.assertIn("--config", cmd)


@unittest.skipUnless(sys.platform == "win32", "the Chrome/Edge launch path is Windows-only")
class OpenDashboardStableTest(unittest.TestCase):
    def test_stable_profile_chats_kept_cache_cleared_fresh_url(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        fake_exe = tmp / "chrome.exe"
        fake_exe.write_text("")
        local = tmp / "localappdata"
        profile = local / "Mantiq" / "dashboard-profiles" / "chrome"
        seed_storage(profile, "kept chats")
        for rel in ("Cache", "Code Cache", "GPUCache", os.path.join("Network", "Cache")):
            cache = profile / "Default" / rel
            cache.mkdir(parents=True)
            (cache / "entry.bin").write_text("stale")
        sess = profile / "Default" / "Sessions"
        sess.mkdir(parents=True)
        (sess / "Session_1").write_text("old tabs")
        (profile / "Default" / "Current Session").write_text("old tabs")
        sw = profile / "Default" / "Service Worker" / "CacheStorage" / "origin"
        sw.mkdir(parents=True)
        (sw / "sw.js").write_text("llama-server workbox worker")
        (profile / "Default" / "Session Storage").mkdir(parents=True)

        def fake_expandvars(p):
            return str(fake_exe) if "Chrome" in p else os.path.expandvars(p)

        popen_calls, pid_lookups = [], []
        env = {k: v for k, v in os.environ.items() if k != "MNTQ_DASHBOARD_PROFILE"}
        env["LOCALAPPDATA"] = str(local)
        with mock.patch.dict(os.environ, env, clear=True), \
             mock.patch("serve.server.os.path.expandvars", fake_expandvars), \
             mock.patch("serve.server.subprocess.Popen", lambda cmd, **kw: popen_calls.append(cmd)), \
             mock.patch("serve.server._dashboard_pids",
                        lambda profiles, names=("chrome.exe", "msedge.exe"): pid_lookups.append(profiles) or []):
            open_dashboard("http://127.0.0.1:7711/")
            # (the previous start's cache is back by the second start: cleared again)
            cache = profile / "Default" / "Cache"
            cache.mkdir(parents=True, exist_ok=True)
            (cache / "entry.bin").write_text("stale again")
            open_dashboard("http://127.0.0.1:7711/")
        self.assertEqual(len(popen_calls), 2)
        for cmd in popen_calls:
            self.assertIn("--new-window", cmd)
            self.assertIn(f"--user-data-dir={profile}", cmd)   # (the stable profile, both starts)
            self.assertTrue(cmd[-1].startswith("http://127.0.0.1:7711/?fresh="), cmd[-1])
        self.assertNotEqual(popen_calls[0][-1], popen_calls[1][-1])
        # (chats stayed in place, untouched; the caches are gone)
        got = profile / "Default" / "IndexedDB" / ORIGIN_DB / "chat.txt"
        self.assertEqual(got.read_text(), "kept chats")
        for rel in ("Cache", "Code Cache", "GPUCache", os.path.join("Network", "Cache")):
            self.assertFalse((profile / "Default" / rel).exists(), rel)
        # (no previous tabs to restore into the new window)
        self.assertFalse(sess.exists())
        self.assertFalse((profile / "Default" / "Current Session").exists())
        # (a service worker from llama-server's UI on this origin must not keep intercepting requests)
        self.assertFalse((profile / "Default" / "Service Worker").exists())
        self.assertFalse((profile / "Default" / "Session Storage").exists())
        # (the previous dashboard window on this profile is looked up and closed before launching)
        self.assertTrue(pid_lookups and any(profile in ps for ps in pid_lookups), pid_lookups)


@unittest.skipUnless(sys.platform == "win32", "the process matcher is Windows-only")
class DashboardPidsTest(unittest.TestCase):
    def test_matches_only_the_profile_on_the_command_line(self):
        import subprocess
        base = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, base, True)
        prof, other = base / "profile-a", base / "profile-b"
        procs = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)",
                                    f"--user-data-dir={p}"]) for p in (prof, other)]
        try:
            matched = _dashboard_pids([prof], names=("python.exe",))
        finally:
            for p in procs:
                p.kill()
            for p in procs:
                p.wait(timeout=10)
        self.assertIn(procs[0].pid, matched)
        self.assertNotIn(procs[1].pid, matched)


if __name__ == "__main__":
    unittest.main()
