"""Session identity, prefix prediction, outlen buckets and background-job priority.

    python -m unittest tests.test_sessioncache -v     (from the repo root, no GPU needed)
"""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import sessioncache                # noqa: E402
from serve.responses import normalize_request  # noqa: E402
from serve.response_jobs import BackgroundJobs  # noqa: E402


class IdentityTest(unittest.TestCase):
    def test_header_priority(self):
        headers = {"x-session-affinity": "opencode-1", "x-claude-code-session-id": "claude-1"}
        self.assertEqual(sessioncache.resolve_identity(headers), ("claude-1", "x-claude-code-session-id"))
        self.assertEqual(sessioncache.resolve_identity({"Session-Id": "codex-1"}), ("codex-1", "session-id"))

    def test_prompt_cache_key_fallback(self):
        self.assertEqual(sessioncache.resolve_identity({}, "key-1"), ("key-1", "prompt_cache_key"))
        self.assertEqual(sessioncache.resolve_identity(None), (None, None))

    def test_refuses_huge_or_dirty_ids(self):
        self.assertEqual(sessioncache.resolve_identity({"session-id": "x" * 300}), (None, None))
        self.assertEqual(sessioncache.resolve_identity({"session-id": "a\x01b"}), (None, None))
        self.assertEqual(sessioncache.resolve_identity({"session-id": "  "}), (None, None))


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.ledger = sessioncache.SessionLedger(ttl_s=0, block_tokens=16)
        self.ids = list(range(64))

    def test_cold_then_warm_prediction(self):
        led = self.ledger
        self.assertEqual(led.begin(("s1", "x-session-affinity"), self.ids), 0)
        led.finish(("s1", "x-session-affinity"), self.ids, reused=32, output_tokens=4, ok=True, predicted=0)
        warm = list(range(48)) + [10_000 + i for i in range(16)]
        self.assertEqual(led.begin(("s2", "session-id"), warm), 48)
        led.finish(("s2", "session-id"), warm, reused=48, output_tokens=2, ok=True, predicted=48)
        st = led.stats()
        self.assertEqual((st["finished"], st["prompt_tokens"]), (2, 128))
        self.assertEqual((st["predicted_reused_tokens"], st["delivered_reused_tokens"]), (48, 80))
        self.assertEqual(led.session(("s1", "x-session-affinity"))["turns"], 1)

    def test_failed_finish_indexes_nothing_and_releases(self):
        led = self.ledger
        led.begin(("s1", "session-id"), self.ids)
        led.finish(("s1", "session-id"), self.ids, reused=None, output_tokens=0, ok=False, predicted=0)
        self.assertEqual(led.begin(("s2", "session-id"), self.ids), 0)
        self.assertEqual(led.session(("s1", "session-id"))["in_flight"], 0)
        self.assertEqual(led.stats()["finished"], 0)

    def test_evict_oldest_idle_skips_in_flight_and_excluded(self):
        led = self.ledger
        for sid in ("s1", "s2", "s3"):
            led.begin((sid, "session-id"), self.ids)
            led.finish((sid, "session-id"), self.ids, reused=0, output_tokens=1, ok=True, predicted=0)
        led.begin(("live", "session-id"), self.ids)            # in flight: untouchable
        self.assertEqual(led.evict_oldest_idle(2, exclude_sid="s3"), 2)   # s1+s2 fall; s3 excluded, live in flight
        self.assertIsNone(led.session(("s1", "session-id")))
        self.assertIsNone(led.session(("s2", "session-id")))
        self.assertIsNotNone(led.session(("s3", "session-id")))
        self.assertIsNotNone(led.session(("live", "session-id")))
        self.assertEqual(led.evict_oldest_idle(10), 1)          # now s3; live still safe
        self.assertEqual(led.evict_oldest_idle(10), 0)          # only the in-flight session remains

    def test_enforce_ram_cap_drops_idle_until_under_cap(self):
        led = self.ledger
        for sid in ("s1", "s2", "s3"):
            led.begin((sid, "session-id"), self.ids)
            led.finish((sid, "session-id"), self.ids, reused=0, output_tokens=1, ok=True, predicted=0)
        led.begin(("live", "session-id"), self.ids)
        self.assertEqual(led.enforce_ram_cap(0), 0)             # 0 = no cap
        est = led._estimated_bytes()
        self.assertGreater(est, 0)
        dropped = led.enforce_ram_cap(1)                        # tighter than any single session: idle all fall
        self.assertEqual(dropped, 3)
        self.assertEqual(led.stats()["sessions"], 1)            # only the in-flight one remains
        self.assertIsNotNone(led.session(("live", "session-id")))

    def test_available_ram_mb_shape(self):
        value = sessioncache.available_ram_mb(force=True)
        self.assertTrue(value is None or (isinstance(value, int) and value >= 0))

    def test_anonymous_prompts_still_index(self):
        led = self.ledger
        led.begin(None, self.ids)
        led.finish(None, self.ids, reused=0, output_tokens=1, ok=True, predicted=0)
        self.assertEqual(led.begin(None, self.ids), 64)

    def test_ttl_evicts_idle_but_never_in_flight(self):
        now = [1000.0]
        led = sessioncache.SessionLedger(ttl_s=60, max_sessions=100, block_tokens=16, clock=lambda: now[0])
        led.begin(("busy", "session-id"), self.ids)          # never finished: stays in flight
        led.begin(("idle", "session-id"), self.ids)
        led.finish(("idle", "session-id"), self.ids, reused=0, output_tokens=1, ok=True, predicted=0)
        now[0] += 3600
        led.begin(("new", "session-id"), self.ids)           # sweeps here
        self.assertIsNotNone(led.session(("busy", "session-id")))
        self.assertIsNone(led.session(("idle", "session-id")))


class KeepHashTest(unittest.TestCase):
    def test_finish_stores_seam_last_and_end_hashes(self):
        led = sessioncache.SessionLedger(ttl_s=0, block_tokens=16)
        ids = list(range(20))
        led.begin(("s1", "session-id"), ids)
        led.finish(("s1", "session-id"), ids, reused=0, output_tokens=1, ok=True, predicted=0, open_tokens=4)
        expect = [sessioncache.token_hash(ids[:n]) for n in (16, 19, 20)]
        self.assertEqual(led.session(("s1", "session-id"))["keep_hashes"], expect)
        self.assertEqual(sessioncache.token_hash([]), 14695981039346656037)

    def test_keep_hashes_excludes_self_and_orders_recent_first(self):
        led = sessioncache.SessionLedger(ttl_s=0, block_tokens=16)
        for sid, base in (("old", 100), ("new", 200), ("mine", 300)):
            ids = [base + i for i in range(20)]
            led.begin((sid, "session-id"), ids)
            led.finish((sid, "session-id"), ids, reused=0, output_tokens=1, ok=True, predicted=0, open_tokens=2)
        got = led.keep_hashes(exclude_sid="mine")
        mine = {sessioncache.token_hash([300 + i for i in range(n)]) for n in (18, 19, 20)}
        self.assertTrue(mine.isdisjoint(got))
        self.assertEqual(got[0], sessioncache.token_hash([200 + i for i in range(18)]))   # newest session first
        self.assertLessEqual(len(got), 24)

    def test_min_reuse_decision(self):
        f = sessioncache.min_reuse_tokens
        self.assertEqual(f(300, True, 512), 512)    # short mount under pressure: skip its restore
        self.assertEqual(f(300, False, 512), 0)     # nobody waiting: mount anyway
        self.assertEqual(f(0, True, 512), 0)        # nothing to mount either way
        self.assertEqual(f(4096, True, 512), 0)     # mount is long: worth it
        self.assertEqual(f(300, True, 0), 0)        # disabled

    def test_sampling_keys_carry_keep(self):
        from serve.server import StrataEngine
        keys = StrataEngine.sampling_keys({"_keep": [123, 456]})
        self.assertIn("keep=123,456", keys)
        self.assertNotIn("keep=", StrataEngine.sampling_keys({}))
        self.assertNotIn("keep=", StrataEngine.sampling_keys({"temperature": 0, "_keep": []}))
        greedy = StrataEngine.sampling_keys({"temperature": 0, "_keep": [7]})
        self.assertIn("keep=7", greedy)
        self.assertIn("minreuse=512", StrataEngine.sampling_keys({"_minreuse": 512}))
        self.assertIn("minreuse=512", StrataEngine.sampling_keys({"temperature": 0, "_minreuse": 512}))
        self.assertNotIn("minreuse=", StrataEngine.sampling_keys({"_minreuse": 0}))


class OutlenTest(unittest.TestCase):
    def test_rules(self):
        b = sessioncache.outlen_bucket
        self.assertEqual(b({"enable_thinking": True}), "long")
        self.assertEqual(b({"enable_thinking": True, "max_tokens": 100}), "unknown")   # ceiling
        self.assertEqual(b({"reasoning_effort": "high", "tools": [{}]}), "long")
        self.assertEqual(b({"tools": [{}]}), "short")
        self.assertEqual(b({"tools": [{}], "enable_thinking": False}), "short")
        self.assertEqual(b({"tool_choice": "required"}), "short")
        self.assertEqual(b({"max_tokens": 100}), "short")
        self.assertEqual(b({}), "unknown")
        self.assertEqual(b({}, thinking=True), "long")
        self.assertEqual(b({"tools": [{}]}, thinking=True), "long")

    def test_tiers(self):
        self.assertEqual(sessioncache.tier_priority("priority"), 10)
        self.assertEqual(sessioncache.tier_priority("flex"), -10)
        self.assertEqual(sessioncache.tier_priority("auto"), 0)
        self.assertEqual(sessioncache.tier_priority(None), 0)


class ServiceTierTest(unittest.TestCase):
    def test_responses_accepts_tiers(self):
        normalize_request({"model": "m", "input": "hi", "service_tier": "flex"})
        normalize_request({"model": "m", "input": "hi", "service_tier": "priority"})
        with self.assertRaises(ValueError):
            normalize_request({"model": "m", "input": "hi", "service_tier": "ludicrous"})


class FairLockPriorityTest(unittest.TestCase):
    """The one-place priority pick (serve/server.py FairLock): priority first, aging against
    starvation, FIFO within a tier, and unchanged FIFO with several places."""

    def _run_waiters(self, lock, specs, release_after):
        """Hold the lock, queue each (name, priority, settle_s) waiter in order, release, return the
        order they acquired in. Each waiter releases right after recording itself."""
        order = []

        def waiter(name, priority):
            if lock.acquire(units=1, priority=priority, timeout=10):
                order.append(name)
                lock.release(units=1)

        lock.acquire()
        threads = []
        for name, priority, settle in specs:
            t = threading.Thread(target=waiter, args=(name, priority), daemon=True)
            t.start()
            threads.append(t)
            deadline = time.time() + 5
            while lock.waiting() < len(threads) and time.time() < deadline:
                time.sleep(0.01)
            if settle:
                time.sleep(settle)
        release_after()
        for t in threads:
            t.join(10)
        lock.release() if lock.locked() else None
        return order

    def test_priority_beats_arrival_with_one_place(self):
        from serve.server import FairLock
        lock = FairLock(1, aging_s=0)
        order = self._run_waiters(lock, [("flex", -10, 0), ("urgent", 10, 0), ("normal", 0, 0)],
                                  lambda: lock.release())
        self.assertEqual(order, ["urgent", "normal", "flex"])

    def test_same_priority_is_fifo(self):
        from serve.server import FairLock
        lock = FairLock(1, aging_s=0)
        order = self._run_waiters(lock, [("first", 0, 0), ("second", 0, 0)], lambda: lock.release())
        self.assertEqual(order, ["first", "second"])

    def test_aging_lifts_a_long_waiter(self):
        from serve.server import FairLock
        lock = FairLock(1, aging_s=0.05)   # one tier per 50 ms: 300 ms of waiting = +60 points
        order = self._run_waiters(lock, [("flex", -10, 0.3), ("urgent", 10, 0)], lambda: lock.release())
        self.assertEqual(order, ["flex", "urgent"])

    def test_several_places_keep_fifo(self):
        from serve.server import FairLock
        lock = FairLock(2, aging_s=0)
        lock.acquire(units=2)   # hold both places, as an all-places waiter would wait for
        order = []

        def waiter(name, priority):
            if lock.acquire(units=1, priority=priority, timeout=10):
                order.append(name)
                lock.release(units=1)

        threads = []
        for name, priority in (("flex", -10), ("urgent", 10)):
            t = threading.Thread(target=waiter, args=(name, priority), daemon=True)
            t.start()
            threads.append(t)
            deadline = time.time() + 5
            while lock.waiting() < len(threads) and time.time() < deadline:
                time.sleep(0.01)
        lock.release(units=1)   # one place free: the FIFO head (flex) takes it, priority notwithstanding
        for t in threads:
            t.join(10)
        lock.release(units=1)
        self.assertEqual(order, ["flex", "urgent"])


class ValidateConfigTest(unittest.TestCase):
    def _cfg(self, obj):
        import json as _json
        import tempfile
        fd, path = tempfile.mkstemp(suffix=".json")
        with open(fd, "w", encoding="utf-8") as f:
            f.write(obj if isinstance(obj, str) else _json.dumps(obj))
        self.addCleanup(lambda: __import__("pathlib").Path(path).unlink(missing_ok=True))
        return path

    def test_valid_and_invalid_configs(self):
        from serve.server import validate_server_config
        errors, _ = validate_server_config(self._cfg({}), "mock")
        self.assertEqual(errors, [])
        errors, _ = validate_server_config(self._cfg({"args": "oops", "port": 70000}), "mock")
        self.assertEqual(len(errors), 2)
        errors, _ = validate_server_config(self._cfg("{not json"), "mock")
        self.assertTrue(errors)
        errors, _ = validate_server_config(self._cfg([1, 2]), "mntq")
        self.assertTrue(errors)
        errors, _ = validate_server_config(None, "mock")
        self.assertTrue(errors)
        errors, _ = validate_server_config(self._cfg({"exe": "C:/definitely/not/here.exe"}), "mntq")
        self.assertTrue(any("exe" in e for e in errors))
        errors, _ = validate_server_config(self._cfg({"exe": "C:/definitely/not/here.exe"}), "mock")
        self.assertEqual(errors, [])   # the mock engine never opens it


class _Store:
    def put(self, owner, response, inputs):
        pass


def _limits():
    return {"JOB_TTL_S": 60, "EVENT_BYTES": 1 << 20, "EVENT_COUNT": 100, "JOB_INPUT_BYTES": 1 << 20,
            "JOB_ENTRIES": 16, "JOB_OWNER_ENTRIES": 16, "JOB_TIMEOUT_S": 30, "JOB_WORKERS": 1,
            "STREAM_READERS": 4, "STREAM_OWNER_READERS": 2}


class JobPriorityTest(unittest.TestCase):
    def test_priority_then_fifo(self):
        jobs = BackgroundJobs(_Store(), _limits())
        ran, release = [], threading.Event()

        def make(name, block=False):
            def work(cancel, rid):
                ran.append(name)
                if block:
                    release.wait(10)
                yield "response.completed", {"type": "response.completed",
                                             "response": {"id": rid, "status": "completed", "output": []}}
            return work

        def submit(name, priority=0, block=False):
            jobs.submit("owner", {"id": f"resp_{name}", "status": "queued", "created_at": int(time.time())},
                        None, make(name, block), priority=priority)

        try:
            submit("blocker", block=True)
            deadline = time.time() + 5
            while not ran and time.time() < deadline:
                time.sleep(0.02)
            submit("flex", priority=-10)
            submit("normal")
            submit("urgent", priority=10)
            submit("normal2")
            release.set()
            deadline = time.time() + 10
            while time.time() < deadline:
                if jobs.stats().get("completed", 0) == 5:
                    break
                time.sleep(0.02)
            self.assertEqual(ran, ["blocker", "urgent", "normal", "normal2", "flex"])
        finally:
            release.set()
            jobs.close(timeout=5)


if __name__ == "__main__":
    unittest.main()
