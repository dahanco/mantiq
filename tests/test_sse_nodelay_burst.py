"""SSE streaming latency guards (strata-relic v0.3.0 / upstream Strata #10915, MIT/VitalyAnkh):

  1. TCP_NODELAY on accepted connections (Handler.disable_nagle_algorithm), verified on a live socket.
  2. The closing OpenAI SSE chunk(s) are classified for coalescing with `data: [DONE]`.
  3. StrataEngine.generate() drains already-queued "T " burst lines with get_nowait() (no timed
     get per token), checking cancel on each.

    python -m unittest tests.test_sse_nodelay_burst -v     (from the repo root)
"""
import io
import queue
import socket
import sys
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve import server


class NodelaySocketTest(unittest.TestCase):
    def test_handler_sets_tcp_nodelay_on_accepted_socket(self):
        import types
        handler = server.make_handler(types.SimpleNamespace(cors_origins=[]))
        self.assertTrue(handler.disable_nagle_algorithm)
        seen = []

        class Probe(handler):
            def do_GET(self):
                seen.append(self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
                self._sse()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def log_message(self, *a):
                pass

        srv = HTTPServer(("127.0.0.1", 0), Probe)
        t = threading.Thread(target=srv.handle_request, daemon=True)
        t.start()
        with socket.create_connection(srv.server_address, timeout=5) as c:
            c.sendall(b"GET / HTTP/1.0\r\nHost: x\r\n\r\n")
            body = c.recv(65536)
        t.join(timeout=5)
        srv.server_close()
        self.assertIn(b"text/event-stream", body)
        self.assertEqual(seen, [1])


class ClosingChunkTest(unittest.TestCase):
    def test_finish_and_usage_chunks_are_closing(self):
        self.assertTrue(server._sse_closing({"choices": [{"finish_reason": "stop"}]}))
        self.assertTrue(server._sse_closing({"choices": [], "usage": {"total_tokens": 3}}))
        self.assertFalse(server._sse_closing({"choices": [{"delta": {"content": "x"}}]}))
        self.assertFalse(server._sse_closing({"choices": [{"delta": {}, "finish_reason": None}]}))
        self.assertFalse(server._sse_closing(None))
        self.assertFalse(server._sse_closing("data: x"))


class TimedQueue(queue.Queue):
    def __init__(self):
        super().__init__()
        self.timed_gets = 0

    def get(self, block=True, timeout=None):
        if timeout is not None:
            self.timed_gets += 1
        return super().get(block, timeout)


class BurstDrainTest(unittest.TestCase):
    def _engine(self, n_tokens):
        eng = server.StrataEngine.__new__(server.StrataEngine)
        q = TimedQueue()
        for i in range(n_tokens):
            q.put(f"T {1000 + i}")
        q.put("DONE 8 3 0 0 stop")   # _parse_done's fields: generated prompt prompt_ms decode_ms finish
        eng.lines = q
        eng.multi = False

        class FakeStdin(io.StringIO):
            def flush(self):
                pass

        class FakeProc:
            stdin = FakeStdin()
        eng.proc = FakeProc()
        eng.can_stop = False
        return eng, q

    def test_burst_drains_without_timed_gets(self):
        eng, q = self._engine(8)
        got = list(eng.generate([1, 2, 3], 8, {}, threading.Event()))
        self.assertEqual(got, [1000 + i for i in range(8)])
        self.assertLessEqual(q.timed_gets, 1)   # only the first (possibly waiting) get is timed

    def test_cancel_mid_burst_stops(self):
        eng, q = self._engine(8)
        cancel = threading.Event()
        gen = eng.generate([1], 8, {}, cancel)
        self.assertEqual(next(gen), 1000)
        cancel.set()
        self.assertEqual(list(gen), [])          # next queued token sees cancel and returns


if __name__ == "__main__":
    unittest.main()
