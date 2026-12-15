"""The dashboard's "Skip thinking" (POST /v1/strata/escape-thinking): a one-shot Event in the request's
sampling (`_escape_thinking`, set by the handler for a web-app job) makes Service._sliced close the thinking
with the model's end-of-thinking token at its next sentence or line end - or ESCAPE_THINK_GRACE tokens past
the click when there is none - and go on with the answer in the same request. A fake engine, no GPU.

    python -m unittest tests.test_escape_thinking -v     (from the repo root)
"""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.loop_guard import ToolSafeGuard
from serve.server import ESCAPE_THINK_GRACE, Service

THINK_END = 9999


class FakeTok:
    def decode(self, ids):
        return "".join(chr(t) if t != THINK_END else "</think>" for t in ids)


class FakeEngine:
    """One scripted token list per generate() call; each token may carry a hook run just before it yields
    (the click, arriving mid-stream)."""
    can_pause = False

    def __init__(self, script):
        self.script, self.calls, self.last = script, [], None

    def generate(self, ids, n, sampling, cancel, embeddings=None):
        self.calls.append((list(ids), dict(sampling or {})))
        toks = self.script.pop(0)
        self.last = {"generated": len(toks)}
        for t, hook in toks:
            if hook:
                hook()
            yield t


class FakeStat:
    def clear(self):
        pass


def chars(s, hook_at=None, hook=None):
    return [(ord(ch), hook if hook_at is not None and i == hook_at else None) for i, ch in enumerate(s)]


def make_svc(engine):
    svc = object.__new__(Service)
    svc.engine, svc.tok = engine, FakeTok()
    svc.think_end_id, svc.stopping = THINK_END, False
    svc.stop_ids = {8888}
    svc.status_lock, svc.status = threading.Lock(), {}
    return svc


def text_of(ids):
    return "".join(chr(t) if t != THINK_END else "</think>" for t in ids)


class EscapeThinkingTest(unittest.TestCase):
    def sliced(self, script, escape, guard=False):
        eng = FakeEngine(script)
        svc = make_svc(eng)
        g = ToolSafeGuard(THINK_END, True, piece=svc._guard_piece()) if guard else None
        out = list(svc._sliced([1, 2, 3], 500, {"_escape_thinking": escape}, threading.Event(), None,
                               [True, True], FakeStat(), g))
        return text_of(out), eng

    def test_closes_at_next_boundary_then_answers(self):
        esc = threading.Event()
        t1 = chars("I need to think. More and more thinking goes on here. And even more follows. ",
                   hook_at=25, hook=esc.set)
        text, eng = self.sliced([t1, chars("The answer.")], esc)
        self.assertEqual(text, "I need to think. More and more thinking goes on here.</think>The answer.")
        self.assertEqual(len(eng.calls), 2)                 # closed, then resumed as the answer
        self.assertFalse(esc.is_set())                      # one-shot: spent
        for _, sampling in eng.calls:                       # the Event never reaches the engine
            self.assertNotIn("_escape_thinking", sampling)

    def test_closes_after_grace_without_a_boundary(self):
        esc = threading.Event()
        t1 = chars("x" * 300, hook_at=10, hook=esc.set)
        text, _ = self.sliced([t1, chars("Ans.")], esc)
        self.assertEqual(text, "x" * (11 + ESCAPE_THINK_GRACE) + "</think>Ans.")

    def test_natural_close_wins_and_spends_the_skip(self):
        esc = threading.Event()
        t1 = chars("plan", hook_at=2, hook=esc.set) + [(THINK_END, None)] + chars("Real answer.")
        text, eng = self.sliced([t1], esc)
        self.assertEqual(text, "plan</think>Real answer.")
        self.assertEqual(len(eng.calls), 1)                 # no second close, no resume
        self.assertFalse(esc.is_set())                      # must not kill a later round's thinking

    def test_loop_guard_on_flushes_and_closes_once(self):
        esc = threading.Event()
        t1 = chars("alpha beta gamma delta epsilon zeta eta theta iota kappa. lambda mu nu xi.",
                   hook_at=20, hook=esc.set)
        text, _ = self.sliced([t1, chars("Guarded answer.")], esc, guard=True)
        self.assertEqual(text.count("</think>"), 1)
        self.assertTrue(text.endswith("Guarded answer."))
        self.assertFalse(esc.is_set())


if __name__ == "__main__":
    unittest.main()
