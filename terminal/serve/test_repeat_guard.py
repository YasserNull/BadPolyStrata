"""The repeat guard (serve/repeat_guard.py): an exact repeat inside a reply is held back and undone.

The guard alone on token lists, then the whole service with a scripted engine that loops until it is given the
one-step ban (BAN_ONCE_KEY, GEN ban_once=ID)."""
from __future__ import annotations

import contextlib
import io
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.repeat_guard import HOLD, PASS, REWIND, Released, RepeatGuard  # noqa: E402
from serve.server import IM_END, ByteTokenizer, Service  # noqa: E402
from serve.server_parts.base import BAN_ONCE_KEY  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096
UNIT = "The quick brown fox jumps over the lazy dog, then naps by the river bank. "


def ids_of(text):
    return list(text.encode())


class Guard(unittest.TestCase):
    def feed_all(self, g, toks):
        acts = [g.feed(t) for t in toks]
        return acts

    def test_text_that_does_not_repeat_passes(self):
        g = RepeatGuard()
        # lines alike but for a number: the guard may hold for a moment, and each number releases it
        toks = ids_of("".join(f"line {i} says something new each time.\n" for i in range(40)))
        self.assertNotIn(REWIND, self.feed_all(g, toks))
        g = RepeatGuard()
        self.assertEqual(list(g.through(toks)) + g.end(), toks)

    def test_three_copies_rewind_to_the_second_copy_after_the_probe(self):
        g = RepeatGuard()
        u = ids_of(UNIT)
        toks = ids_of("so:\n") + u * 3
        acts = self.feed_all(g, toks)
        self.assertEqual(acts[-1], REWIND)
        first_hold = acts.index(HOLD)
        start2 = 4 + len(u)
        # the first 16 tokens of the second copy pass, then everything is held until the third copy is whole
        self.assertEqual(first_hold, start2 + 16)
        self.assertEqual(set(acts[:first_hold]), {PASS})
        self.assertEqual(set(acts[first_hold:-1]), {HOLD})
        self.assertEqual(g.ban, u[16])
        self.assertEqual(g.ids, toks[:start2 + 16])
        self.assertEqual(g.rewinds, 1)

    def test_a_copy_that_breaks_releases_what_was_held_in_order(self):
        g = RepeatGuard()
        u = ids_of(UNIT)
        toks = ids_of("so:\n") + u + u[:30] + ids_of("!! and then something else entirely.")
        out = list(g.through(toks))
        self.assertEqual(out, toks)
        self.assertFalse(g.rewound)
        self.assertEqual(g.held, [])

    def test_short_periods_need_a_long_stretch(self):
        g = RepeatGuard()
        # a 6-token unit three times is not enough (the stretch must reach 3 * 48 tokens)
        self.assertNotIn(REWIND, self.feed_all(g, ids_of("x: " + "ab cd " * 20)))
        g = RepeatGuard()
        self.assertIn(REWIND, self.feed_all(g, ids_of("x: " + "ab cd " * 40)))

    def test_after_the_last_rewind_everything_passes(self):
        g = RepeatGuard(max_rewinds=2)
        u = ids_of(UNIT)
        for _ in range(2):
            out = list(g.through(u * 4))
            self.assertTrue(g.rewound)
            del out
        self.assertTrue(g.off)
        self.assertEqual(list(g.through(u * 4)), u * 4)

    def test_end_gives_what_is_held_and_released_tokens_go_through_as_they_are(self):
        g = RepeatGuard()
        u = ids_of(UNIT)
        out = list(g.through(u + u[:40]))
        self.assertEqual(out, u + u[:16])
        tail = g.end()
        self.assertEqual(tail, u[16:40])
        self.assertEqual(list(g.through(Released(tail))), tail)

    def test_free_run_stops_where_a_hold_would_start(self):
        g = RepeatGuard()
        u = ids_of(UNIT)
        g.passed(u)
        self.assertEqual(g.free_run(u), 15)        # the 16th token of the copy starts a hold
        g2 = RepeatGuard()
        self.assertEqual(g2.free_run(u + u), len(u) + 15)   # also for a repeat inside the run itself
        self.assertEqual(g.ids, u)                 # free_run changed nothing


class LoopEngine:
    """Writes a few words, then UNIT over and over, until a pass is given the one-step ban: that pass writes
    something else and ends.  `obey` False: it loops whatever it is given."""

    def __init__(self, tok, obey=True):
        self.tok, self.obey = tok, obey
        self.max_context = CTX
        self.info = {"ban_once": 1}
        self.calls = []
        self.end = tok.encode(IM_END, parse_special=True)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        ban = (sampling or {}).get(BAN_ONCE_KEY)
        self.calls.append((list(ids), ban))
        if ban is not None and self.obey:
            script = ids_of(" and then a different thought.") + self.end
        else:
            script = (ids_of("Answer:\n") if len(self.calls) == 1 else []) + ids_of(UNIT) * 6 + self.end
        for t in script[:max_new]:
            if cancel.is_set():
                return
            yield t


class Service_(unittest.TestCase):
    def run_reply(self, engine, guard=True):
        tok = engine.tok
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.repeat_guard = guard
        svc.degenerate_loop_guard = False
        ids = tok.encode("hi")
        content = []
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for kind, x in svc.run(ids, False, None, 3000, {}, threading.Event()):
                if kind == "event" and x.kind == "content":
                    content.append(x.text)
                if kind == "done":
                    done = x
        return "".join(content), done, out.getvalue(), ids

    def test_the_repeat_never_reaches_the_client_and_the_reply_goes_on_from_its_start(self):
        e = LoopEngine(ByteTokenizer())
        text, done, log, ids = self.run_reply(e)
        self.assertEqual(text, "Answer:\n" + UNIT + UNIT[:16] + " and then a different thought.")
        self.assertEqual(done["finish"], "stop")
        self.assertEqual(len(e.calls), 2)
        prompt2, ban = e.calls[1]
        sent = ids_of("Answer:\n" + UNIT + UNIT[:16])
        self.assertEqual(prompt2[-len(sent):], sent)          # the second pass goes on from the hold
        self.assertEqual(ban, ord(UNIT[16]))
        self.assertIsNone(e.calls[0][1])
        self.assertIn("an exact repeat in the reply", log)

    def test_off_or_without_the_engine_key_the_reply_is_as_before(self):
        e = LoopEngine(ByteTokenizer())
        text, _, _, _ = self.run_reply(e, guard=False)
        self.assertEqual(text, "Answer:\n" + UNIT * 6)
        e = LoopEngine(ByteTokenizer())
        e.info = {}
        text, _, _, _ = self.run_reply(e)
        self.assertEqual(text, "Answer:\n" + UNIT * 6)
        self.assertEqual(len(e.calls), 1)

    def test_a_model_that_loops_whatever_it_is_given_is_let_through_after_three_rewinds(self):
        e = LoopEngine(ByteTokenizer(), obey=False)
        text, done, _, _ = self.run_reply(e)
        self.assertEqual(len(e.calls), 4)                     # three rewinds, then the guard lets it pass
        self.assertEqual(done["finish"], "stop")
        self.assertTrue(text.startswith("Answer:\n" + UNIT + UNIT[:16]))
        self.assertTrue(text.endswith(UNIT))


if __name__ == "__main__":
    unittest.main()
