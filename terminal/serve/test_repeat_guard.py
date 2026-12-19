"""The repeat guard (serve/repeat_guard.py): an exact repeat inside a reply is held back and undone.

The guard alone on token lists, then the whole service with a scripted engine that loops until it is given the
one-step ban (BAN_ONCE_KEY, GEN ban_once=ID)."""
from __future__ import annotations

import contextlib
import io
import json
import urllib.request
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.repeat_guard import HOLD, IDEA_NOTE, PASS, REWIND, IdeaGuard, Released, RepeatGuard  # noqa: E402
from serve.server import IM_END, ByteTokenizer, Service, serve  # noqa: E402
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
        ev = done["repeat_guard"]
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0]["guard"], ev[0]["kind"], ev[0]["period"]), ("exact", "answer", len(UNIT)))
        self.assertEqual(ev[0]["repeated"], UNIT)
        self.assertEqual(ev[0]["banned_text"], UNIT[16])
        self.assertIn("rewind 1 of 3", ev[0]["action"])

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


WORDS = ("alpha bravo cedar delta ember fjord grove harbor iris jasper kelp lumen maple nectar onyx pine quartz "
         "raven sable tundra umber violet willow xenon yarrow zephyr").split()


def sentence(i):
    # distinct words in a distinct order: no long passage is shared between two of them
    return " ".join(WORDS[(i * 7 + k * 3) % len(WORDS)] + str(i) for k in range(9)) + ".\n"


SENTENCES = [sentence(i) for i in range(12)]
ROUND = ("Maybe the cache is stale, so the value is old.\nBut the value was set just before, so it is new.\n"
         "So maybe the cache is stale after all.\n")


class Ideas(unittest.TestCase):
    def boundary(self, t):
        return t == ord("\n")

    def test_thinking_that_goes_forward_is_left_alone(self):
        g = IdeaGuard()
        for i, t in enumerate(ids_of("".join(sentence(i) for i in range(120)))):
            g.add(t, i)
            if g.due():
                self.assertIsNone(g.check(self.boundary))

    def test_going_round_is_cut_at_the_second_copy_at_a_line_start(self):
        g = IdeaGuard()
        head = "".join(SENTENCES)
        text = head + ROUND * 25
        cut = None
        for i, t in enumerate(ids_of(text)):
            g.add(t, i)
            if g.due():
                cut = g.check(self.boundary)
                if cut is not None:
                    break
        self.assertIsNotNone(cut)
        self.assertEqual(cut, len(head) + len(ROUND))     # the first copy of the round stays
        self.assertEqual(g.cuts, 1)
        self.assertEqual(len(g.toks), cut)


class IdeaEngine:
    """Thinks forward a little, then goes round the same passages until the prompt ends with IDEA_NOTE."""

    def __init__(self, tok):
        self.tok, self.max_context, self.info, self.calls = tok, 32768, {}, []
        self.end = tok.encode(IM_END, parse_special=True)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(list(ids))
        note = ids_of(IDEA_NOTE)
        if ids[-len(note):] == note:
            script = ids_of("A cache key check settles it.\n</think>\n\nThe key was wrong.") + self.end
        else:
            script = ids_of("".join(SENTENCES) + ROUND * 25 + "</think>\n\nstuck") + self.end
        for t in script[:max_new]:
            if cancel.is_set():
                return
            yield t


class IdeaService(unittest.TestCase):
    def test_the_thinking_is_taken_back_and_goes_on_with_the_line(self):
        tok = ByteTokenizer()
        e = IdeaEngine(tok)
        svc = Service(e, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        thinking, content = [], []
        with contextlib.redirect_stdout(io.StringIO()) as out:
            for kind, x in svc.run(tok.encode("hi"), True, None, 8000, {}, threading.Event()):
                if kind == "event" and x.kind == "reasoning":
                    thinking.append(x.text)
                if kind == "event" and x.kind == "content":
                    content.append(x.text)
                if kind == "done":
                    done = x
        self.assertEqual("".join(content).strip(), "The key was wrong.")
        ev = done["repeat_guard"]
        self.assertEqual((ev[0]["guard"], ev[0]["kind"]), ("idea", "thinking"))
        self.assertIn("the cache is stale", ev[0]["repeated"])         # the thinking that was taken back
        self.assertIn("took the thinking back", ev[0]["action"])
        self.assertIn(IDEA_NOTE, "".join(thinking))
        self.assertEqual(len(e.calls), 2)
        # kept: the thinking up to the round's second copy; the cut is right after the sentence's full stop
        kept = ids_of("".join(SENTENCES) + ROUND)[:-1]
        second = e.calls[1]
        self.assertEqual(second[-len(kept) - len(ids_of(IDEA_NOTE)):-len(ids_of(IDEA_NOTE))], kept)
        self.assertIn("the thinking went over the same passages again", out.getvalue())

    def test_off_the_thinking_runs_as_before(self):
        tok = ByteTokenizer()
        e = IdeaEngine(tok)
        svc = Service(e, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.repeat_guard = False
        with contextlib.redirect_stdout(io.StringIO()):
            content = "".join(x.text for kind, x in svc.run(tok.encode("hi"), True, None, 8000, {}, threading.Event())
                              if kind == "event" and x.kind == "content")
        self.assertEqual(content.strip(), "stuck")
        self.assertEqual(len(e.calls), 1)


class Report(unittest.TestCase):
    """strata_repeat on the reply: what the guards caught, for the client to show and log."""

    def test_the_reply_says_what_was_repeated_and_what_was_done(self):
        tok = ByteTokenizer()
        svc = Service(LoopEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            body = {"model": svc.model, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 2000,
                    "reasoning_effort": "none"}
            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with contextlib.redirect_stdout(io.StringIO()), urllib.request.urlopen(req, timeout=30) as r:
                b = json.loads(r.read())
        finally:
            httpd.shutdown()
            httpd.server_close()
        rep = b["strata_repeat"]
        self.assertEqual(len(rep), 1)
        self.assertEqual((rep[0]["guard"], rep[0]["kind"]), ("exact", "answer"))
        self.assertEqual(rep[0]["repeated"], UNIT)
        self.assertNotIn(UNIT + UNIT, b["choices"][0]["message"]["content"])


class EngineGuard(unittest.TestCase):
    """The engine's own loop guard: its LOOP lines become strata_repeat entries with guard "engine"."""

    def test_the_line_reads(self):
        from serve.repeat_guard import parse_loop_line
        self.assertEqual(parse_loop_line("LOOP 40 rewind 3 12 9 0 5,6,7\n"),
                         {"at": 40, "act": "rewind", "period": 3, "span": 12, "back": 9, "semantic": False, "ids": [5, 6, 7]})
        self.assertEqual(parse_loop_line("LOOP 0 end 3 12 0 1 -")["ids"], [])
        for bad in ("LOOP 1 jump 3 12 0 0 1", "LOOP x rewind 3 12 0 0 1", "LOOP 1 rewind 3 12 0 0", "LOOPS 1 bar 1 1 1 0 1",
                    "LOOP 1 bar 1 1 1 0 1,x"):
            self.assertIsNone(parse_loop_line(bad), bad)

    def test_what_the_engine_caught_goes_to_the_reply(self):
        tok = ByteTokenizer()

        class GuardedEngine:
            """Writes an answer; halfway, its loop guard says it went back (as StrataEngine does on a LOOP line)."""
            max_context, info = CTX, {}

            def __init__(self):
                self.tok, self.loop_events = tok, []
                self.end = tok.encode(IM_END, parse_special=True)

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                self.loop_events = []
                for i, t in enumerate(ids_of("A plain answer that goes on.") + self.end):
                    if i == 10:
                        self.loop_events.append({"at": 10, "act": "rewind", "period": 4, "span": 16, "back": 7,
                                                 "semantic": False, "ids": ids_of("again")})
                    yield t

        svc = Service(GuardedEngine(), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        with contextlib.redirect_stdout(io.StringIO()):
            done = [x for kind, x in svc.run(tok.encode("hi"), False, None, 500, {}, threading.Event()) if kind == "done"][0]
        ev = done["repeat_guard"]
        self.assertEqual(len(ev), 1)
        self.assertEqual((ev[0]["guard"], ev[0]["kind"], ev[0]["repeated"], ev[0]["period"], ev[0]["semantic"]),
                         ("engine", "answer", "again", 4, False))
        self.assertIn("went back 7 tokens", ev[0]["action"])
