"""The repeat guard: exact repeats inside one reply, caught before they reach the client, and undone.

Greedy picks give the same token for the same context, so a model that starts copying a stretch of its own reply
word for word tends to go on copying it.  The guard watches the reply's token ids before they reach the parser:

  - while nothing repeats, every token passes at once;
  - when the last PROBE tokens are the same as the PROBE tokens one period earlier (a period of at most MAX_PERIOD),
    it holds the tokens back: they are not parsed, not sent and not counted;
  - a held token that breaks the period releases them all, in order, as if they had never waited;
  - when the periodic stretch reaches max(3 periods, 3 * MIN_SPAN) tokens (three copies back to back, the first one
    included) it says rewind: the held tokens are dropped, the reply goes on from where the hold began, and the token
    that began the copy there is banned for that one pick (the engine's GEN ban_once).  So the client never sees the
    repeat, and the model writes something else from the same point.

After MAX_REWINDS rewinds in one reply the guard lets everything pass for the rest of it (a repeat the model comes
back to every time may be one it means), which is how the reply went before the guard.

The first PROBE tokens of the second copy pass before the hold starts: that is where the reply goes on from.
Nothing here knows any text: it compares token ids only.
"""
from __future__ import annotations

PASS, HOLD, REWIND = "pass", "hold", "rewind"

PROBE = 16          # tokens that must equal those one period earlier before the guard holds anything
MIN_SPAN = 48       # with short periods, the periodic stretch must still be 3 * MIN_SPAN tokens
MAX_PERIOD = 512    # longest repeated stretch looked for, in tokens
MAX_REWINDS = 3     # rewinds in one reply; after that the guard lets everything pass


class Released(tuple):
    """Tokens the guard has released at the end of a pass: they were fed to it already, so they go straight to the
    parser (and not through the batched fast path, which would feed them again)."""


class RepeatGuard:
    def __init__(self, probe: int = PROBE, min_span: int = MIN_SPAN, max_period: int = MAX_PERIOD,
                 max_rewinds: int = MAX_REWINDS):
        if probe < 2 or min_span < 1 or max_period < 1 or max_rewinds < 0:
            raise ValueError("repeat guard: bad settings")
        self.probe, self.min_span, self.max_period, self.max_rewinds = probe, min_span, max_period, max_rewinds
        self.ids: list[int] = []        # every token of the reply the guard has seen, held ones included
        self._last: dict[tuple, int] = {}   # a PROBE-gram -> the index of its last token, the latest time seen
        self.held: list[int] = []
        self.hold_at = -1               # index in ids of the first held token (-1: not holding)
        self.period = 0
        self.rewinds = 0
        self.ban = -1                   # after REWIND: the token to ban for the next pick
        self.off = False

    # ---- looking ----

    def _period_ending_here(self) -> int:
        """The period whose PROBE-gram ends at the last token, or 0 (also records the gram)."""
        n = len(self.ids)
        if n < self.probe:
            return 0
        g = tuple(self.ids[n - self.probe:])
        prev = self._last.get(g)
        self._last[g] = n - 1
        if prev is None:
            return 0
        p = (n - 1) - prev
        return p if 1 <= p <= self.max_period else 0

    def _needed(self, p: int) -> int:
        return max(3 * p, 3 * self.min_span)

    def _stretch(self) -> int:
        """The length of the periodic run ending at the last token, for the period being held."""
        p = self.period
        n = len(self.ids)
        # the run began PROBE + p tokens before the hold (the PROBE matched tokens and the copy they matched)
        return n - (self.hold_at - self.probe - p)

    # ---- the tokens ----

    def feed(self, t: int) -> str:
        """One token of the reply.  PASS: send it (and any released before it: take_released()); HOLD: keep it back;
        REWIND: drop what is held, go on from rewind_at() with self.ban banned once."""
        if self.off:
            return PASS
        if self.hold_at >= 0:
            p = self.period
            if t == self.ids[len(self.ids) - p]:
                self.ids.append(t)
                self.held.append(t)
                self._period_ending_here()
                if self._stretch() >= self._needed(p):
                    return self._rewind()
                return HOLD
            # the period broke: everything held goes out, then this token as any other
            self._release()
        self.ids.append(t)
        p = self._period_ending_here()
        if p:
            # this token completed PROBE tokens equal to those p back: from the next token on, hold
            self.hold_at = len(self.ids)
            self.period = p
        return PASS

    def _release(self):
        self._released = list(self.held)
        self.held = []
        self.hold_at = -1
        self.period = 0

    def take_released(self) -> list[int]:
        """The tokens released by the last feed() (to send before the token it was given), once."""
        out = getattr(self, "_released", [])
        self._released = []
        return out

    def _rewind(self) -> str:
        at = self.hold_at
        self.ban = self.ids[at]
        # what was caught, for the client's report (strata_repeat): one copy of the repeated stretch, the tokens held
        self.last_unit = self.ids[max(0, at - self.probe - self.period):at - self.probe]
        self.last_period, self.last_held = self.period, len(self.held)
        self.ids = self.ids[:at]
        self._last = {}
        for i in range(self.probe, len(self.ids) + 1):
            self._last[tuple(self.ids[i - self.probe:i])] = i - 1
        self.held = []
        self.hold_at = -1
        self.period = 0
        self.rewinds += 1
        if self.rewinds >= self.max_rewinds:
            self.off = True             # this was the last one: what comes after passes as it would without the guard
        return REWIND

    def end(self) -> list[int]:
        """The pass ended (the engine stopped) with tokens held: they go out after all."""
        held = list(self.held)
        self.held = []
        self.hold_at = -1
        self.period = 0
        return held

    def free_run(self, toks) -> int:
        """How many of `toks`, from the first, would pass without the guard starting to hold or holding (the batched
        fast path sends that many without the guard seeing them one by one; record them with passed()).  Changes
        nothing."""
        if self.off:
            return len(toks)
        if self.hold_at >= 0:
            return 0
        n = len(self.ids)
        tail = self.ids[max(0, n - self.probe + 1):]
        seen: dict[tuple, int] = {}     # grams first seen inside this run
        for k, t in enumerate(toks):
            tail = (tail + [t])[-self.probe:]
            if len(tail) == self.probe:
                g = tuple(tail)
                prev = seen.get(g, self._last.get(g))
                if prev is not None and 1 <= (n + k) - prev <= self.max_period:
                    return k        # this token would start a hold: it and the rest go one by one
                seen[g] = n + k
        return len(toks)

    def passed(self, toks):
        """Tokens that went out without feed() (the fast path): kept in the history."""
        for t in toks:
            self.ids.append(t)
            self._period_ending_here()

    def through(self, toks):
        """The tokens to parse and send, in order, for the tokens `toks` the engine gave: held ones are kept back,
        released ones come before the token that released them.  On a rewind it stops (self.rewound is True)."""
        self.rewound = False
        if isinstance(toks, Released):
            yield from toks
            return
        for t in toks:
            act = self.feed(t)
            if act == REWIND:
                self.rewound = True
                return
            if act == HOLD:
                continue
            yield from self.take_released()
            yield t


def rep_tail(gen, guard: RepeatGuard):
    """The engine's items for one pass, then the tokens the guard still holds when it ends (as Released).  Closing it
    closes the engine's generator (its STOP and drain), whose errors come through."""
    try:
        for item in gen:
            yield item
        tail = guard.end()
        if tail:
            yield Released(tail)
    finally:
        gen.close()


# ---- the same idea again in the thinking ----

IDEA_GRAM = 24          # tokens in a passage that counts as seen before
IDEA_WINDOW = 2000      # the recent thinking the share is taken over, in tokens
IDEA_SHARE = 0.25       # this share of it inside passages seen three times or more: going round in circles
IDEA_MIN = 600          # thinking tokens of this pass before a look
IDEA_EVERY = 128        # thinking tokens between two looks
IDEA_MAX = 2            # times one reply is taken back this way
IDEA_HISTORY = 30000    # how far back passages are counted

# The line the thinking goes on with after it is taken back.  It names no subject: it only says that this ground was
# covered and that the next step should differ.
IDEA_NOTE = "\n\n(I have already been over this. I will not go through it again; I will try a different approach.)\n\n"


class IdeaGuard:
    """Thinking that goes through the same passages again (the same 24 tokens three times or more, over a quarter of
    the last 2,000 thinking tokens).  check() gives where the latest round of it began to repeat (its first passage
    is kept once, the cut is at its next copy), moved back to a line or sentence end: the server takes the thinking
    back there and goes on with IDEA_NOTE."""

    def __init__(self, gram: int = IDEA_GRAM, window: int = IDEA_WINDOW, share: float = IDEA_SHARE,
                 least: int = IDEA_MIN, every: int = IDEA_EVERY, most: int = IDEA_MAX):
        self.gram, self.window, self.share, self.least, self.every, self.most = gram, window, share, least, every, most
        self.toks: list[int] = []       # this pass's thinking tokens
        self.at: list[int] = []         # each one's index in the pass's tokens
        self.since = 0
        self.cuts = 0

    def new_pass(self):
        self.toks, self.at, self.since = [], [], 0

    def add(self, t: int, index: int):
        self.toks.append(t)
        self.at.append(index)
        self.since += 1

    def due(self) -> bool:
        return self.cuts < self.most and self.since >= self.every and len(self.toks) >= self.least

    def check(self, boundary) -> int | None:
        """The index in the pass's tokens to take the thinking back to, or None.  `boundary(t)` is true for a token
        whose text holds a newline or ends a sentence."""
        self.since = 0
        toks = self.toks[-IDEA_HISTORY:]
        off = len(self.toks) - len(toks)
        g = self.gram
        if len(toks) < max(self.least, 2 * g):
            return None
        counts: dict[tuple, int] = {}
        grams = [tuple(toks[i:i + g]) for i in range(len(toks) - g + 1)]
        for x in grams:
            counts[x] = counts.get(x, 0) + 1
        start = max(0, len(toks) - self.window)
        covered = [False] * len(toks)
        for i in range(max(0, start - g + 1), len(grams)):
            if counts[grams[i]] >= 3:
                for j in range(i, i + g):
                    covered[j] = True
        recent = len(toks) - start
        if sum(covered[start:]) < self.share * recent:
            return None
        # the latest round: back from the end over covered tokens, across gaps shorter than a passage
        i = len(toks) - 1
        while i >= 0 and not covered[i]:
            i -= 1
        gap = 0
        first = i
        while i >= 0:
            if covered[i]:
                first, gap = i, 0
            else:
                gap += 1
                if gap >= g:
                    break
            i -= 1
        # the round's first passage was thought once before it went round: keep that copy, cut at the next one
        # (from the first line start inside it, when one comes within a passage: the cover can begin a little before
        # a line, on the end of the line before)
        for m in range(first, min(first + g, len(toks) - 1)):
            if boundary(toks[m]):
                first = m + 1
                break
        k = first
        if first < len(grams):
            head = grams[first]
            for j in range(first + 1, len(grams)):
                if grams[j] == head:
                    k = j
                    break
        # to the start of its line or sentence (the token after the last boundary before it)
        while k > 0 and not boundary(toks[k - 1]):
            k -= 1
        self.cuts += 1
        cut = self.at[off + k]
        keep = off + k
        self.toks, self.at = self.toks[:keep], self.at[:keep]
        return cut


REPORT_CHARS = 600      # how much of the repeated text a report carries


def repeat_event(tok, guard: str, kind: str, at: int, ids, action: str, **more) -> dict:
    """One entry of a reply's strata_repeat: which guard ("exact": the same tokens again, "idea": the same passages
    again in the thinking), where ("thinking", "answer", "tool call"), at which output token, the repeated text (one
    copy, cut to REPORT_CHARS), what the guard did, and the period and banned token for an exact repeat."""
    try:
        text = tok.decode(list(ids))
    except Exception:  # noqa: BLE001
        text = ""
    ev = {"guard": guard, "kind": kind, "at": int(at), "repeated": text[:REPORT_CHARS], "action": action}
    if len(text) > REPORT_CHARS:
        ev["repeated_chars"] = len(text)
    if "period" in more:
        ev["period"] = int(more["period"])
    if "ban" in more:
        ev["banned"] = int(more["ban"])
        try:
            ev["banned_text"] = tok.decode([int(more["ban"])])
        except Exception:  # noqa: BLE001
            pass
    return ev


# ---- the engine's own loop guard (engine/src/poly/loop_guard.hpp) ----

def parse_loop_line(line: str) -> dict | None:
    """`LOOP <at> <rewind|bar|end> <period> <span> <tokens back> <semantic 0|1> <ids,...|->` -> a dict, or None for a line
    that does not read."""
    f = line.split()
    if len(f) != 8 or f[0] != "LOOP" or f[2] not in ("rewind", "bar", "end"):
        return None
    try:
        at, period, span, back, sem = int(f[1]), int(f[3]), int(f[4]), int(f[5]), f[6] == "1"
        ids = [] if f[7] == "-" else [int(x) for x in f[7].split(",")]
    except ValueError:
        return None
    return {"at": at, "act": f[2], "period": period, "span": span, "back": back, "semantic": sem, "ids": ids}


ENGINE_ACTIONS = {
    "rewind": "went back {back} tokens, to before the loop, and barred the token that began it there",
    "bar": "barred the token that would go on with the loop, where it was",
    "end": "the loop held through the guard's budget: the answer ended",
}


def engine_event(tok, ev: dict, parser_state: str) -> dict:
    """A strata_repeat entry (guard "engine") for one LOOP line; `parser_state` says where the reply was when it came."""
    kind = ("thinking" if parser_state in ("reasoning", "rcall") else
            "answer" if parser_state == "content" else "tool call")
    out = repeat_event(tok, "engine", kind, ev["at"], ev["ids"], ENGINE_ACTIONS[ev["act"]].format(back=ev["back"]),
                       period=ev["period"])
    out["semantic"] = bool(ev["semantic"])     # found by the output rows (the same thing said in other words)
    return out
