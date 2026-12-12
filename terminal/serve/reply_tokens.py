"""Opt-in ("keep_reply_tokens": true): a chat's next prompt keeps the tokens the model wrote for its last reply.

The engine keeps every token it writes in its cache, so a follow-up that starts with the previous prompt and the
reply goes on from the reply's end and reads only its new turn.  But the server renders the follow-up from the
messages the client sends back, and encodes that text again.  Where the same text comes out as other tokens (the
model picked a split the tokenizer would not have made, or the template wrote the same bytes another way) the
prompt leaves the engine's tokens there, and a hybrid model (Qwen3.6's linear-attention layers) cannot step back
into its reply: it goes back to its checkpoint before the reply and reads all of it again.

This keeps, for the last few generations, the prompt that went to the engine and the tokens that came back.  When
a new prompt holds the same bytes as one of them for longer than it holds its tokens, the prompt is sent with the
engine's tokens up to there and its own tokens after.  The text the model reads stays byte for byte the text the
server rendered: the splice is made only where both token sequences end on the same byte, and only where every
special token (`<think>`, `<|im_end|>`) of the kept part sits at the same place and with the same id in both, so a
literal `</think>` the server encoded as text (#537) never turns into the control token.

Where a follow-up still leaves the last reply early, one log line says where and what each side holds there.  The
usual case is a template that leaves the reply's thinking out (Qwen3.6, Ornith, Tiel Coder): only
`"preserve_thinking": true` keeps it, because the thinking is in the engine's state and cannot be taken out of it.
"""
from __future__ import annotations

import threading
from collections import deque

KEEP = 8                 # generations remembered: one per parallel slot is enough, a few more cost nothing
SNIPPET_TOKENS = 8       # tokens of each side the log line shows


class ReplyTokens:
    def __init__(self, tok, log=print, keep: int = KEEP, think_open: str = "<think>"):
        self.tok = tok
        self.log = log
        self.think_open = think_open
        self.kept: deque[tuple[list[int], int]] = deque(maxlen=keep)   # (prompt + reply tokens, prompt length)
        self.lock = threading.Lock()
        types = getattr(tok, "token_types", None) or ()
        self._special = (lambda i: 0 <= i < len(types) and types[i] in (3, 4)) if types else (lambda i: False)

    # ---- what went to the engine and what came back
    def record(self, prompt: list[int], reply: list[int]) -> None:
        """One generation: the prompt sent and every token the engine wrote (its end-of-turn token included: the
        engine does not read that one, and the follow-up's own copy of it starts where the engine's tokens end)."""
        if not prompt or not reply:
            return
        seq = list(prompt) + [int(t) for t in reply]
        with self.lock:
            # a later pass of the same request (a budget wrap, a recovery) goes on from an earlier one: keep the longer
            self.kept = deque((k for k in self.kept if not _starts_with(seq, k[0])), maxlen=self.kept.maxlen)
            self.kept.append((seq, len(prompt)))

    # ---- the next prompt
    def splice(self, ids: list[int]) -> list[int]:
        """`ids` with the engine's own tokens wherever they spell the same bytes; `ids` itself when none do."""
        with self.lock:
            kept = list(self.kept)
        best, best_reach, best_info = ids, -1, None
        for seq, n_prompt in kept:
            k = _common(seq, ids)
            if k == len(seq):                       # the prompt already goes on from these tokens
                return ids
            out, reach = self._splice_one(seq, ids, k)
            if reach > best_reach:
                best, best_reach, best_info = out, reach, (seq, n_prompt, k)
        if best_info is None:
            return ids
        seq, n_prompt, k = best_info
        if best is not ids:
            self.log(f"[strata] keep_reply_tokens: the prompt spelled {best_reach - k} tokens of the last reply "
                     f"in other tokens; it is sent with the model's own, which the engine still holds", flush=True)
        if best_reach < len(seq) and k >= n_prompt - 8:     # a follow-up of this chat that leaves its reply early
            self._note_divergence(seq, n_prompt, best, best_reach)
        return best

    def _splice_one(self, seq: list[int], ids: list[int], k: int) -> tuple[list[int], int]:
        """(prompt, how far into seq it follows seq's tokens) for one kept generation that shares k tokens."""
        tb, special = self.tok.token_bytes, self._special
        want = sum(len(tb(t)) for t in seq[k:])       # the new prompt's bytes are needed only this far
        ends: dict[int, int] = {}                     # byte offset from k where a token of the new prompt ends -> index
        new_special: dict[int, int] = {}              # byte offset where a special token of the new prompt starts -> id
        buf = bytearray()
        for j in range(k, len(ids)):
            if len(buf) >= want:
                break
            t = ids[j]
            if special(t):
                new_special[len(buf)] = t
            buf += tb(t)
            ends[len(buf)] = j + 1
        view = bytes(buf)
        off, best_m, best_j = 0, 0, None
        for m, t in enumerate(seq[k:], 1):
            b = tb(t)
            if special(t):
                if new_special.get(off) != t:
                    break
            elif any(off <= o < off + len(b) for o in new_special):
                break                                 # the prompt has a control token where the kept one is text
            if not view.startswith(b, off):
                break
            off += len(b)
            j = ends.get(off)
            if j is not None:
                best_m, best_j = m, j
        if best_j is None:
            return ids, k
        return list(seq[:k + best_m]) + list(ids[best_j:]), k + best_m

    def _note_divergence(self, seq: list[int], n_prompt: int, ids: list[int], at: int) -> None:
        dec = self.tok.decode
        held = dec(seq[at:at + SNIPPET_TOKENS])
        new = dec(ids[at:at + SNIPPET_TOKENS])
        where = (f"{at - n_prompt} tokens into the last reply ({len(seq) - n_prompt} tokens)" if at >= n_prompt
                 else f"{n_prompt - at} tokens before the last reply")
        self.log(f"[strata] keep_reply_tokens: this prompt leaves what the engine holds {where}: the engine "
                 f"holds {held!r}, the prompt has {new!r}; it reads from its last checkpoint before there", flush=True)
        if held.lstrip().startswith(self.think_open) and not new.lstrip().startswith(self.think_open):
            self.log("[strata] keep_reply_tokens: the template left the reply's thinking out of this prompt; "
                     "\"preserve_thinking\": true in the model's config keeps it, and the follow-up then reads "
                     "only its new turn", flush=True)


def _common(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _starts_with(seq, prefix) -> bool:
    return len(seq) >= len(prefix) and seq[:len(prefix)] == prefix
