# CJD: code map, offline ceiling test and the flag-gated store

CJD was planned as a new guess source for `strata-poly`. It would remember what the model wrote on a topic, inside a
chat and across chats in a `.bin` file. It would offer those tokens as guesses, and the model would check every
guess, so the output stays the same. This file records what Phase 0 found and the offline test that decides whether
building it can pay off on the GTX 1660 Ti.

Checked on branch `dev` at `0c2d3b1f0` (clean tree, same as `origin/dev`), 13 Dec 2026.

## Where guesses come from today (Qwen3.6, `strata-poly --serve`)

- The decode loop is `Server::generate()` in `engine/src/poly/main.cpp` (about lines 967–1760).
- **In-chat lookup** (`repeats`, a `strata::spec::SuffixDrafter`):
  - It is rebuilt from the whole kept conversation (`kept.seq()`) at the start of every request, then fed every
    shown token.
  - It guesses what followed the last earlier match of 3 or more tokens (`--lookup 3`, the default).
  - It is asked at `main.cpp:1276`.
- **Suffix automaton** (`ContextSuffixAutomaton sam`, `STRATA_POLY_OMNI_TREE`, on by default): built from the same
  history. It adds the copy bursts and a second-best match.
- **Draft block / MTP:** off in this setup (`--no-draft`). The external MTP drafter measured slower here: 48 tok/s
  against 63 without, and 33.5 against 39.4 with `--follow` (see `GTX16_BENCHMARKS.md`).
- **The verify window and its cost policy** (`Guesses`, `guesses.hpp`) decide how wide a window pays. `engine.window()`
  checks it and `engine.keep()` keeps the accepted part.
- **Tree verify:** `Qwen35` does not override `tree_verify_active()`, so it returns `false`. Branching guesses on
  Qwen3.6 are therefore checked as a straight line only.
- **The user message boundary does not reach the engine.** The server sends `turn_at=POS` (`server.py`,
  `turn_key()`), which is the last turn token: where the assistant's turn starts, not where the user's message
  starts. A `user_at=` key computed the same way would be the clean fix if topic keys are ever needed.

So copying within one chat is already covered twice (lookup and SAM). The only new value CJD could add is memory
**across** chats: other conversations in the same server run, and the `.bin` file across restarts.

## Offline ceiling test

Before writing engine code, the test measured how many decode steps a cross-chat store could save at best.

### Setup

- **Data:** 25 local opencode agent sessions run with Qwen3.6-35B-A3B (UD-Q2_K_XL / UD-Q3_K_M), read-only from
  opencode's database.
  - 78,227 tokens written by the model: thinking, answers and tool calls.
  - The user messages and tool outputs serve as chat context.
- **Tokenizer:** the pack's own (`terminal/tools/strata_tokenizer.py`).
- **Replay:** greedy, of the model's own tokens. A window of W means 1 token plus W−1 guesses. Each step accepts the
  matching prefix plus one token.
- **In-chat lookup:** the same rule as `SuffixDrafter` (trigram index, 4 most recent places, extend back up to 32,
  minimum match 3).
- **Store:** built only from the **other** 24 sessions (leave one session out), so a session is never measured on
  its own text. It is asked only when the in-chat lookup offers nothing.
- **Upper bound:** the step count with the store against the count without it. This ignores that checking a wider
  window costs time, so the real gain is lower.
- Scripts: `bench-local/cjd/extract.py` and `sim.py` (not committed; the data is private chat history).

### Results

| Window | Store minimum match | Store offers | Store guesses right | Fewer steps (upper bound) |
| --- | --- | --- | --- | --- |
| 8 | 3 | 3,781 | 18.1% | 10.9% |
| 8 | 5 | 1,300 | 31.9% | 6.4% |
| 8 | 8 | 494 | 47.6% | 3.5% |
| 16 | 5 | 1,196 | 18.0% | 7.4% |

For comparison, the in-chat lookup was asked about 12,500 times, and 34% of its guessed tokens were right.

### What this means

- The best case saves 6–11% of steps before any cost is counted. Wider windows cost real time on this card: each
  extra token in a window can pull in experts that are not in VRAM, which is why MTP lost.
- The loose setting (minimum match 3) gets the most steps but is right only 18% of the time, so most of its window
  width is wasted.
- The strict setting is right more often but rarely has anything to offer.
- The real gain would be below the ~10% run-to-run noise documented in `GTX16_BENCHMARKS.md`, so it could not even
  be shown with A/B runs.
- Topic keys were not measured. Reasoning only: a store that matches the exact preceding tokens is already the most
  precise form of "what came next last time", and knowing only the topic is a weaker signal than that.

### Biases (all make the store look better than it would be)

- The simulated chat context leaves out the system prompt and the tool schemas. The real lookup sees them on every
  request, so the store got credit for text the engine already copies.
- Leave one out puts **later** sessions into the store too, which a real store would not have yet.
- The upper bound ignores the time a wider verify window costs.
- None of the 25 sessions is a subagent (opencode `parent_id`), so no session copies another; the numbers are the
  same with that check.

## Recommendation

Do not build Phases 2–5 (session memory, `.bin` store, branching) for this hardware and workload. The ceiling test
shows a real gain is unlikely to show above the ~10% noise. If it is built anyway, the smallest test is a store
queried behind a flag at `main.cpp:1276`, only when the in-chat lookup offers nothing, with a minimum match of 5,
measured with 5 alternating A/B pairs on a session that is not in the store.

What could change this:

- **Much more data of one repeated kind.** For example, hundreds of sessions of the same agent doing the same tasks,
  where tool calls and boilerplate repeat exactly.
- **A card where a wide verify window is nearly free**, because all experts fit in VRAM. Then even 18%-right guesses
  pay.

Rerun `sim.py` on a larger corpus before reopening this.

## The small flag-gated version (built, measured)

After the ceiling test, the smallest version was built anyway, to measure it on the card.

### What it is

- `--cjd-store FILE` (opt-in), `--cjd-min-match N` (default 5), `--cjd-readonly`. Code: `engine/src/poly/cjd_store.hpp`,
  wired into `Session::generate()` in `main.cpp`. Without the flag no store exists and the loop takes its old path.
- **Store:** the token ids of the model's kept replies, from earlier requests of the run and from FILE.
  - Indexed by trigrams, like the in-chat lookup, holding at most 1M tokens (the oldest half is dropped when full).
  - Asked only when the in-chat lookup has nothing to offer, and never with a draft block or Leviathan sampling.
  - The suffix automaton still wins when it has a longer match.
- **Policy:** its own `DraftPolicy` learns how often store guesses hold. The round costs are shared both ways
  (`observe_forced`), so neither policy prices window sizes from fewer rounds than before.
- **File:** `SCJD`, version 1, vocabulary size, token count, FNV-1a checksum, then the token ids.
  - A file with the wrong magic, version, vocabulary, size or checksum, or a truncated one, is refused with a
    message, and the store starts empty.
  - It is saved after each request through `FILE.tmp`, fsync and rename. It holds chat content (the model's replies
    as token ids), so it is only written where the user points the flag.
- **Not built:** topic keys from the user's message, and branching guesses.

### Tests

- `poly_cjd_store_test` (CTest) passes, also under ASan/UBSan. It covers:
  - proposals and the minimum match;
  - no match across a request boundary;
  - the size bound;
  - save/load round trip;
  - refusal of a wrong vocabulary, a flipped byte and a truncated file;
  - a missing file loading as empty.
- **In the engine,** a store file made for a vocabulary of 1 token was refused (`made for a vocabulary of 1 tokens,
  not 248320; starting empty`), and generation went on.
- **Exact output parity could not be tested.** Two runs of the same baseline with no store already write different
  tokens (300 greedy tokens after a 4K prompt diverged at byte 235 of the id list). In the parity run with the store,
  the store made no offer at all, so its different output was the engine's own run-to-run difference. The store only
  changes which guesses are checked. That every shown token is still the one the model picks comes from reading the
  code (unconfirmed static analysis), not from a test.
- **Free writing with store guesses in the window** (the real check path; `--follow` does not exercise it):
  - Case 0's and case 2's prompts were extended with 150 tokens of the reply, then 400 tokens were written freely.
  - The store's guesses were taken 14 and 16 times, and 28 of 43 and 15 of 34 of their tokens were right.
  - Both runs finished, and the text was clean C and Rust code.
- **Learning mode** (no `--cjd-readonly`), on a copy of the store, two runs back to back:
  - The store grew 29,962 → 30,263 → 30,390 tokens, and the second run loaded what the first saved.
  - Each save (a 120 KB file with fsync) took 66–101 ms after the reply, before the request's end is sent.

### A/B on the GTX 1660 Ti

- **Setup:**
  - 3 sessions held out: the three largest by tokens written, chosen before any run.
  - Store: the replies of the other 22 sessions (29,962 tokens), with `--cjd-readonly`.
  - Each case: the session's 4,000 tokens before a reply, then `--follow` of the next 600 tokens the model wrote. This
    is a replay of known text, not free writing.
  - 5 rounds of A (no store) and B (store) alternated, with the frozen expert profile. Config otherwise as in
    `GTX16_BENCHMARKS.md`.
- Script: `bench-local/t3.sh` (not committed).

| Case | A median (range) tok/s | B median (range) tok/s | B/A median over pairs | B faster | Store guesses right |
| --- | --- | --- | --- | --- | --- |
| 0 | 46.2 (38.8–52.4) | 46.8 (41.9–49.8) | 0.985 | 2 of 5 | 184 of 296 (62%) |
| 1 | 47.6 (45.8–57.3) | 44.9 (42.0–48.6) | 0.942 | 1 of 5 | no offers |
| 2 | 44.2 (39.9–46.6) | 46.5 (38.5–48.7) | 1.036 | 4 of 5 | 120 of 241 (50%) |
| All 15 pairs | | | 0.985 | 7 of 15 | |

- **No gain.** The pairs split 7 to 8, and the median ratio is 0.985.
- This is a replay of the model's own greedy text. With sampling at a temperature, fewer store guesses would hold.
- In case 1 the store never made an offer, so B ran exactly like A. Its pairs still came out 6% apart, which is the
  noise on this card.
- Case 2's +3.6% is inside that noise.
- In cases 0 and 2 the store added about 30–40 right tokens per 600, as the ceiling test predicted. That is too few
  to show above the noise.

## Status

The flag stays, opt-in and off by default. When off, the loop takes its old path. When on, read-only with a 30K-token
store, it measured no gain and no loss. Learning mode adds a 66–101 ms save after each reply at that size; that
cost was not measured at the 1M-token cap. It
should be measured again on a workload with much more exact repetition between chats, or on a card where wider verify
windows are cheap.
