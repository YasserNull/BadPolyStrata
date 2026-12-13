# CJD: what was done and what came out

A short, plain summary. The full details, tables and code places are in [CJD_FINDINGS.md](CJD_FINDINGS.md).

Machine: GTX 1660 Ti 6 GB, Ryzen 5 5500, 16 GB RAM, Qwen3.6-35B-A3B UD-Q2_K_XL, branch `dev`, 13 Dec 2026.

## The idea

When the model writes, the engine can guess the next few tokens and let the model check them all in one step.
Every right guess saves a step. The engine already guesses by copying from the current chat: when the last few
tokens appeared earlier in the chat, it guesses what came after them there.

The CJD plan added a **memory across chats**. The model's earlier replies, from other chats and earlier runs, are
saved to a file. When the current chat has nothing to copy from, the memory offers what came next last time. The
model still checks every guess, so it can never write something it would not have written anyway.

## What was done

1. **Read the code.** Copying inside one chat is already done twice in the engine: by the lookup and by the suffix
   automaton. So the only new thing CJD could add is memory across chats. Qwen3.6 can only check guesses in a
   straight line, not as branches. The engine does not know where the user's message starts, so guessing by topic
   would need a server change.
2. **Estimated the best case offline.** 25 of your own Qwen3.6 agent sessions were replayed (78,227 tokens the model
   wrote). The memory for each session was built only from the other 24, so no session was tested on its own text.
   At best the memory saves **6–11%** of steps, before the cost of checking the guesses.
3. **Built the small version anyway**, behind a flag that is off by default:
   - `--cjd-store FILE` turns on the memory, kept in FILE. It learns from every reply.
   - `--cjd-min-match N` sets how many tokens must match before it guesses (default 5).
   - `--cjd-readonly` uses the file without changing it.
   - The file is checked when loaded (version, vocabulary, checksum). A bad file is refused, and the memory starts
     empty.
4. **Tested it.**
   - A unit test passes, also under the memory and undefined-behaviour checkers.
   - A bad file was refused in the real engine, and writing went on.
   - Free writing with memory guesses produced clean code.
   - The memory learned, saved and loaded again across runs. Each save takes about 66–101 ms after a reply.
5. **Measured speed on the card.** Three sessions were kept out of the memory. For each, the model replayed 600
   tokens it really wrote, 5 times with the memory and 5 times without, in turns.

## Results

| | Without memory | With memory | Memory faster |
| --- | --- | --- | --- |
| Session A | 46.2 tok/s | 46.8 tok/s | 2 of 5 |
| Session B (the memory never guessed) | 47.6 tok/s | 44.9 tok/s | 1 of 5 |
| Session C | 44.2 tok/s | 46.5 tok/s | 4 of 5 |
| All 15 pairs | | 0.985× | 7 of 15 |

- **No speed gain.** The memory's guesses were right 50–62% of the time and added about 25–40 right tokens per 600.
  But checking the guesses costs time on this card, because checking more tokens pulls in experts that are not in
  VRAM. So the gain disappears.
- **Session B shows the noise:** the memory did nothing there, and the runs still differed by about 6%. On this card
  a difference under about 10% cannot be told apart from noise.
- **Exact same output could not be checked.** Two runs without the memory already write different tokens, because
  the engine is not exactly repeatable run to run. By its design the memory only changes which guesses are checked.
  That comes from reading the code, not from a test.
- **Real chats would gain even less** if the server samples with a temperature, since fewer guesses would hold.

## What it means

- The feature is kept but **off by default**. Without the flag, nothing changes.
- It could pay off with much more exact repetition between chats (for example, an agent doing the same tasks
  hundreds of times), or on a card where all experts fit in VRAM, so that checking guesses is cheap.
- For this card, writing speed stays where it was: about 45–50 tok/s on agent work and 52–63 tok/s on short chats.

## Test it yourself

```
~/BadPolyStrata/bench-local/run-dev-q2-cjd.sh   # with the memory (starts from your 25 past sessions)
~/BadPolyStrata/bench-local/run-dev-q2.sh       # same settings, without it
```

Run one at a time. After each reply, the log `~/BadPolyStrata/bench-local/dev-q2-cjd.log` shows a line like
`cjd store: X of Y rounds offered took its guesses, A of B guessed tokens right`. Compare the `generated ... tok/s`
speed over several replies, not just one.

The memory file (`bench-local/cjd/my-store.bin`) holds the model's replies as token ids. It is chat content, and it
stays on your PC.
