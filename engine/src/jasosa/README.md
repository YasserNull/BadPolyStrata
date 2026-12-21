# Jasosa: the penalty spy

Jasosa (جاسوسة العقاب, "the penalty spy") keeps a model from making a mistake it was caught making before.

A person watches the model answer. When the answer goes wrong, they mark the token where it started to go wrong.
Jasosa turns that token into its **path**: the hidden states the model had when it wrote the token, and the experts
it routed to. It saves the path in a file. When the model is later in the same place again, Jasosa sees the path,
lowers the wrong token and raises a better one. Everywhere else it does nothing.

It works on the path, not on the word. The same text can be right after one prompt and wrong after another:

- "Write C code" answered with `import "stdio.h"` is a mistake.
- "Write `import "stdio.h"`" answered with `import "stdio.h"` is right.

The token is the same. The hidden state is not, because it holds the prompt. So a fingerprint of the first case
must not fire in the second one. Calibration (below) checks that.

Status: the library, the file formats, the hook, the tool and the tests run without a GPU. strata-poly calls the
hook for the output row on a single prompt (`--tokens`) and per request in `--serve`, one token at a time. For fact
records ([FACTS.md](FACTS.md)) Qwen3.6 also hands over the prompt's rows at every middle layer. Middle layers at the
answer's steps and routed experts are not wired yet (see "What is next").

## Two modes

**Training mode** is heavy and runs while a person watches.

1. The engine runs a prompt with a `TraceRecorder` attached. For every token it records the path: the hidden state
   at chosen layers (int8), the routed experts per layer, the token it picked and the top alternatives.
2. The trace is saved to a `.jstr` file.
3. The person marks the step where the wrong reasoning started: `jasosa_tool show` lists the steps,
   `jasosa_tool mark` turns one step into a fingerprint record in a `.jssa` file.
4. Calibration sets the record's threshold from paths it must fire on and paths it must stay quiet on.
5. The model runs again with the spy on. If the final answer is right, the record stays. If not, the person marks
   again.

**Runtime mode** is light. The engine loads the `.jssa` file into a `Spy`. For each token:

- The spy compares the current path with the stored ones (cosine similarity of the hidden states, plus the expert
  route where the record has one).
- No match: the logits are not touched at all, bit for bit.
- Match: a penalty neuron fires. Its strength grows from 0 at the threshold to full at a perfect match. It lowers
  the bad token and raises the alternative (when the record has one).

## The penalty neuron

Each record is one neuron that sits beside the model:

```
s    = mean over the record's keys of cos(key, hidden state at that key's layer)
gate = 0                                   if s <= threshold
       (s - threshold) / (1 - threshold)   otherwise
logit[bad] -= strength * gate
logit[alt] += strength * gate * alt_gain
```

The key is the input weight, the threshold is the bias, and the bad and alternative tokens are the output weights.
This is the "fission neuron": a gated copy that only fires when the spy matches, so the model's own weights are not
changed.

## Many records

A trained file can hold many records. Comparing every record on every token gets slow, so the spy builds an index:
records are grouped by k-means on their first key, the spy compares the hidden state with each group's centre and
only checks the records in the closest groups (`probe`). With 256 records or fewer it checks them all.

Size: one key of 2048 values is about 2 KB in int8. 100,000 records with one key each are about 200 MB.

## Files

| File | What it is |
|---|---|
| `jasosa.hpp` | The types: `Key`, `Route`, `Record`, `Header`, and `Tap`, what the engine calls. |
| `key.hpp`, `key.cpp` | int8 keys: quantize a hidden state, cosine against a hidden state. |
| `fingerprint.hpp`, `fingerprint.cpp` | The `.jssa` fingerprint file: read and write, with checks. |
| `trace.hpp`, `trace.cpp` | Training mode: `TraceRecorder`, the `.jstr` trace file, and `mark()`. |
| `spy.hpp`, `spy.cpp` | Runtime mode: `Spy`, the index, and the penalty neurons. |
| `facts.hpp`, `facts.cpp` | Fact records: `PromptSpy` (scores on the prompt's rows) and `plan_fact()` (`jasosa_tool fact`). |
| `calibrate.hpp`, `calibrate.cpp` | Sets a record's threshold from paths that must and must not fire. |
| `hook.hpp`, `hook.cpp` | What the engine holds: settings from the environment, one `Tap` for both modes. |
| `loop.hpp`, `loop.cpp` | The loop guard. |
| `notes.hpp`, `notes.cpp` | Notes: the injector that writes a record's note into the thinking. |
| `judge.hpp`, `judge.cpp` | The judge: `--expect REGEX` and `--judge CMD`. |
| `learn.hpp`, `learn.cpp` | The pure parts of `jasosa_tool learn` (trial lines, the note prompt, cleaning the note). |
| `judges/code.py` | A judge for code answers: runs the answer's code block (python, c, cpp or any command). |
| `tool.cpp` | `jasosa_tool`: show, mark (`--note`), calibrate, info, find (`--judge`), score, diff, learn. |
| `toy_poly.cpp` | Test builds only: a CPU stand-in for strata-poly that drives the real Hook, for `ctest -R jasosa_learn_toy` and (with `--serve`, the JASOSA and GEN lines) `ctest -R jasosa_serve_toy`. |
| `NOTES.md` | The design of notes and `learn`. |
| `FACTS.md` | The design of fact records: a fact learned from a search, keyed at the subject in the prompt. |
| `jasosa_test.cpp` | Tests. No GPU and no model needed. |

## Turning it on

Nothing changes unless one of these is set:

```
STRATA_JASOSA_RUN=FILE.jssa       runtime mode: load the fingerprints and fire the penalty neurons
STRATA_JASOSA_RUN=A.jssa:B.jssa   several files of one model (';' on Windows): one set of records, file after file;
                                  stderr and the step log name each record by its file and number ("B.jssa #0")
STRATA_JASOSA_TRACE=FILE.jstr     training mode: record every token's path, written when the answer ends
STRATA_JASOSA_LAYERS=20,30,out    the layers the trace keeps (default: out, the output row)
STRATA_JASOSA_LOOP=24:4           the loop guard (below)
STRATA_JASOSA_LOG=FILE.jsonl      one line per token: the pick, the spy's acts, forced note tokens
STRATA_JASOSA_NOTES=3:64          notes: at most 3 an answer, written at the next sentence end (or after 64 tokens);
                                  3:0 writes the note at once; 0 turns notes off (default 3:64 when a note record loads)
STRATA_JASOSA_NOTE_PREFIX / _SUFFIX   the frame around a note (default "\nNote to self (from an earlier mistake): " and "\n")
```

Both can be set together, to check with the spy on whether a new record fixes the answer.

For greedy runs that repeat (a trace and a run of the same prompt must match), start strata-poly with `STRATA_GPU_EXPERTS=N`, an N the card holds (1800 for the 6.5 GB mini model on a 6 GB card): the number of experts the card holds otherwise depends on the free VRAM at that moment.

The regression set in `regress/` runs ten questions with and without `both.jssa` and checks the answers, N and the tokens: `python3 engine/src/jasosa/regress/run.py` (about 9 minutes on a GTX 1660 Ti at `--experts 1600`). Its saved baselines depend on the card, the build and the expert count (`meta.json` says which, and `run.py` prints both beside each other when they differ); after a build or a card change, run it once with `--save` to write them again.

## The loop guard (off by default)

`STRATA_JASOSA_LOOP=24:4` (span of N tokens : copies) arms the guard when the last 24 tokens of the thinking equal 3 earlier non-overlapping copies. Armed, it raises `</think>` to 1.0 above the top token at a sentence end where `</think>` is among the 8 likeliest tokens, keeps `<|im_end|>` below `</think>` so the turn cannot end inside the thinking, and only as a fallback (no such sentence end within 2 loop periods) lowers the token that continued the earlier copy, at most 3 times. Each trigger and act is printed to stderr. On the mini model at `STRATA_GPU_EXPERTS=1600`, q4 and the Omar 4 brothers / 3 sisters question, which loop to 4096 tokens without it, finish through `</think>` at 1318 and 1132 tokens with answers 2 and 3. It does not help a loop that starts from wrong reasoning (Tom, Sara at 1500).

## Notes: self-learning without training (off by default)

A record can carry a short note instead of, or beside, its penalty (action `note` or `both`). When it fires while the
thinking is open, the engine writes the note into the thinking as forced tokens through the normal decode path, so
the model reads it like its own text: "careful, there is something here". Each record writes at most once an answer;
the spy and the loop guard pause while a note is written. Weights never change. Nothing happens unless a loaded
record has a note.

- `jasosa_tool mark TRACE STEP --out F.jssa --note "TEXT" [--action note|both]`: a person's own note.
- `jasosa_tool find ... --judge CMD`: find's trials judged by a command (exit 0 pass, 1 fail with a message,
  anything else a broken judge), for example `python3 engine/src/jasosa/judges/code.py --lang python`.
- `jasosa_tool learn --model M --prompt TEXT (--expect RE | --judge CMD) --out F.jssa`: run, judge, find the earliest
  step whose second choice passes, ask the model for its own one-line note, mark it, rerun with only that record,
  and add it only if the answer now passes. Every run's files stay in `--work`.

The design, the limits and what is left are in [NOTES.md](NOTES.md).

## Facts: a fact learned from a search (off unless a fact record is loaded)

A **fact record** (`.jssa` version 3, `where` = prompt) listens to the prompt and not to the answer's steps: its keys
are the residual row of a middle layer at the last token of a subject (a person, a project), one key per wording it
was made from. When any key comes close to the row of a new prompt token, its note (the fact, from a search the
client ran) goes into the thinking right after `<think>`. The weights never change.

- `JASOSA capture=FILE.jstr layers=L,L` before a GEN of one token: the prompt's rows at those layers as a trace.
- `jasosa_tool fact --pos CAP.jstr:POS... --neg CAP.jstr:POS... --note TEXT --out F.jssa`: the layer that tells the
  wordings from the names that must stay quiet, and the record.
- `ctest -R jasosa_facts_toy`: the whole path on the toy.

The design, the limits and what is not measured yet are in [FACTS.md](FACTS.md).

## The `.jssa` file (versions 1 and 2)

Little-endian. A header, the records, and a CRC-32 of everything before it.

```
header:  "JSSA" | u16 version (1 or 2) | u16 flags = 0 | u64 model_id | u32 n_embd | u32 n_vocab | u32 n_records
record:  i32 bad_token | i32 alt_token (-1: none) | f32 threshold | f32 strength | u16 n_keys | u16 n_route
  key:   u16 layer (0xFFFF: the output row) | u16 0 | f32 scale | i8[n_embd]
  route: u16 layer | u16 0 | i32 expert
  v2:    u8 action (1 penalty, 2 note, 3 both) | u8 0 | u16 note_bytes | char[note_bytes]   (after the routes)
trailer: u32 crc32
```

Version 2 adds the action and the note. A file whose records are all plain penalties is still written as version 1,
byte for byte as before (`regress/both.jssa` does not change); version 1 files load as penalties.

A file made for another model (another `model_id` or `n_embd`) is refused when it loads.

## In the engine

With `STRATA_JASOSA_RUN` or `STRATA_JASOSA_TRACE` set, strata-poly:

- makes the hook after the model loads, with the model id from the loaded file, and refuses a `.jssa` file that
  needs more than the engine gives (a middle-layer key or a route);
- keeps a copy of the output row on the host after each token (`Engine::keep_out_row`), in the recorded launches
  and in the plain path;
- picks one token at a time with no guessed tokens and no card picks: `before_pick` (the output row, then the
  logits), the sampler, then `on_picked`;
- writes the trace when the answer ends and prints how many tokens the spy acted on;
- refuses `--serve` and `--check-batch` (with `--serve`, use the JASOSA line below).

Without them, the engine runs as before: no row copy, no new launches, the same decode loop.

### Per request, in `--serve` (serve.hpp)

A server asks for the spy, notes and a trace for one request with a line before its GEN:

```
JASOSA run=L1.jssa run=L4.jssa notes=3:0 trace=/tmp/r.jstr log=/tmp/r.jsonl
  -> JASOSA ok records=2 notes=on trace=yes        (or ERR JASOSA: why)
GEN ...
  -> T ... T ...
  -> JNOTE 57 0 L4.jssa      a note went in at answer step 57: record 0 of L4.jssa (the path as sent)
  -> JSPY 1 212              the spy acted on 1 of 212 tokens
  -> JTRACE 212 /tmp/r.jstr  the trace was written
  -> JCAPTURE 14 30 /tmp/c.jstr   with capture=: 14 new prompt tokens from position 30 (FACTS.md)
  -> JFACT 120 0             with fact records: the prompt rows they saw, and the rows the engine could not copy
  -> JFACTSCORE 0 0.8123 F1.jssa   each fact record's best score on the prompt
  -> DONE ...
```

strata-poly's INFO line says `jasosa=1 jasosa_model=0x...`: it takes JASOSA lines, and records must carry that
model id (the one `jasosa_tool info` prints). The files are checked when the line comes (they must be of the loaded
model). The line holds for the next GEN
only; it is refused for BGEN, while batch slots write, with `prefill=1` and with a temperature above 0. That answer
runs a token at a time as above, and the row copy stops when it ends. Paths must not hold white space.

`follow=ID,ID,...` with `trace=` (or `log=`) traces an answer written before: the ids are taken in place of the
picks, one at a time through the same path, so the trace holds the model's own logits and output rows at each of
them, as if the run were made with `STRATA_JASOSA_TRACE` on. The answer is those ids and no more (GEN's max_new
becomes their count). It does not go with `run=`. This is how a server finds the step of a past reply without
having traced it when it was written.

`ctest -R jasosa_serve_toy` checks these lines on the CPU with `toy_poly --serve` in place of strata-poly: a record
that changes the toy's answer for one GEN only, the JNOTE/JSPY/JTRACE lines, two files as one set, a missing file,
and a `follow=` replay that gives back the same ids with one trace step each. strata-poly's own JASOSA path is
checked only on a GPU.

### From the server (terminal/serve/jasosa_api.py)

The server drives these lines for a client such as hurairah's `/learn`. Every route needs the API key, and the
POST and DELETE ones come from the server's own page or a program, not another site.

| Route | What it does |
|---|---|
| `"strata_jasosa": {...}` on `/v1/chat/completions` | load saved lessons (`"all"` or ids), a candidate, `notes`, `trace`; the last chunk says which notes went in at which step |
| `POST /v1/jasosa/trace` | replay a past reply (`follow=`) and give each step's text, part (think or answer) and offset |
| `POST /v1/jasosa/record` | `jasosa_tool mark --note` at a step of that trace, into a candidate file |
| `POST /v1/jasosa/check` | the regression set and the client's prompts, with the candidate: which answers changed (an event stream) |
| `POST /v1/jasosa/lessons/save` | keep a candidate as a lesson |
| `POST /v1/jasosa/fact/capture` | the prompt's rows at chosen layers (none: the middle of the model), and where the subject's last token is (FACTS.md) |
| `POST /v1/jasosa/fact/record` | `jasosa_tool fact` from captures, into a candidate (null when no layer works) |
| `GET /v1/jasosa/lessons`, `DELETE /v1/jasosa/lessons/<id>` | list and remove the lessons of the loaded model |

Files go in `$STRATA_JASOSA_DIR` (else the cache folder's `jasosa/`, else `<config>.jasosa`, else `~/.strata/jasosa`),
per the model id of strata-poly's INFO line, so a lesson never loads on another model. `jasosa_tool` is looked for
beside strata-poly, then `$STRATA_JASOSA_TOOL`, then PATH. A lesson reply runs greedy, a token at a time and not in a
batch slot. `python -m unittest serve.test_jasosa_api` (from `terminal/`) checks the routes with a mock engine; the
record routes also use `jasosa_tool` and the toy's trace from `ctest -R jasosa`.

## Build and a first test (GTX 1660 Ti, sm_75)

```
cmake -S engine -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DCMAKE_CXX_FLAGS=-DSTRATA_I8M_DOT4_CUDA -DCMAKE_CUDA_FLAGS=-DSTRATA_I8M_DOT4_CUDA -DSTRATA_BUILD_POLY=ON
cmake --build build-cuda --target strata-poly jasosa_tool
```

`STRATA_ENABLE_CUDA=ON` is needed: strata-poly is only defined in a CUDA or HIP build. Use a new folder
(`build-cuda`): a folder already set up for the CPU build keeps CUDA off. Add `-G Ninja` if Ninja is installed.

1. Record a trace of an answer that goes wrong (greedy, so it repeats):
   `STRATA_JASOSA_TRACE=t.jstr ./build-cuda/strata-poly --model M.gguf --tokens ID,ID,... --max-new 64`
2. Find the step where it went wrong: `./build-cuda/jasosa_tool show t.jstr`
3. Mark it: `./build-cuda/jasosa_tool mark t.jstr STEP --out fix.jssa --no-route` (add `--alt ID` to pick the better token)
4. Run the same prompt with the spy on and a new trace:
   `STRATA_JASOSA_RUN=fix.jssa STRATA_JASOSA_TRACE=t2.jstr ./build-cuda/strata-poly --model M.gguf --tokens ID,ID,... --max-new 64`
   The run prints "the spy acted on N of M tokens"; `jasosa_tool show t2.jstr` shows the token at that step changed.
5. Run a prompt where the same token is right and check the spy stays quiet (N is 0).

## What is next

1. **Middle layers.** Qwen3.6 runs in `engine/src/poly/qwen35.cpp`. Qwen4 already copies a layer's normed row
   (`xn_`) to a device buffer for its DFlash2 drafter (`qwen4.cpp`, `tap_copy_rows`); Qwen3.6 needs the same copy for
   the layers `Hook::wants_layer` names, one copy to the host after the token, then `Hook::on_hidden`, and
   `EngineGives` in `main.cpp` lists those layers.
2. **Routes.** Routed experts come from `route()` on the host path and `route_card()` on the card; with them,
   `EngineGives::routes` becomes true and records keep their route.
3. **Guessed tokens and `--serve`.** A window's rows each need their own path, and each slot its own hook.
4. **Measure** the cost per token with a file of many records, and check the first records on a real mistake.

## Open choices

- The folder is `engine/src/jasosa`, as asked. The repo rules put PolyStrata code under `engine/src/poly/`; this folder only adds new files, so no Strata core file changes.
- The first key layer is the output row (what the model's head reads). Middle layers can be added per record.
- `alt_gain` is 0.5: the alternative is raised half as much as the bad token is lowered.
- A record with a route needs at least half of its experts on the current path (`min_route_overlap = 0.5`).
- `model_id` is an FNV-1a hash of the architecture name, layer count, width, vocabulary and file size.
