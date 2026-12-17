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

Status: this folder is the foundation only. The library, the file formats, the hook, the tool and the tests are here
and run without a GPU. The engine does not call the hook yet (see "What is next").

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
| `calibrate.hpp`, `calibrate.cpp` | Sets a record's threshold from paths that must and must not fire. |
| `hook.hpp`, `hook.cpp` | What the engine will hold: settings from the environment, one `Tap` for both modes. |
| `tool.cpp` | `jasosa_tool`: show a trace, mark a step, calibrate, list a file. |
| `jasosa_test.cpp` | Tests. No GPU and no model needed. |

## Turning it on

Nothing changes unless one of these is set (once the engine calls the hook, see "What is next"):

```
STRATA_JASOSA_RUN=FILE.jssa       runtime mode: load the fingerprints and fire the penalty neurons
STRATA_JASOSA_TRACE=FILE.jstr     training mode: record every token's path, written when the answer ends
STRATA_JASOSA_LAYERS=20,30,out    the layers the trace keeps (default: out, the output row)
```

Both can be set together, to check with the spy on whether a new record fixes the answer.

## The `.jssa` file (version 1)

Little-endian. A header, the records, and a CRC-32 of everything before it.

```
header:  "JSSA" | u16 version = 1 | u16 flags = 0 | u64 model_id | u32 n_embd | u32 n_vocab | u32 n_records
record:  i32 bad_token | i32 alt_token (-1: none) | f32 threshold | f32 strength | u16 n_keys | u16 n_route
  key:   u16 layer (0xFFFF: the output row) | u16 0 | f32 scale | i8[n_embd]
  route: u16 layer | u16 0 | i32 expert
trailer: u32 crc32
```

A file made for another model (another `model_id` or `n_embd`) is refused when it loads.

## What is next

The library is done and tested on the CPU. What is left is the engine calling `Hook`, which needs a CUDA build and a
real model to check, so it is not in this branch yet.

1. **Hold a hook.** strata-poly makes one with `Hook::make(settings_from_env(std::getenv), header)` after the model
   loads. When it is null, nothing below runs and the engine is as it was.
2. **The rows.** Qwen3.6 runs in `engine/src/poly/qwen35.cpp`. Qwen4 already copies a layer's normed row (`xn_`) to
   a device buffer for its DFlash2 drafter (`qwen4.cpp`, `tap_copy_rows`); Qwen3.6 needs the same copy for the layers
   `Hook::wants_layer` names, then one copy to the host after the token, then `Hook::on_hidden`. The output row is
   `xn_` after `output_rows()`. Routed experts come from `route()` on the host path and `route_card()` on the card.
   The copies go into the recorded launches, so a run with a hook records its own.
3. **The logits.** In `main.cpp` the token is picked from `engine.logits()` (the `pick` lambda, and the slots of
   `--serve`). With a hook, the engine keeps the logits on the host (no `eval_picks()`, no card picks), calls
   `on_logits` before `Sampler::pick` and `on_picked` after, and runs without guessed tokens at first, since a
   window's rows would each need their own path. `on_rewind` goes where the sequence is reset or cut back, and
   `finish` where an answer ends.
4. **Measure** the cost per token with a file of many records, and check the first records on a real mistake.

## Open choices

- The folder is `engine/src/jasosa`, as asked. The repo rules put PolyStrata code under `engine/src/poly/`; this folder only adds new files, so no Strata core file changes.
- The first key layer is the output row (what the model's head reads). Middle layers can be added per record.
- `alt_gain` is 0.5: the alternative is raised half as much as the bad token is lowered.
- A record with a route needs at least half of its experts on the current path (`min_route_overlap = 0.5`).
- `model_id` is an FNV-1a hash of the architecture name, layer count, width, vocabulary and file size.
