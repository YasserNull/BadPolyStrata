# Jasosa notes: learning from its own mistakes, without training

Status: design. What is built so far is listed in "Build order" at the end; Todo.md says what is next.

## The idea

A penalty record changes one token's score when the model's path matches a known mistake. A **note record** fires the
same way, and instead (or as well) it puts a short sentence into the model's own thinking, for example:

    Note to self (from an earlier mistake): Sara is one of the sisters, so her brother has one more sister than she does.

The model reads it like any other line of its thinking and corrects itself. No weight changes, no training: the
"learning" is a file of records, each a fingerprint of the moment a mistake began plus the sentence that should have
been in mind at that moment.

The notes are written by the model itself. `jasosa_tool learn` runs a prompt, checks the answer with a judge (a regular
expression, or a command such as a compiler), finds the step where a different choice gives a passing answer, asks the
model to write one sentence about that moment, and makes the record. A person decides whether a record goes into a
shared file.

## Pieces and where they live

| Piece | File | State |
|---|---|---|
| Record format with an action and a note | fingerprint.hpp/.cpp (`.jssa` version 2) | step 1 |
| The note injector (when a note goes in, which tokens) | notes.hpp/.cpp | step 2 |
| strata-poly: forced picks for the note's tokens | poly/main.cpp, hook.hpp/.cpp | step 2 |
| Hand-written notes | `jasosa_tool mark --note TEXT` | step 2 |
| Judges for `find`: regex and command | judge.hpp/.cpp, `find --judge CMD` | step 3 |
| `jasosa_tool learn` | tool.cpp, learn.hpp/.cpp | step 4 |
| Absorb then roll back | (design only, below) | later |
| Middle-layer and expert-route keys | (format ready, engine wiring missing) | later |

## 1. The record format (`.jssa` version 2)

A record gets an **action**: `penalty` (1, what every record does today), `note` (2), or `both` (3). A record with
the note bit carries the note's **text**.

```
header:  "JSSA" | u16 version (1 or 2) | u16 flags = 0 | u64 model_id | u32 n_embd | u32 n_vocab | u32 n_records
record:  i32 bad_token | i32 alt_token | f32 threshold | f32 strength | u16 n_keys | u16 n_route
  key:   u16 layer | u16 0 | f32 scale | i8[n_embd]
  route: u16 layer | u16 0 | i32 expert
  v2 only, after the route:
         u8 action | u8 0 | u16 note_bytes | u8[note_bytes] (the note's text)
trailer: u32 crc32
```

Rules:

- **Old files load unchanged.** A version 1 file reads as records with action `penalty` and no note.
- **Old files stay byte for byte.** `encode` writes version 1 whenever every record is penalty-only, so re-saving
  `regress/both.jssa` (for example after `mark` appends a penalty record) gives the same bytes as before. Version 2 is
  written only when a file holds a note.
- The note is **text, not token ids**. The ids are made at load time from the model's own vocabulary, together with
  the fixed words around the note (below), so the tokens join as one piece of text would. The text must be printable
  ASCII plus newline (the tokenizer here reads ASCII only), 1 to 400 bytes, and must not contain `<|`, `<think>` or
  `</think>`, so a note can never write a special token.
- A record without the penalty bit may have `bad_token = -1` (no token named). With the penalty bit the old rules
  stand (a bad token inside the vocabulary, alt not equal to bad).
- A record with an action but no note text, or a note text without the note bit, is refused.

The note is data that the model wrote. The tool prints it before saving, the step log and stderr show every injected
note, and nothing ever runs it.

## 2. Keys: where a record fires

The key format already has a source per key: `Key.layer` is a layer number (a middle layer's normed row) or
`kOutputLayer` (the output row), and `Record.route` holds routed experts. The spy scores a record as the mean cosine
over its keys and needs every layer it names (`EngineGives` says what the engine copies). So "which hidden state a
record listens to" is already a field of the record, not code: a note record keyed at layer 20 and the output row needs
no new format, only the engine copying layer 20's row (README, "What is next", item 1).

Today strata-poly gives only the output row. The lesson from the dropped Sara-at-1500 record (Todo.md) holds for notes
too: an output-row key for a common word such as " is" fires in other contexts. Notes are softer than penalties (a
wrong note is a sentence the model can judge, not a forced token), and each note goes in at most once per answer, but
a note that fires on a control still changes that control's text. So:

- `learn` always scores a new record against the traces it is given (`--check T.jstr ...`) and says the best cosine
  on each, like `jasosa_tool score`.
- The regression set is the gate before a record is shared.
- Middle-layer keys stay the priority for the engine work; notes will use them with no format change.

## 3. Injection: how a note gets into the thinking

The injector (notes.cpp) is pure logic over token ids, so it is tested without a model.

1. **Fire.** At a step where a record with the note bit scores above its threshold, its note becomes *pending*, if
   - the thinking is open (the latest of `<think>` and `</think>` in the prompt and the answer so far is `<think>`),
   - this record has not injected yet in this answer (each record at most once),
   - fewer than `max_notes` notes went in (default 3), and
   - no other note is pending or being written.
   A record with only the note bit does not change the logits; with both bits the penalty acts at once as before.
2. **Wait for a sentence end.** The note goes in after the next token that ends a sentence (it contains a newline or
   its text ends in "."), the same test the loop guard uses, so the note does not cut a sentence in half. If no
   sentence ends within `wait` tokens (default 64), it goes in anyway. If `</think>` is picked first, the pending note
   is dropped (notes never go into the answer).
3. **Write it as forced picks.** The note's tokens are `prefix + text + suffix`, encoded together. Default prefix
   `"\nNote to self (from an earlier mistake): "`, suffix `"\n"`. strata-poly runs them through its normal decode
   path, one token at a time, with each pick forced to the next note token. While a note is being written the spy and
   the loop guard do not act and cannot start another note; the trace records each step as usual (the model's own
   logits, the forced token as `picked`).

Why forced picks and not one batch read of the note:

- **Runs repeat exactly.** `--resume-mode batch` gives other numbers than one token at a time (Todo.md: 26 of 41
  resumes differed). Forced picks go through the same path as every other token, so a run with a note is as
  repeatable as one without.
- **Everything downstream keeps working.** The note's tokens are in the printed ids, in the trace and in the step log
  (with `"forced":"note"`), so `--resume-ids`, `find`, `show` and `diff` see the real text the model saw. A resumed
  run finds the notes already in its ids and does not inject them again.
- The cost is one decode per note token (about 20 to 40 tokens per note), small next to an answer of 300 to 1500.

Settings (all off unless `STRATA_JASOSA_RUN` names a file with note records):

| Setting | Default | Meaning |
|---|---|---|
| `STRATA_JASOSA_NOTES=MAX:WAIT` | `3:64` | at most MAX notes per answer; inject after WAIT tokens if no sentence ends. WAIT `0`: inject at once, in place of the token the record fired on (the model never writes that token first). `0` turns injection off (penalties still act) |
| `STRATA_JASOSA_NOTE_PREFIX` | see above | the words before a note (ASCII) |
| `STRATA_JASOSA_NOTE_SUFFIX` | `\n` | the words after a note (ASCII); `\n` in the value means a newline |

stderr gets one line per note: the record, the step and score where it fired, the step where it went in, and its
text. `the spy acted on N of M tokens` still counts penalty fires; a second line counts notes.

## 4. Later: absorb, then roll back

A note stays in the context for the rest of the answer. For a short note that is fine. If notes pile up, or a note
should leave no trace in the text, the plan is:

1. Before the note goes in, save the engine state (`save_state`, 62.8 MiB, about 12 ms on the GTX 1660 Ti).
2. Inject the note, then let the model write until its next sentence end: its own line, written with the note in mind.
3. Load the saved state (about 6 ms) and feed only the model's own line, as forced picks.

The model goes on as if it had thought of that line by itself. Why not delete the note's tokens instead: attention
keys and values could be dropped, but Qwen3.6 is a hybrid model and its recurrent layers keep one running state that
already mixed the note in; there is no way to subtract it. Rolling back to the saved state and replaying the model's
own line is exact.

What it needs: the injector gets a third phase ("own line"), and the decode loop gets a save before the note and a
load plus replay after the own line. The trace and the printed ids then hold the own line and not the note, so a
resumed run cannot see that a note was there: the step log keeps a `"absorbed"` event with the note's record and text
for that. It is not built yet; it comes after the basic notes are measured on the real model.

## 5. Judges for `find` and `learn`

`find --expect REGEX` checks the answer's text. A judge (`judge.hpp`) generalizes it:

- `--expect REGEX`: as before.
- `--judge CMD`: a shell command. It gets the answer (the text after `</think>`) on stdin and in the file named by
  `JASOSA_ANSWER`. Exit 0 passes. Exit 1 fails, and what it printed (stdout and stderr, the first 4000 bytes) is kept
  as the judge's message, for example a compiler error. Any other exit status (127 for a missing program, a crash, a
  timeout of your own) is a broken judge: `find` reports it and counts the trial as not fixed, `learn` stops.
- Both given: both must pass.
- An empty answer (the thinking never closed) fails without running the command.

Code answers are long, so give `find` `--full-answer` with a code judge; otherwise the answer is cut after its first
paragraph.

`judges/code.py` is a ready judge for code tasks. It takes the first fenced code block of the answer (the one tagged
for the language, else the first untagged one), writes it to a temporary folder, builds and runs it with a timeout,
and with `--expect-output TEXT` compares what it prints:

    --judge "python3 -I engine/src/jasosa/judges/code.py --lang cpp --expect-output 55"
    --judge "python3 -I engine/src/jasosa/judges/code.py --ext rs -- rustc -o {dir}/a {file} && {dir}/a"

Its options go before `--`; after it comes any build or test command, with `{file}` and `{dir}` filled in.

A judge runs commands on the user's machine: it is given by the person who runs the tool, never taken from a model's
answer. `code.py` runs code the model wrote, with only a timeout around it, so use it on tasks whose code cannot harm
the machine, or in a container.

## 6. `jasosa_tool learn`

```
jasosa_tool learn --model M.gguf --prompt TEXT (--expect REGEX | --judge CMD) --out FILE.jssa
                  [--trace T.jstr] [--action note|both] [--note TEXT] [--threshold 0.9] [--gap 2.0] [--max-steps 40]
                  [--from N] [--to N] [--include-plain] [--full-answer] [--loop SPEC] [--max-new N]
                  [--trial-max-new N] [--note-max-new 120] [--check T.jstr]... [--no-validate] [--work DIR] [--bin strata-poly]
```

1. **Run.** Without `--trace`, run the prompt once with a trace (greedy, thinking on). Judge the answer. If it
   passes, there is nothing to learn: stop.
2. **Find the moment.** Run `find`'s trials (one process) with the judge. The record goes at the **earliest** step
   whose forced second choice gives a passing answer (the first place the reasoning could have gone right), not the
   one with the smallest gap.
3. **The model writes the note.** Run strata-poly again, thinking off, with a prompt that shows the task, the
   thinking up to that step, the word it wrote there and the word that led to a passing answer, the judge's message
   on the failed answer (for code: the compiler error), and asks for one sentence under 30 words to remember at that
   moment next time. The first line of the reply, cut to printable ASCII and 400 bytes, is the note. `--note TEXT`
   skips this step (a person's own note).
4. **Make the record** at that step of the trace: keys from the step, action `note` (or `both`: then the penalty and
   alternative are the step's picked token and the tried token, with the automatic strength), threshold as given.
5. **Validate.** Run the prompt again with only the new record (`STRATA_JASOSA_RUN`), and judge the answer. The record
   is written to `--out` only if the answer passes (`--no-validate` writes it anyway and says it was not checked).
6. **Check other paths.** With `--check T.jstr ...`, print the record's best cosine on each trace and the steps at or
   above its threshold.

How it runs (as built):

- Every run's files stay in `--work` (default: a new folder under the system temp dir): `run.jstr`, `trials.txt`,
  `trials.out`, `note_prompt.txt`, `note_reply.txt`, `candidate.jssa`, `validate.jstr`, `validate.jsonl` and each
  run's stderr. When something looks wrong, read them.
- Each strata-poly run gets only the `STRATA_JASOSA_*` settings learn gives it (`--loop` for the loop guard); the
  others are cleared, so a setting left in the shell cannot change the result. `STRATA_JASOSA_NOTES`,
  `_NOTE_PREFIX` and `_NOTE_SUFFIX` are passed on to the validation run, so it injects the way the real run will;
  `STRATA_JASOSA_NOTES=0` is refused.
- When a record of `--out` already fires at the step (its score is at or above its threshold), learn stops before it
  asks the model for a note: a second record there would only write a second note at the same moment. Use another
  `--out` to compare them.
- The note's text is cleaned: only what follows the last `</think>`, the first line with a letter, without a leading
  `- `, `Note:`, quotes or bold, special tokens and think tags removed, ASCII only, cut at a word under 400 bytes.
- When to inject: by default at the next sentence end after the record fires (`STRATA_JASOSA_NOTES=3:64`). With
  `3:0` the note goes in at once, in place of the token the record fired on, so the model reads it before it writes
  the word that went wrong. Which works better on the real model is one of the things to try first.
- Exit status 0 when a record was added (or the answer already passes), 1 when nothing was added, and an error when
  the judge breaks on the run's own answer.

`learn` never touches `regress/both.jssa` or the regression set. Adding a learned record to a shared file is the
person's step, after the regression set passes with it.

Where the model's own fixing comes in: the user's idea is that the model writes code, builds it, gets an error, fixes
it, and learns from that. In `learn` the judge is the build, the trials are the model's own fixes (the same prompt,
resumed from one step with another choice), and the judge's message (the error) is what the model reads when it writes
its note. A fix written in a separate conversation cannot be used directly: its thinking starts from another prompt,
so there is no step in the failed run that it can be keyed to.

## Risks and what guards against them

| Risk | Guard |
|---|---|
| A note fires on a question it does not belong to | at most once per record per answer; `--check` cosines; the regression set before sharing; middle-layer keys later |
| A note opens the answer early or ends the turn | its text cannot hold special tokens; it only goes in while the thinking is open; the loop guard and spy are paused only while it is written |
| Notes pile up | `max_notes` (3); absorb mode later |
| A note is wrong | it is text the model can weigh, not a forced token; `learn` keeps a record only if the validation run passes |
| The model writes something harmful or odd as a note | printed before saving; only ASCII; length capped; never run as a command |
| Old files or the default path change | version 1 written when there is no note; every new behaviour off unless a note record is loaded |

## Build order

1. Format version 2 with action and note text; version 1 files load and re-save unchanged. Tests.
2. The injector with tests over made-up token streams; Hook and strata-poly wiring (forced picks, seed from a resumed
   run, step log, stderr); `mark --note`; `info` and `show` print notes.
3. Judges: `find --judge`, `judges/code.py`.
4. `learn`.
5. Later: absorb then roll back; middle-layer keys in qwen35.cpp.

What cannot be checked here: anything on the real model (no GPU and no model in the build container). The CPU tests
check the format, the injector and the judges. `jasosa_toy_poly` (`toy_poly.cpp`, test builds only) takes
strata-poly's jasosa options and drives the real Hook over a tiny byte vocab with one close call, so `ctest -R
jasosa_learn_toy` runs `learn` end to end on a CPU. The strata-poly changes themselves are checked by compiling.
