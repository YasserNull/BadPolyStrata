# Jasosa facts: a new fact learned from a search, without training

Status: design. The build order at the end says what is built; Todo.md says what is next.

## The idea

A client such as hurairah sees the model answer a question with a web search because it did not know the answer.
A **fact record** keeps what the search taught it, so the next time the question comes the model answers without
searching. The weights never change. A fact record is a note record (NOTES.md) with two differences:

- **Where it listens.** A note record listens to the model's own steps while it writes (the output row). A fact
  record listens to the **prompt**: the residual row of a middle layer at the tokens of the request that are new to
  the engine. Its key is that row at the last token of the thing the fact is about (its *subject*).
- **When its note goes in.** As soon as the thinking is open: right after `<think>`, or at the first step when the
  prompt already opened it.

The note is the fact itself, one sentence the search found, framed as something the model learned before:

    Note to self (learned earlier from a search): <the fact>

## Why the subject's last token, at a middle layer

Published work on how a model recalls facts points there:

- Meng et al., *Locating and Editing Factual Associations in GPT* (arXiv 2202.05262): the computation that decides a
  fact runs in middle-layer feed-forward modules while the model reads the subject's tokens. (Their method, ROME,
  edits weights; this design takes only the location.)
- Geva et al., *Dissecting Recall of Factual Associations in Auto-Regressive Language Models* (arXiv 2304.14767):
  early MLPs enrich the subject's last token with its attributes; attention later reads them from there.
- Ferrando et al., *Do I Know This Entity?* (arXiv 2411.14257): models hold directions that say whether an entity is
  known; pushing an unknown one toward "known" makes the model invent attributes. So a record must bring content,
  not only push the model toward "I know this".
- Hartvigsen et al., *Aging with GRACE* (arXiv 2211.11031): a codebook of keys and values in a layer's latent space,
  no weight change, thousands of edits. A jasosa fact record is the same idea with a note as the value.

The output row of the first thinking step was the other choice. It is what jasosa has today, but it mostly says "a
question about something I do not know", which every unknown subject shares. None of this was measured on Qwen3.6
yet; the test plan below is how it will be.

## The record (`.jssa` version 3)

Version 3 adds one field after version 2's note: where the record listens.

```
v3, after the note:  u8 where (0 step, 1 prompt) | u8 0 | u16 0
```

- `where = 0` (step) is every record so far. A file with only step records is still written as version 1 or 2, byte
  for byte as before.
- `where = 1` (prompt) is a fact record. Rules: the note bit and no penalty bit (a penalty acts on a pick, and a
  prompt row has none), `bad_token = -1`, no route, every key at a middle layer (not `out`). Unlike a step record it
  may have **several keys at one layer**: one per wording of the question or spelling of the subject that it was
  calibrated with.
- Its score is the **best** cosine of any of its keys with any new prompt row at that key's layer (a step record
  takes the mean over its keys, one per layer: there the keys are one path; here they are alternatives).
- It fires when the score is above its threshold. Each record writes its note at most once an answer, and the notes
  count toward `max_notes` like any other.

## The engine: rows of the prompt

`Engine::set_row_tap(layers, fn)` (engine/src/poly) copies the residual row after each named layer, for every token a
prompt call reads, to the host, and calls `fn(layer, pos, row)`. Only Qwen3.6 (`qwen35.cpp`, at the end of
`layer_tail`) gives these rows for now. While a tap is set the calls are not recorded as graphs and the last token
does not take the whole-graph path; a split over several cards is refused. strata-poly sets the tap for the prompt
of a request whose hook has fact records or a capture, and takes it away before the first pick.

Tokens the engine already holds from an earlier request are not read again, so they give no row. The subject must be
in the part of the prompt that is new. In a chat that is the last message, which is where the question is. The
server checks it for a capture (below), and `JFACT` says how many rows a request's facts saw.

The cost: one copy of `n × n_embd` floats per tapped layer per prompt call, and on the host one cosine per new
token per fact key. 500 new tokens and 400 keys of 2048 values are about 0.4 G multiply-adds, a few tenths of a
second on one core. Not measured yet.

## Capture

`JASOSA capture=FILE.jstr layers=L1,L2,...` before a GEN writes the prompt's rows at those layers as a trace: one
step per new prompt token, its `picked` the prompt's own token at that position, its keys the rows. It goes with a
GEN of `max_new 1`; nothing about the answer is kept. After the answer strata-poly prints:

```
JCAPTURE STEPS FIRST FILE    STEPS new prompt tokens, from position FIRST, written to FILE
```

`jasosa_tool fact` builds a record from captures:

```
jasosa_tool fact --pos CAP.jstr:POS ... --neg CAP.jstr:POS ... --layers 12,16,20 --note TEXT --out F.jssa
```

- `--pos`: the subject's last token in each wording that must fire (the question as asked, other wordings, other
  spellings).
- `--neg`: the last token of names that must not fire: a well-known subject of the same kind (the template), names
  the model made up, a name close to the subject's.
- For each layer it scores every negative against every positive key and takes the layer with the widest gap
  between the lowest positive score (each positive against the others: leave one out) and the highest negative
  score. The threshold is halfway (calibrate()). No layer with a gap: the record is refused, and the report says
  each layer's numbers.
- The record holds the positive keys at that layer and the note.

## The server (terminal/serve/jasosa_api.py)

- `POST /v1/jasosa/fact/capture {messages, subject, layers}` runs the capture for a chat whose last message holds the
  subject, finds the subject's last token in it from the tokenizer's own pieces, and checks it is among the new rows.
  Returns `{"capture": id, "pos": POS, "token": TEXT, "layers": [...]}`. With no `layers` it takes eight spread over
  the model's second and third quarters (strata-poly's INFO line says `n_layer`), so a client needs to know nothing of
  the model.
- `POST /v1/jasosa/fact/record {pos: [{capture, pos}], neg: [...], layers, note}` runs `jasosa_tool fact` into a
  candidate file. Returns `{"candidate": id, "layer": L, "threshold": T, "report": [...]}`.
- The candidate is used, checked, saved and removed with the routes notes already have (`strata_jasosa.candidate`,
  `/v1/jasosa/check`, `/v1/jasosa/lessons/save`, `/v1/jasosa/lessons/<id>`).

## What hurairah does (its own design: `@learn` and `/learn`)

1. A turn used `search` or `research`, or the question ends with `@learn` and nothing after it.
2. The model (thinking off) reads the question, the answer and the results and gives the subject, its kind, other
   spellings, the fact in one English sentence, and whether the fact came from the results.
3. The same question again with no tools and no results: when the model already knew, nothing is learned.
4. The model picks a well-known subject of the same kind and writes the template question for it, other wordings of
   the question, and made-up names of the same kind. Nothing of this is written in hurairah's code or prompts.
5. Captures, then `fact/record`, then checks: the question and its wordings with the candidate (the fact must come
   back), the made-up names and the template (no change), the regression set (no change).
6. A review, then the fact is saved as `F1`, `F2`... beside the lessons.

## Limits

- The note is printable ASCII (check_note()), so the fact is written in English even when the subject's name is not.
- Wordings and spellings that were not calibrated are a guess until measured. A name written in another script is a
  different run of tokens; whether its middle-layer row is close is not known for this model.
- A namesake can fire the record. The near-name negative lowers the risk and does not remove it.
- A fact from a wrong search result is repeated with confidence. The client keeps the source and shows it.
- The captures run as requests of their own, so the conversation the engine holds is read again on the next turn of
  the chat (unless parking keeps it).
- **The vector (later).** A record that adds a vector to the residual at the subject (the row with the search result
  in the context minus the row without) is the second step, and only after the note works. In-context vectors (Liu
  et al., arXiv 2311.06668) shift latent states for tasks and style; that they carry a new fact is not shown. It also
  needs the key and the add in the same pass at the same token.

## Build order

1. This file.
2. `.jssa` version 3 and the step spy leaving prompt records alone.
3. `Engine::set_row_tap` and Qwen3.6's rows.
4. Prompt records in the hook: fire on the prompt's rows, notes right after `<think>`; strata-poly sets the tap.
5. `capture=` and `layers=` on the JASOSA line.
6. `jasosa_tool fact`.
7. toy_poly and ctest for facts and capture.
8. The server's two routes.
9. README and Todo.md.
