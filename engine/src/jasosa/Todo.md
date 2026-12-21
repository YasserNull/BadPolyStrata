# Jasosa: status and plan

## Done
- Spy core: .jssa records, .jstr traces, penalty neurons, calibrate, jasosa_tool.
- Wired into strata-poly on the output row: greedy, one token at a time, --tokens and --prompt. Off unless STRATA_JASOSA_RUN / STRATA_JASOSA_TRACE is set.
- Text in and out: GGUF tokenizer, --prompt, jasosa_tool show/mark --model.
- Automatic strength in `mark --alt` (bad3d522a): smallest S in [8,16] giving --margin (1.0) over the best other token; Sara step 98 → 10.38, fixes Sara.
- Regression set at engine/src/jasosa/regress/ (run.py, questions.tsv, both.jssa, expected/*.ids, meta.json). Full set passes at STRATA_GPU_EXPERTS=1600 (about 12 min, with the loop run).
- Loop guard (loop.cpp, STRATA_JASOSA_LOOP=24:4, off by default): raises </think> at sentence ends, keeps <|im_end|> below it, lowers a token only as a fallback. q4 and contrast now finish through </think> (answers 2 and 3); controls and fixers unchanged with it on.

- Fixing tools (each off unless asked for; the regression results are unchanged):
  - `strata-poly --resume-ids FILE --resume-at K [--resume-mode step|batch]`: go on from step K of an earlier run. `step` (default) repeats the saved run token for token (41 of 41 resumes, logit difference 0); `batch` is faster but gives other numbers (26 of 41 other text, logits off by up to 0.33).
  - `strata-poly --stop-after-answer`: stop after the answer's first paragraph. `regress/run.py --early` uses it; it is not the default because it saves little (10.8 min against 12) and cuts answers in later paragraphs.
  - `jasosa_tool find --trace T --model M --prompt TEXT --expect REGEX`: tries the second choice at each close call (smallest gaps first, 40 at most) by resuming, and says which fix the answer. About 19 s a step (most of it loading the model). On q1 at 1600 it found steps 35 and 125.
  - `STRATA_JASOSA_LOG=FILE.jsonl` and `jasosa_tool diff A B`: a line per step, and two logs side by side from the first different step.

## Notes: self-learning without training (Dec 18, NOTES.md)
- Built and pushed to origin/jasosa, all off unless a loaded record has a note:
  - .jssa version 2: action (penalty, note, both) and a note of up to 400 ASCII bytes; files with no note are still written as version 1, so regress/both.jssa is byte for byte the same.
  - notes.cpp: the injector. A note record that fires while the thinking is open writes its note as forced tokens at the next sentence end (STRATA_JASOSA_NOTES=3:64) or at once in place of the fired token (3:0); once per record per answer; spy and loop guard paused while it writes. strata-poly takes the forced pick; the step log marks forced tokens.
  - `jasosa_tool mark --note`, `info` shows notes; `find --judge CMD`; judges/code.py (python, c, cpp, any command).
  - `jasosa_tool learn`: run, judge, earliest passing trial, the model's own note, mark, validation rerun, add only if it passes; refuses a step a record of --out already fires at.
  - Tests: poly_jasosa_test (308 checks) and ctest jasosa_learn_toy (learn end to end on jasosa_toy_poly, a CPU stand-in for strata-poly).
- Not tested here (no GPU, no model): anything on the real model; the CUDA build of strata-poly's changes (checked only with a syntax pass); `mark --model` token counts on the real vocab.
- Next for notes:
  1. On the real model: a hand-written note on Sara/q1, 3:64 against 3:0; then learn on a small code task with judges/code.py.
  2. Absorb mode: let the model rewrite the note in its own words, roll back to before the note and keep its line (hybrid state cannot drop tokens).
  3. Middle-layer keys (shared with item 4 below): output-row keys fire on common words.

## Facts: a fact learned from a search (Dec 21, FACTS.md)
- Built (each its own commit, on jasosa): .jssa version 3 (where = prompt); Engine::set_row_tap and Qwen3.6's rows at
  every layer for a prompt's new tokens; PromptSpy and the hook (a fired fact's note goes in right after <think>);
  JASOSA capture= / layers=, JCAPTURE, JFACT, JFACTSCORE; jasosa_tool fact (plan_fact: the layer with the widest gap
  between the wordings and the quiet names, the threshold halfway); toy_poly's prompt rows and ctest jasosa_facts_toy;
  the server's /v1/jasosa/fact/capture and /fact/record.
- Tests: poly_jasosa_test 384 checks, ctest -R jasosa 4 of 4, serve.test_jasosa_api 33.
- Not tested here (no GPU, no model): the CUDA build (engine.cpp, qwen35.cpp and main.cpp were checked with clang
  -fsyntax-only on the Metal shim only); whether Qwen3.6's middle-layer rows at a subject's last token match across
  wordings and stay apart from other names; the cost of the tap and the host cosines on a long prompt.
- Next:
  1. On the real model (hurairah's /learn drives it): captures of a few subjects, the layers' numbers from
     jasosa_tool fact, then the record on new wordings and on quiet names.
  2. The cosines on the card instead of the host when the records grow (one copy of the rows per tapped layer now).
  3. The vector (FACTS.md, Limits): only after the note works.

## Where I stopped (read this first)
- Pushed: everything up to f20ceb086. Not pushed since: the commits below. The server is stopped.
- Local commits since then:
  - 3fc9f9d3d find skips steps whose picked or tried token is only white space or punctuation (--include-plain keeps them)
  - b69c8d828 Todo.md: the Sara step-22 record is not added
  - 9381fd8ee find --dry-run (candidates after the filter, no trials)
  - e399eaef8 strata-poly --trials FILE: many trials of one run in one process (save_state/load_state, observe-only loop check)
  - 03ecdf5a4 find uses that one process by default; --separate keeps one process per trial
  - e93635d0f find prints the whole answer of a fixed candidate
- Trial path, measured (Sara at 1500, GTX 1660 Ti):
  - state 65863680 bytes (62.8 MiB); save about 12 ms, load about 6 ms.
  - Exact check: all 20 candidates of Sara at 1500, each forced to the trace's own token. Every trial reproduced the trace token for token over its length (123 to 550 tokens; all 20 ended at a loop).
  - Old path (--separate) vs new on the first 3 candidates, cap 1500, full answer: same result (no closed thinking). Old 93 s, new 59 s.
  - A trial ends at an observed loop (24 tokens, 4 copies). Risk: a loop that would close its thinking later is cut. None of the 3 did in 1500 tokens.
- `find` reruns with the new path (plain filter on, 20 candidates, cap 1500, full answer):
  - Sara at 1500 (expected 4): 1 of 20 fixes it. Step 102, `is` -> `has` (gap 0.27). The whole answer is "3 + 1 = 4 sisters", ending "Answer: 4". 337 s in all (16.8 s a step). Before: 940 s, one fix at step 22 (`\n\n` -> `\n`), a different candidate list (the plain filter took steps 98, 235, 266 out and let 4, 102, 47, 371, 3, 195 in), cap 2500.
  - Tom at 1600 (expected 0): 0 of 20 fix it. 535 s in all (26.7 s a step). Before: 927 s, cap 2500.
  - The two timings are not a clean comparison: candidate lists and caps differ. Per step: about 17 to 27 s now, 47 s before.
- Proposal, NOT added to both.jssa or the regression set (needs your approval): a record at step 102 of T0_p1.jstr, bad `is` (369), alt `has` (682), strength auto. Before it is added: check its cosine against the control traces (q4, q5, q6, q7, contrast, omar54, yusuf), like the other records.
- The step-22 record stays out (decision above). Note: step 102 is a word swap, not a formatting one, so it is a different case.
- Tom stays as is: its mistake is conceptual (a reading of the question); a one-token swap does not fix it.
- Answer text from the trials ends with the literal <|im_end|> (the trial's last token decodes to it). Cosmetic, not fixed.
- `find` needs `--prompt` (the trace does not keep it). The trial path rejects --run and --loop; use --separate for those.
- Not done: the regression set does not use resume, trials or find; find sorts candidates by gap, so a fix with a bigger gap can be missed (q1's step 59, gap 1.5, was not in the 12 smallest).

## Known facts
- Repeatable greedy runs need a fixed STRATA_GPU_EXPERTS (1600 on a GTX 1660 Ti). The expert split itself changes answers.
- Setting any jasosa variable switches decoding off the MTP-window path. run.py sets a throwaway STRATA_JASOSA_TRACE in both runs so no-spy and spy take the same path.
- At 1500, Sara's mistake never happens (it loops), so its record can't fire (best cos 0.827). Khalid can fire on an already-right run; the answer stays right.
- The loop guard cannot fix a loop that starts from wrong reasoning (Tom, Sara at 1500): it only helps the model stop when it is right.
- Without the guard, with the first design (lower the continuing token at every sentence end, cap 3) q4 did not finish and contrast ended inside the thinking via <|im_end|>.

## Next
0. Approve or drop the step-102 record for Sara at 1500 (see Where I stopped). Then check its cosine against the controls before any change to both.jssa.
1. Endless loops that start from wrong reasoning: Tom, Sara at 1500 (the loop guard does not help them). Find the first wrong step and propose a record. Propose before code.
2. Run the regression set at another split (e.g. 1500) and save it as a second baseline set.
3. Records that hold across expert splits.
4. Middle layers, expert route as part of the key, --serve support.
5. Make jasosa work with the MTP path, or document that it disables MTP.

Rules: each change in its own commit; propose before writing code; keep the server stopped.
