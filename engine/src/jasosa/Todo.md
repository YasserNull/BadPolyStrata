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

## Where I stopped (read this first)
- All four tools are committed (resume, early stop, find with --from/--to, log+diff). Part 1-3 of the tools task are done. Nothing since the last push is pushed. The server is stopped.
- `find` on the open cases (full answer, 20 smallest gaps, steps before 700 / 450, --max-new 2500):
  - Tom at 1600 (expected 0): 0 of 20 fix it, 927 s (46 s a step). 14 of 20 loop without closing; the rest answer 1 or 3. The mistake is a reading of the question (three different brothers), not one close token.
  - Sara at 1500 (expected 4): 1 of 20 fixes it, 940 s. Step 22, `\n\n` -> `\n` (gap 0.01), then the model counts 6 people and answers. One run, possibly luck.
  - A whole 4096-token run takes about 160 s; find costs about 47 s a step (model load 10 s + replay of the K saved tokens one at a time + the rest of the answer).
- Decision (user): the Sara-1500 step-22 record is NOT added. A `\n\n` -> `\n` swap at gap 0.01 is a formatting perturbation; 1 of 20 is most likely chaos, not a fix, and a record on `\n\n` could fire at any paragraph break. `find` now leaves out steps whose picked or tried token is only white space or punctuation (`--include-plain` keeps them), so this kind of hit is not offered again.
- Tom stays as is: its mistake is conceptual (a reading of the question), a one-token swap does not fix it.
- Next: make find faster (design first, wait for approval): keep the model loaded, one decode pass along the trace, snapshot and restore the KV state at each candidate.
- `find` needs `--prompt` (the trace does not keep it) and uses `--stop-after-answer` unless `--full-answer`.
- Not done: the regression set does not use the resume, find or log tools; find sorts by gap, so a fix with a bigger gap can be missed (q1's step 59, gap 1.5, was not in the 12 smallest).

## Known facts
- Repeatable greedy runs need a fixed STRATA_GPU_EXPERTS (1600 on a GTX 1660 Ti). The expert split itself changes answers.
- Setting any jasosa variable switches decoding off the MTP-window path. run.py sets a throwaway STRATA_JASOSA_TRACE in both runs so no-spy and spy take the same path.
- At 1500, Sara's mistake never happens (it loops), so its record can't fire (best cos 0.827). Khalid can fire on an already-right run; the answer stays right.
- The loop guard cannot fix a loop that starts from wrong reasoning (Tom, Sara at 1500): it only helps the model stop when it is right.
- Without the guard, with the first design (lower the continuing token at every sentence end, cap 3) q4 did not finish and contrast ended inside the thinking via <|im_end|>.

## Next
0. Decide on the Sara-1500 step-22 record (dropped, see Where I stopped). Make find faster: keep the model loaded between trials; use the loop guard or a lower --max-new to cut looping trials.
1. Endless loops that start from wrong reasoning: Tom, Sara at 1500 (the loop guard does not help them). Find the first wrong step and propose a record. Propose before code.
2. Run the regression set at another split (e.g. 1500) and save it as a second baseline set.
3. Records that hold across expert splits.
4. Middle layers, expert route as part of the key, --serve support.
5. Make jasosa work with the MTP path, or document that it disables MTP.

Rules: each change in its own commit; propose before writing code; keep the server stopped.
