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
- All four tools are committed (resume, early stop, find, log+diff); nothing since the last push is pushed. The server is stopped.
- Part 3 is still to do: run `jasosa_tool find` on Tom at 1600 (expected answer 0) and on Sara at STRATA_GPU_EXPERTS=1500 (expected 4), with `--prompt` of the question, a full 4096 trace of each (STRATA_JASOSA_TRACE, no spy) and `--expect` for the answer. Report which steps fix it, how long the search took against one whole run, and propose a record (step, bad, alt, strength) without adding it to both.jssa or the regression set until the user approves.
- `find` needs `--prompt` (the trace does not keep it) and uses `--stop-after-answer` unless `--full-answer`: if the expected answer is in a later paragraph, pass `--full-answer`.
- Not done: the regression set does not use the resume, find or log tools; a find step list sorted by gap may miss a fix with a bigger gap (q1's step 59 has gap 1.5 and was not in the 12 smallest).

## Known facts
- Repeatable greedy runs need a fixed STRATA_GPU_EXPERTS (1600 on a GTX 1660 Ti). The expert split itself changes answers.
- Setting any jasosa variable switches decoding off the MTP-window path. run.py sets a throwaway STRATA_JASOSA_TRACE in both runs so no-spy and spy take the same path.
- At 1500, Sara's mistake never happens (it loops), so its record can't fire (best cos 0.827). Khalid can fire on an already-right run; the answer stays right.
- The loop guard cannot fix a loop that starts from wrong reasoning (Tom, Sara at 1500): it only helps the model stop when it is right.
- Without the guard, with the first design (lower the continuing token at every sentence end, cap 3) q4 did not finish and contrast ended inside the thinking via <|im_end|>.

## Next
0. Part 3 above (Tom at 1600, Sara at 1500 with find).
1. Endless loops that start from wrong reasoning: Tom, Sara at 1500 (the loop guard does not help them). Find the first wrong step and propose a record. Propose before code.
2. Run the regression set at another split (e.g. 1500) and save it as a second baseline set.
3. Records that hold across expert splits.
4. Middle layers, expert route as part of the key, --serve support.
5. Make jasosa work with the MTP path, or document that it disables MTP.

Rules: each change in its own commit; propose before writing code; keep the server stopped.
