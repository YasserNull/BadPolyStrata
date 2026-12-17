# Jasosa: status and plan

## Done
- Spy core: .jssa records, .jstr traces, penalty neurons, calibrate, jasosa_tool.
- Wired into strata-poly on the output row: greedy, one token at a time, --tokens and --prompt. Off unless STRATA_JASOSA_RUN / STRATA_JASOSA_TRACE is set.
- Text in and out: GGUF tokenizer, --prompt, jasosa_tool show/mark --model.
- Automatic strength in `mark --alt` (bad3d522a): smallest S in [8,16] giving --margin (1.0) over the best other token; Sara step 98 → 10.38, fixes Sara.
- Regression set at engine/src/jasosa/regress/ (run.py, questions.tsv, both.jssa, expected/*.ids, meta.json). Full set passes at STRATA_GPU_EXPERTS=1600 (about 12 min, with the loop run).
- Loop guard (loop.cpp, STRATA_JASOSA_LOOP=24:4, off by default): raises </think> at sentence ends, keeps <|im_end|> below it, lowers a token only as a fallback. q4 and contrast now finish through </think> (answers 2 and 3); controls and fixers unchanged with it on.

## Known facts
- Repeatable greedy runs need a fixed STRATA_GPU_EXPERTS (1600 on a GTX 1660 Ti). The expert split itself changes answers.
- Setting any jasosa variable switches decoding off the MTP-window path. run.py sets a throwaway STRATA_JASOSA_TRACE in both runs so no-spy and spy take the same path.
- At 1500, Sara's mistake never happens (it loops), so its record can't fire (best cos 0.827). Khalid can fire on an already-right run; the answer stays right.
- The loop guard cannot fix a loop that starts from wrong reasoning (Tom, Sara at 1500): it only helps the model stop when it is right.
- Without the guard, with the first design (lower the continuing token at every sentence end, cap 3) q4 did not finish and contrast ended inside the thinking via <|im_end|>.

## Next
1. Endless loops that start from wrong reasoning: Tom, Sara at 1500 (the loop guard does not help them). Find the first wrong step and propose a record. Propose before code.
2. Run the regression set at another split (e.g. 1500) and save it as a second baseline set.
3. Records that hold across expert splits.
4. Middle layers, expert route as part of the key, --serve support.
5. Make jasosa work with the MTP path, or document that it disables MTP.

Rules: each change in its own commit; propose before writing code; keep the server stopped.
