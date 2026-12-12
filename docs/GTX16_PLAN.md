# GTX 16 speed plan: where the time goes and what to try next

For Qwen3.6-35B-A3B UD-Q2_K_XL on a GTX 1660 Ti 6 GB, Ryzen 5 5500, 16 GB DDR4. Goal: faster writing of a ~100-token
answer and faster reading of a ~1000-token prompt. The switches are in [GTX16_CHANGES.md](GTX16_CHANGES.md), the
measurements in [GTX16_BENCHMARKS.md](GTX16_BENCHMARKS.md).

Nothing on this page was measured on the card: the numbers marked "estimate" come from reading the code and from the
nsys profile in the benchmarks.

## Where a token's time goes (writing)

At about 58 tok/s a token takes about 17 ms:

- **Card kernels, about 10–11 ms.** Q5_K dense 2.7–3.0 ms, IQ2_XS experts 1.5–2.1, IQ3_XXS 1.2–1.3, Q6_K 1.2–1.4,
  Q4_K output head 1.1–1.3, the rest about 2.5. These read their weights at close to the card's memory speed.
- **CPU experts, 2.4–8 ms**, partly overlapped with the card. 8 threads do one expert in 56–60 µs.
- **Waits:** each token first waits for the expert uploads the last token asked for (up to 64 trades of ~1 MB), then
  each of the 40 MoE layers waits for the router's copy back to the host.

So even with every expert in VRAM and no waits, writing tops out near 90–95 tok/s on this card. Doubling it is not
possible without changing the answers (skipping experts, smaller quants) or guessing several tokens at once (MTP).

## Where a 1000-token prompt's time goes (reading)

One batch of 999 tokens (`--prompt-batch` 1024). Estimate, total about 1.5 s (about 650 tok/s):

- **Copying the experts that are not in VRAM to the card: about 0.3–0.4 s**, one layer at a time, with nothing
  overlapping it. 999 tokens is under `--stage-ahead` 1024, so the copy starts only after the layer has routed.
- Dense layers on the int8 kernel: about 0.37 s. Experts: about 0.6 s. GDN: about 0.11 s. Plumbing: about 60 ms.

The copies are the part that can still shrink without touching the math.

## Ranked plan

Cheap and safe first. "Same bits" means each kernel's output is unchanged.

| # | Change | Where | Expected gain | Quality risk | Effort | State |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | `--kv q8_0` instead of `--kv q4_0 --kv-resident 0` | config | More experts in VRAM: q4_0 with everything resident keeps both the q4 rows and q8 codes on the card (16.6 KB a token against 10.9 KB). Writing +2–6% (estimate) | none known; q8_0 is the more exact cache | config | try |
| 2 | `--vram-reserve-mib 256` | config | About 260 more experts in VRAM (+9%), writing +2–5% (estimate) | none; risk of running out of VRAM if the desktop grows | config | try |
| 3 | `STRATA_POLY_SWAP_NOWAIT=1` | `engine.cpp` `run()` | Removes the wait for last token's uploads, about 0.5–1 ms a token, writing +3–6% (estimate) | none for the kernels; greedy runs differ run to run | built | **built, opt-in** |
| 4 | `--stage-ring 1 --stage-ahead 256` | config | Expert copies overlap the multiplies during a prompt read, reading +15–30% (estimate) | none, same math | config | try; untested on GTX 16 |
| 5 | `--stage-next 1` with 4 | config | Next layer's copy overlaps this layer's work | none | config | try after 4 |
| 6 | `--expert-swaps 16` or `32` | config | Fewer uploads a token, shorter waits; the cache follows the answer more slowly | none | config | try |
| 7 | `STRATA_POLY_CPU_IQ8=1` | config | 8-token CPU kernels for prompts that put many tokens on one CPU expert | claims the same bits | config | try for prompts |
| 8 | MTP (`--draft-model` with Unsloth's MTP GGUF) | config | 0–20% on MoE in llama.cpp's tests; offloading often erases it | none (drafts are checked) | config | try last |
| 9 | Doorbell (`STRATA_POLY_BELL35=1`) plus early upload of the next layer's guessed experts | engine | Fewer round trips without losing the 88% hit rate | none | structural, needs the card to tune | not built |
| 10 | A CPU expert format cheaper to unpack (like ik_llama's IQ2_K/IQ3_K, 1.8–2.1x CPU writing there) | engine + requantize | CPU experts 1.5–2x faster | small, a new quant | large, needs the BF16 model | not built |
| 11 | Trim the prompt plumbing (row copies, readbacks) | engine | 3–4% of reading | none | needs a new kernel on every backend | not built |
| 12 | Sample on the card instead of copying 0.95 MB of logits | engine | 1–2% | none | medium | not built |
| — | Skipping experts (`--tail-skip`, SER) | config | 10–20% | worse thinking | — | not recommended |

Items 1, 2, 4, 5, 6, 7 are settings already in the engine. Item 3 is the one new engine change. Items 9–12 change the
engine's structure and need the card to test and tune.

## The prompt read again after every answer

A chat that goes on should read only the new message. The engine keeps the tokens it wrote in the cache (the cache
matches by token ids). When it reads thousands of tokens again, the start of the new prompt differs from what was
cached. The usual causes:

- The server drops the previous answer's thinking from the history it sends back (`preserve_thinking` is off by
  default in `terminal/serve/server.py`), so the prompt changes from the point where that thinking was.
- `--conversation-cache-mib` is 0 by default, so another request in between replaces the kept conversation.
- The app puts a date or time in the system prompt.
- The server encodes the reply's text again and gets other tokens than the model wrote; Qwen3.6's linear attention
  then goes back to the checkpoint before the reply. `"keep_reply_tokens": true` in the run config and
  `--reply-checkpoint-every N` (both on `dev`) are the fixes for this.

## How to measure on your PC

Rebuild:

```
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DCMAKE_CXX_FLAGS=-DSTRATA_I8M_DOT4_CUDA -DCMAKE_CUDA_FLAGS=-DSTRATA_I8M_DOT4_CUDA -DSTRATA_BUILD_POLY=ON
cmake --build build --target strata-poly
```

`terminal/tools/ab_engine.py` restarts the server for each arm, alternates the arms' order every round, and prints
medians. An arm is `NAME:KEY=VALUE,...`; `xargs` adds engine arguments separated by `;`, every other key goes in
the engine's environment. The `long` request is the prompt-reading test; `--long-words 700` makes it about 1000
tokens (the script prints the real count). Run from `terminal/`, with your run config:

```
cd terminal
# 3: no-wait swaps
python tools/ab_engine.py strata-qwen36.json A: B:STRATA_POLY_SWAP_NOWAIT=1 --rounds 4 --max-new 100 --long-words 700
# 1 and 2: more experts in VRAM
python tools/ab_engine.py strata-qwen36.json A: "B:xargs=--kv;q8_0" "C:xargs=--vram-reserve-mib;256" --rounds 4 --max-new 100 --long-words 700
# 4 and 5: overlapped expert copies during a prompt read
python tools/ab_engine.py strata-qwen36.json A: "B:xargs=--stage-ring;1;--stage-ahead;256" "C:xargs=--stage-ring;1;--stage-ahead;256;--stage-next;1" --rounds 4 --max-new 100 --long-words 700
# 6 and 7
python tools/ab_engine.py strata-qwen36.json A: "B:xargs=--expert-swaps;16" C:STRATA_POLY_CPU_IQ8=1 --rounds 4 --max-new 100 --long-words 700
```

Replace `strata-qwen36.json` with your config's name. Arguments added by `xargs` come after the config's own, and
the engine takes the last one, so `--kv q8_0` there replaces `--kv q4_0`. Keep the arms that win and stack them one
at a time.

## Sources

- ik_llama.cpp IQ2_K/IQ3_K formats, CPU writing 1.78–2.1x: https://github.com/ikawrakow/ik_llama.cpp/discussions/8
- ik_llama.cpp run-time repacking (`-rtr`): https://github.com/ikawrakow/ik_llama.cpp/discussions/164
- ik_llama.cpp offload threshold for prompt batches: https://github.com/ikawrakow/ik_llama.cpp/pull/520
- ik_llama.cpp smart expert reduction (skips experts, costs quality): https://github.com/ikawrakow/ik_llama.cpp/pull/239
- llama.cpp dynamic expert cache: https://github.com/ggml-org/llama.cpp/pull/26563 and https://github.com/ggml-org/llama.cpp/pull/29887
- llama.cpp MTP results: https://github.com/ggml-org/llama.cpp/pull/22673
- Unsloth Qwen3.6 MTP discussion: https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/discussions/18
- Larger prompt batches on offloaded MoE (317 to 1189 tok/s): https://lemmy.world/post/50066075
- KTransformers (expert deferral, CUDA graphs), SOSP 2025: https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/SOSP25-chen.pdf
- HybriMoE (CPU/GPU scheduling and caching): https://huggingface.co/papers/2504.05897
- Fiddler (CPU experts instead of copying weights): https://arxiv.org/html/2402.07033v3
- Expert prefetch: Mixtral offloading https://arxiv.org/html/2312.17238v1, HOBBIT https://arxiv.org/html/2411.01433v2,
  Fate https://arxiv.org/html/2502.12224v2, ProMoE https://arxiv.org/html/2410.22134v3, AdapMoE https://arxiv.org/html/2408.10284v1
- Expert trace study: https://arxiv.org/pdf/2608.07911
- APTO: https://arxiv.org/pdf/2611.01859
- Chat templates that change the prompt's start: https://huggingface.co/ansulev/Qwen3.5-Fixed-Chat-Templates
