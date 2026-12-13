# GTX 16 benchmarks

Every number here was measured on one PC:

- GPU: NVIDIA GTX 1660 Ti, 6 GB (Turing TU116, sm_75, no tensor cores), CUDA 12.6
- CPU: AMD Ryzen 5 5500 (6 cores, 12 threads, AVX2, no AVX-512), power-saving governor
- RAM: 16 GB DDR4, SATA SSD, Linux
- Model: Qwen3.6-35B-A3B UD-Q2_K_XL (experts: IQ2_XS gate/up, IQ3_XXS down in 36 layers, IQ4_XS in 4)
- Engine: `strata-poly`, built with `STRATA_I8M_DOT4_CUDA`

**Runs vary a lot.** The same engine wrote 52 to 83 tokens a second in back-to-back runs, because the share of
experts found in VRAM moves between about 78% and 91%. So binaries were compared in alternating runs (A, B, A, B,
...), and a gain smaller than about 10% is called noise here.

## Measured card peaks

| What | GTX 1660 Ti |
| --- | --- |
| fp32 FMA | 4.47 TFLOPS |
| int8 `__dp4a` | 18 TOPS |
| int8 `mma.sync` (emulated) | 1.8 TOPS |
| fp16 `mma.sync` (emulated) | 1.1 TFLOPS |
| PCIe host to card | 13.1–13.3 GB/s |
| RAM read, 8 CPU threads | 32–39 GB/s |

## Prompt reading (prefill)

| Change | Prompt | Before | After |
| --- | --- | --- | --- |
| fp32 BLAS (`STRATA_POLY_BLAS_F32=1`) | 15K tokens | 58 tok/s | 271 tok/s |
| dp4a int8 kernel (build flag) | 15K tokens | 271 tok/s | 491 tok/s |
| GDN scan 2 columns (`STRATA_GDN_COLS=2`) | 4K tokens | 774 ms in scans | 456 ms |
| int8 kernel half stages | 16K tokens | 502–517 tok/s | 576 tok/s |
| int8 kernel half stages | 4K tokens | 565–640 tok/s | 645–660 tok/s |
| int8 attention scores (`STRATA_POLY_ATTN_I8=1`) | 16K tokens | 535–540 tok/s | 645–655 tok/s |
| int8 attention scores and values (`=2`) | 16K tokens | 535–540 tok/s | 598–623 tok/s (worse than `=1`) |
| all of the above, real config | 30K real text | — | 435 tok/s |

Int8 kernel alone (microbenchmark, output compared byte for byte with the old kernel, identical):

| Shape | Before | After |
| --- | --- | --- |
| Q5_K 8192×2048×1024 | 7.9 ms | 4.4 ms |
| Q6_K | 2.5 ms | 2.1 ms |
| Q4_K | 1.33 ms | 1.04 ms |
| IQ2_XS, 32 rows | 2.9 ms | 1.9 ms |
| 256 IQ2_XS experts, skewed, 1024 tokens | 20.5 ms | 10.5 ms |
| attention scores, int8 vs cuBLAS fp32 | 3.4 TOPS | 7 TOPS |

## Writing (decode)

| Change | Test | Before | After |
| --- | --- | --- | --- |
| lane-slot kernels (`STRATA_POLY_LANE_SLOTS=1`) | 400 tokens, 3 pairs | 46.9 / 50.5 / 43.1 | 46.9 / 55.5 / 50.0 tok/s |
| pinned token table (`STRATA_POLY_EMBED_PIN=1`) | 600 tokens, 3 pairs | 48.1 / 38.9 / 39.7 | 54.8 / 58.0 / 60.0 tok/s |
| same, time spent on embedding, first 400 tokens | | 1.3–3.6 s, worst 148–742 ms | under 1.2 ms |
| all of the above, in the server (3-turn chat) | 400–1,800 tokens | 45–50 | 49–67 tok/s |

The pinned token table fixed the biggest problem: every new token read its embedding row from the model file, and on
a 16 GB PC the file cache had often dropped it, so the engine waited for the SSD (up to 742 ms) while the card sat
idle.

### Tried, within noise

| Change | What moved | tok/s |
| --- | --- | --- |
| `STRATA_IQ_SLOT_ILP=8` | IQ2_XS expert kernel 68 → 36 µs (8 experts); 2.14 → 1.51 ms a token in nsys | 5 pairs of 1000 tokens: no clear change |
| `STRATA_POLY_BELL35=1` | router wait 7–10 → 0.1 ms a token; experts from VRAM 88% → 78–83% | 4 pairs: 56/59, 52/48, 62/64, 61/62 |
| `--defer-rank 0` | CPU experts merged one layer later | 3 pairs: 46/53, 50/53, 53/52 |
| doorbell + defer | both of the above | 2 rounds: base 54 / 48, defer 52 / 51, both 54 / 53 |
| `--vram-pool` | same expert count (2,949 vs 2,951) | 3 pairs: 53/51, 66/63, 64/62 |

Quality of the doorbell and of defer: 8K prompt + 200 forced real tokens (`--follow`, `--top-probs 8`), top-1
agreement with the default 192–195 of 200, which is what two default runs give.

### Threads

| `--threads` | tok/s |
| --- | --- |
| 6 | 45.5 |
| 8 | 51.3 (best) |
| 11 | 49.3 |
| 11, pinned to cores | 35.4 |

### CPU experts

One expert of this model is about 1 MB. Single-thread time, from RAM:

| Kernel | Time a matrix | Per 256-weight block | Speed |
| --- | --- | --- | --- |
| IQ2_XS gate+up 1024×2048 | 144 µs | 17.6 ns | 4.2 GB/s |
| IQ3_XXS down 2048×512 | 101 µs | 24.6 ns | 4.0 GB/s |

The whole expert through the engine's `cpu_experts()`: 262 µs on 1 thread (3.8 GB/s), 56–60 µs on 8 threads
(17–18 GB/s), 52–58 µs on 12. The RAM can deliver 32–39 GB/s, so the CPU part is limited by unpacking the codebook,
not by memory.

## Prompt cache

3-turn chat on a 4,000-token document through the server: turns 2 and 3 reused 4,000 and 4,113 of their prompt tokens
(`cached_tokens` in the reply) and read only the new ~100.

## Where the time of one written token goes

From nsys with `--cuda-graph-trace=node` (needed, since decode runs in CUDA graphs), lane slots on, per token:

| Part | ms |
| --- | --- |
| Q5_K dense mat-vecs | 2.7–3.0 |
| IQ2_XS cached experts | 1.5–2.1 |
| IQ3_XXS cached experts | 1.2–1.3 |
| Q6_K mat-vecs | 1.2–1.4 |
| Q4_K output layer | 1.1–1.3 |
| other kernels | about 2.5 |
| CPU experts (10–20% of experts) | 2.4–8 (partly overlapped) |

At 70 tok/s a token has 14.3 ms. The card's own work is about 10–11 ms, so the CPU experts decide whether a run
reaches 70: the fastest run (83 tok/s) had 2.8 ms of CPU experts, the slow ones 6–8 ms.

## Round 2 (dev branch, 13 Dec 2026)

Same PC. Bench runs use a frozen copy of the expert profile (the engine rewrites the profile on exit, so runs that
share one file drift). Engine runs are not deterministic: a speed given as a range is from repeated runs.

### Writing speed

`--follow` on real text (free greedy writing from a short prompt falls into loops, and then the lookup guesses look
far better than they are).

| Case | tok/s |
| --- | --- |
| Short prompt, free writing | 52–63 |
| After a 4,000-token prompt (`--follow`) | 40–52 |
| After a 16,000-token prompt | 23–30 |
| `STRATA_POLY_SWAP_NOWAIT=1`, 4K follow, two runs | 46.6 / 44.2 against 47.4 / 39.5 off (noise) |
| `--kv q8_0` instead of `q4_0` | 44.7, 3,363 experts in VRAM (+77), hits 91.4% (noise) |
| MTP draft (`--draft-model mtp-Q4_K_M.gguf`), free | 48 against 63 without |
| MTP draft, `--follow` | 33.5 against 39.4 without |

MTP loses here: checking the drafts pulls in experts that are not in VRAM.

### Prompt speed

| Case | tok/s |
| --- | --- |
| 16K, `--prompt-batch 1024` (default) | 581–640 |
| 16K, `--prompt-batch 2048` | 609 |
| 16K, `--prompt-batch 4096` | 549–703 (one engine run each) |
| 13,905 tokens, `--prompt-batch 4096`, through the server | 686 |
| 16K, `STRATA_POLY_ATTN_I8=0` → `1` | 574 → 638 (+11%) |
| 16K, `--prompt-batch 8192` | fails to start (likely VRAM) |
| 4K, repeated runs | 411–680 |

The card runs at its 120 W limit (1845–1890 MHz, 99% busy) all through a long prompt, so prompt speed is set by the
kernels.

### Where a 16K prompt's GPU time goes

nsys, about 27 s of GPU work:

| Part | s |
| --- | --- |
| Q5_K dense, int8 kernel | 5.55 |
| IQ2_XS experts, int8 kernel | 5.2 |
| Attention PV (fp32 sgemm) | 3.74 |
| IQ3_XXS experts, int8 kernel | 2.5 |
| GDN | 2.2 |
| Attention scores (int8) | 1.8 |
| Q6_K dense, int8 kernel | 1.76 |
| Softmax | 0.84 |

About 16 GB goes host to device, mostly hidden behind the kernels.

### Int8 prompt kernel alone

A bench program (`bench-local/kb/kb.cu`, not committed) times the DOT4 kernel on engine-sized cases:

| Case | Time | TOPS |
| --- | --- | --- |
| Q5_K dense 8192×2048, 4,096 tokens | 17.3 ms | 7.9 |
| Q6_K dense 2048×4096, 4,096 tokens | 8.2 ms | 8.4 |
| IQ2_XS, 256 experts 1024×2048, 32K rows | 21.0 ms | 6.5 |
| IQ3_XXS, 256 experts 2048×512, 32K rows | 10.4 ms | 6.6 |

The card's dp4a peak is about 23 TOPS. Timing-only variants showed:
- Unpacking the 2–6-bit weights into shared memory takes 31–44% of the kernel time.
- The multiply alone runs at about 12.8 TOPS (55% of peak).
- Float math per sub-block costs up to 28% more (on Q6_K).

Tiles of 256 tokens (`NJ=16`) instead of 128 gave the same bits but ran slower: Q5_K 27.4 ms instead of 17.4, and
Q6_K 11.2 instead of 8.3. They are not kept.

### Prompt cache in a real agent session

A coding-agent session of 14K–30K tokens with the old settings (6 checkpoints): most turns re-read 20–850 tokens,
but some went back far, for example `25,262 tokens = 8,192 reused + 17,070 read` (35 s).

With `--prompt-cache 10 --reply-checkpoint-every 1024`, `keep_reply_tokens` and `preserve_thinking`, over 13
requests from 550 to 17,977 tokens, every follow-up re-read 13–185 tokens.
