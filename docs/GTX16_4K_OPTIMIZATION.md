# GTX 16: 4K-context decode optimization log

The goal: sustained writing speed after a 4K prompt, for Qwen3.6-35B-A3B UD-Q2_K_XL on a GTX 1660 Ti 6 GB, Ryzen 5 5500
(6 cores / 12 threads), 16 GB DDR4, SATA SSD, CUDA 12.6, branch `dev`. Targets: 70 tok/s minimum, 80 primary, 100
stretch.

Measured results and estimates are kept apart. Each experiment says which.

## Benchmark

- **Command:** `bench-local/eng.sh` runs `strata-poly` with the user's Q2 settings:
  - env: `ROUTE_TAIL_SKIP=0`, `IO_PREFETCH=0`, `BLAS_F32=1`, `GDN_COLS=2`, `ATTN_I8=1`, `LANE_SLOTS=1`, `EMBED_PIN=1`;
  - args: `--kv q4_0 --kv-resident 0 --tail-skip 0 --no-draft`, 8 CPU threads (the default).
- **Workload:** a 4,000-token prompt (`p4k.txt`, repository docs text), then 600 tokens with `--follow f600.txt`. Each
  run is a fresh process, and the expert profile is a frozen copy reset before every run.
- **Measure:** the engine's `generated 600 tokens X tok/s`, which is decode only: tokens after the first over decode
  time.
- **Noise:** the PC is used normally during the runs. A browser took about 2 cores during most of them, which the
  per-thread scheduler numbers below show did not starve the engine.

## Baseline (measured)

4 runs of the unchanged `dev` build (`c85a0b9e5`):

| Run | Decode tok/s | VRAM hits | CPU experts ms/token | Router wait ms/token |
| --- | --- | --- | --- | --- |
| 1 | 28.8 | 88.4% | 2.8 | 2.3 |
| 2 | 40.2 | 88.6% | 1.5 | 2.3 |
| 3 | 40.6 | 88.6% | 1.4 | 2.3 |
| 4 | 50.4 | 88.4% | 0.8 | 2.3 |

The VRAM hit rate is the same in every run, but the CPU expert time varies 3.5 times. That pointed away from the
expert cache and toward the CPU side.

## Where a token's time goes (measured, nsys, one baseline run at 34.7 tok/s)

- **Per token:** 28.7 ms of wall time; the card is busy for 14–15 ms of it (50% with whole-graph tracing).
- **Launches:** decode runs about 123 small CUDA graphs plus about 324 loose kernels per token, not one graph.
- **Idle gaps:** 13.6 ms per token, and 11.6 ms of that sits in gaps longer than 0.5 ms. Gaps of 3 ms or more add up to
  6.3 s of the 16 s decode (40%).
- **During those gaps:**
  - All 8 CPU expert workers sleep on futexes.
  - The main thread is on the CPU and in no traced system call.
  - No thread waits for a CPU (`/proc/<tid>/schedstat` run-queue wait: 0.00–0.02 s per thread over the run). So the
    browser was not the cause.

## E1: CPU experts read from the SSD (measured, fixed)

### Finding

- **The stall site:** a diagnostic slow log (`STRATA_POLY_SLOWLOG=MS`, below) showed that the long gaps are single
  `cpu_experts()` calls taking 20–150 ms, often for one expert. A normal call takes 0.05–0.5 ms.
- **The cause:** each thread had about 200 major page faults during the run. **18% of the CPU expert uses (3,421 of
  18,645) read their weights from the memory-mapped model file**, not from the pinned RAM copy. `build_mirror()` drops
  the file's expert pages after copying them, so each such read went to the SATA SSD.
- **Two holes let experts go without a RAM copy:**
  1. **Spare slots per size class.** The pinned copy keeps spare slots per slot size ("trade class"), sized
     `1 + kSwapTrades × (class's share of VRAM experts)`. A class's spares last only while it has as many experts in
     VRAM as at load (each expert that leaves takes a spare, each that arrives gives one back). This model has three
     classes:

     | Class | Slot | Experts in RAM | Spares |
     | --- | --- | --- | --- |
     | 0 (most layers) | 1.02 MB | 6,877 | 59 |
     | 1 (layer 1, IQ3_XXS gate/up + IQ4_XS down) | 1.38 MB | 214 | **1** |
     | 2 (layers 34, 38, 39, IQ4_XS down) | 1.17 MB | 550 | **5** |

     Classes 1 and 2 ran dry within the first answer. After that, every one of their experts that left VRAM was read
     from the SSD by the CPU. The slow calls were in exactly these layers.
  2. **The swap in flight.** A trade (`dispatch_pair()`) takes the outgoing expert's VRAM slot at once. Its RAM copy
     only appears when the upload lands, a few ms later, so a CPU call in between read it from the file. The engine
     already copies it back at once when a second card holds experts (`card_far_`), but not on one card.

### Change

Both are opt-in for the A/B:

- **`STRATA_POLY_MIRROR_SPARES_MIB=N`** gives up to N MiB more spare slots at load, covering whole classes, the class
  with the fewest VRAM experts first. With 512 it covers class 1 (43 spares) and class 2 (233 spares), about 310 MB
  more pinned RAM. Class 0 does not fit and keeps its 59.
- **`STRATA_POLY_TRADE_KEEP_NOW=1`** takes the `card_far_` branch on one card. The outgoing expert is copied
  from VRAM into its spare on the main stream at once, and the mirror points at it right away. Every CPU call waits for
  a router event queued after that copy, so the CPU reads it complete.
- **`STRATA_POLY_SLOWLOG=MS`** (diagnostic) logs `moe()` and `cpu_experts()` calls longer than MS ms with their parts.
  It also logs how many CPU expert uses read from the file, the classes at load, and the first time a class has no
  spare.

The weights a CPU expert reads are the same bytes either way: the copy comes from VRAM, which came from the file. So
the results do not change, only where they are read from.

### Result (single runs, with the slow log on)

| | File reads / CPU expert uses | Calls over 20 ms | CPU experts ms/token | Decode tok/s |
| --- | --- | --- | --- | --- |
| Baseline | 3,421 / 18,645 | 55 | 1.4 | 40.6 |
| Spares only (512 MiB) | 32 / 17,466 | 18 | 0.5 | 49.2 |
| Spares + keep-now | **0 / 17,712** | 1 (layer 0, once) | 0.3 | 51.7 |

The A/B with 5 alternating pairs is below.

### A/B (measured, 4 alternating pairs; the fifth was stopped)

A = `dev` as it was, B = `STRATA_POLY_MIRROR_SPARES_MIB=512 STRATA_POLY_TRADE_KEEP_NOW=1`, same build, slow log off.

| Pair | A tok/s | B tok/s | A CPU experts ms/token | B CPU experts ms/token |
| --- | --- | --- | --- | --- |
| 1 | 37.8 | 54.1 | 1.4 | 0.3 |
| 2 | 37.8 | 53.9 | 1.3 | 0.3 |
| 3 | 38.9 | 54.2 | 1.2 | 0.3 |
| 4 | 36.2 | 62.5 | 1.5 | 0.3 |

- B was faster in all 4 pairs. Median A 37.8, median B 54.2 tok/s: **+43%**.
- The VRAM hit rate is about the same (89.0–89.3% against 89.6–89.7%), so the gain is the SSD stalls gone, not more
  experts in VRAM.

Decision: **keep** (still opt-in; making it the default is the next step).

## Load time: the SSD reads the old model file slowly (measured, fixed without code)

- **Before:** load took 101–112 s. Reads ran at 100–150 MB/s for the whole load (`vmstat`). The VRAM experts (3.2 GB,
  14 → 53 s) and the pinned copy of the rest (7.7 GB, 53 → 103 s) are both limited by the disk.
- **The cause is the disk, not the access pattern.** Direct reads of the model file ran 117–357 MB/s depending on the
  offset, with no difference between 256 KB and 4 MB blocks. A fresh 1.6 GB copy of a slow region read at 399 MB/s,
  against 121 MB/s for the same bytes in the old file. The drive is a budget SATA SSD (`WALRAM`), and old data on such
  drives reads slowly.
- **Fix:** rewrite the file once (`cp`, `cmp`, then `mv`). The copy took 493 s and the check 230 s, on a disk 95% full.
- **After:** direct reads at the 3 offsets measured before went 117 → 345 MB/s and 155 → 341 MB/s. The next load
  took 35.0 s, **but that was with much of the file still in the page cache from the copy.**
- **Correction, cold:** with the file's cache dropped first (`posix_fadvise(DONTNEED)`), the load takes **80.8 s**.
  Read per GB of the file with direct I/O, after the rewrite: 337, 338, 123, 163, 223, 318, 182, 185, 255, 120, 151
  MB/s. The file is in 104 extents, and 4 or 8 reads in flight give the same 118–126 MB/s in a slow GB. Parts of the
  drive are slow whatever was written there. The rewrite helped some regions; it did not make the file fast.

## Load: Linux read-ahead for the VRAM experts (measured, opt-in, small gain)

- `read_ahead()`, which `fill_expert_cache()` calls on the next layer's experts while a layer goes to the card, did
  nothing on Linux: the uploads paged the file in by faults. The VRAM step read 3.2 GB in 33 s cold (97 MB/s).
- **`STRATA_POLY_READ_AHEAD=1`** gives Linux the Windows version's reads: 8 MiB `pread()`s on 2 threads.
- Cold loads (file cache dropped), timestamps from launch:

  | | Dense done | VRAM experts done | Ready | Pinned copy |
  | --- | --- | --- | --- | --- |
  | Off | 8.3 s | 41.1 s | 80.8 s | 39.8 s |
  | On, run 1 | 8.2 s | 50.4 s | 73.9 s | 23.3 s |
  | On, run 2 | 8.2 s | 50.2 s | 73.7 s | 23.2 s |

- The spans merge across gaps of 1 MiB or less, and the experts are about 1 MB each, so the read-ahead reads nearly
  every layer whole. The VRAM step then reads the whole file (`vmstat`: 12.4 GB read during the load, at 120–290
  MB/s). The pinned copy finds most of it in the page cache. The net gain is about 7 s (9%).
- **Floor:** the file is 11.3 GB, and this drive reads it at about 200 MB/s on average, so a cold load cannot go
  much under 55–60 s from this disk, whatever the engine does.

## E2: swap stalls (measured, no code: run without swap)

- **Finding:** with the E1 fix on, nsys (graph trace) gave 20.9 ms a token: the card busy 15.0 ms (71.8%), and 4.0
  ms a token in gaps of 3 ms or more. In the longest gaps (130–740 ms) no thread made a CUDA call, and the main
  thread was in no traced system call. `vmstat` during a run: swap-out up to 26 MB/s while the pinned copy was made,
  swap-in up to 8 MB/s during decode. With 16 GB of RAM, about 8 GB pinned and a desktop, Linux swaps out parts of
  the engine's other memory, and the main thread waits on them.
- **Change:** run the engine in a scope with no swap: `systemd-run --user --scope -p MemorySwapMax=0 …`. Linux then
  reclaims other memory first. No engine change.
- **A/B** (4 alternating pairs, both with E1 on, B without swap):

  | Pair | A tok/s | B tok/s |
  | --- | --- | --- |
  | 1 | 63.2 | 63.2 |
  | 2 | 58.5 | 63.0 |
  | 3 | 62.8 | 63.2 |
  | 4 | 62.9 | 63.0 |

  B was equal or faster in every pair and had no slow run. The median gain is small (62.8 → 63.1); the point is a
  steady speed. Decision: **keep** (in the run script).
- Both sides ran near 63 tok/s here, against 54 in E1's A/B, likely with less else running on the PC. At 63 tok/s a
  token is 15.9 ms, and the card is busy about 15 ms of it: **the GPU is the limit now.**

## Where the GPU time goes now (measured)

- Kernel shares per token (nsys node trace, baseline run): dense Q5_K 23.7%, staged experts 13.4%, dense Q6_K 10.7%,
  output head Q4_K 9.4%, `gemv_pair` 7.7%, VRAM experts IQ3 7.6%, attention values 3.6%, GDN state 2.8%.
- Expert copies to the card: 3.0 ms a token (36 copies), the guesses uploaded ahead and the swaps.
- **The card's read bandwidth**, measured with a plain read kernel: 258–269 GB/s (spec 288). The dense matrix-vector
  kernels reach 175–199 GB/s at one token, about 72% of it. That headroom is the main way left to 70 tok/s.

## E3: existing switches screened (measured)

2 alternating pairs each, both sides with E1 and without swap.

| Switch | A tok/s | B tok/s | Result |
| --- | --- | --- | --- |
| `STRATA_POLY_CARD_FAR=1` (the card copies every missing expert) | 61.6, 54.5 | 50.2, 50.7 | **Rejected.** VRAM hits 100% but the copies cost more than the CPU's work |
| `STRATA_POLY_AHEAD=0` (no guessed uploads) | 62.1, (45.0) | 62.1, 64.1 | Unclear: the 45.0 run overlapped an engine build. More pairs below |

## E4: 4 rows a block for the output head (measured, opt-in)

- **`STRATA_POLY_MMVQ_ROWS4=1`** runs Q4_K, Q5_K and Q6_K matrices of 65536 rows or more (the 248,320-row output
  head) with the kernel's existing 4-rows-a-block variant. Each row's sum is made in the same order, so the results
  are the same bits. It can be changed live (`/v1/env`).
- **Kernel test** (random weights, real launchers, 200 runs each): all 16 shapes bit-identical with the switch off
  and on.

  | Shape | Off | On |
  | --- | --- | --- |
  | Q4_K 248320 × 2048 (head) | 1570 µs (182 GB/s) | **1245 µs (230 GB/s)** |
  | Q5_K 8192 × 2048 | 59.8 µs | 58.6 µs |
  | Q6_K 2048 × 4096 | 35.8 µs | 45.6 µs (slower) |
  | Q4_K 2048 × 2048 | 16.1 µs | 18.3 µs (slower) |

  So the switch only applies to tall matrices. The expected gain is 0.33 ms a token, about 2%.

### E4 A/B (measured, 4 alternating pairs, both sides with E1 and no swap)

| Pair | A tok/s | B (`MMVQ_ROWS4=1`) tok/s |
| --- | --- | --- |
| 1 | 63.1 | 63.2 |
| 2 | 62.4 | 58.8 |
| 3 | 62.4 | 63.0 |
| 4 | 54.1 | 62.9 |

B won 3 of 4; median 62.4 → 63.0 (+1%), inside the noise of single slow runs on either side. The kernel test's
0.33 ms a token (2%) is the better number. Decision: **keep, opt-in** (bit-identical, so safe).

## E3 continued: `STRATA_POLY_AHEAD=0` (measured, 2 more pairs)

| Pair | A tok/s | B tok/s | B VRAM hits |
| --- | --- | --- | --- |
| 1 (earlier) | 62.1 | 62.1 | 80.0% |
| 2 (earlier, A overlapped a build) | (45.0) | 64.1 | 80.1% |
| 3 | 62.4 | 63.6 | 80.0% |
| 4 | 62.6 | 63.7 | 80.0% |

B equal or faster in every clean pair, about +1.5%. Without the guessed uploads the VRAM hit rate falls from 89.7% to
80% and the CPU experts go from 0.3 to 0.5 ms a token, but the router wait falls 2.4 → 2.2 ms and the copies leave
the card's stream. Decision: **keep** for this PC (a setting, no code).

## E5: dense kernels through shared memory (measured, rejected, reverted)

- **Idea:** load a block's rows into shared memory with 16-byte coalesced loads (all in flight at once), then run the
  one-row kernel's own dot products and reduction on the copy. Same bits, fewer and wider memory requests.
- **Test:** the same kernel test, 1, 2, 4 or 8 rows a block. All bit-identical, but **slower in every shape**:
  for example Q5_K 8192 × 2048 193 → 157–178 GB/s, Q6_K 2048 × 4096 190 → 131–191 GB/s. Reverted.
- **What it showed:**
  - The memory requests are not the limit; the extra pass through shared memory and the barrier cost more.
  - The unchanged kernels measured faster in this run than in E4's test (Q5_K 8192 × 2048: 59.9 µs, 193 GB/s;
    Q5_K 2048 × 4096: 233 GB/s; Q4_K head 1375 µs). The card's clocks vary between runs, so the dense kernels run at
    about 75–85% of the 258–269 GB/s read peak, not 72%.
  - So a full rewrite would likely save 0.5–0.8 ms a token, not the 1.5–2 ms first estimated (an estimate).

## E6: expert kernel switches again, now that the card is the limit (measured)

2 alternating pairs each. A = best config (E1, `AHEAD=0`, `ROWS4`), no swap.

| B adds | A tok/s | B tok/s | Result |
| --- | --- | --- | --- |
| `STRATA_IQ_SLOT_ILP=8` | 56.4, 56.7 | 58.3, 58.4 | **+3%, keep.** Before E1 it did not show; the stalls hid it |
| `STRATA_POLY_BELL35=1` | 56.7, 56.0 | 54.5, 54.4 | **−3%, rejected.** Router wait 2.7 → 1.2 ms, but slower |
| both | 64.6, 64.5 | 62.2, 62.1 | **Rejected** (BELL35 costs more than ILP gains) |

The A runs moved from 56 to 64 tok/s within the same hour, so the card's speed varies a lot between runs (clocks
under the 120 W limit, likely). Only same-pair comparisons are fair here.

## E7: speculative decoding with the MTP draft, after the SSD fix (measured, 1 pair each, rejected)

Both sides with the best config (E1, `AHEAD=0`, `ROWS4`, `IQ_SLOT_ILP=8`), no swap.

| Case | No draft model | `--draft-model mtp-Q4_K_M.gguf` |
| --- | --- | --- |
| 4K prompt + 600 tokens `--follow` | **65.8** tok/s | 58.3 tok/s (148 of 277 guesses right) |
| 4K prompt + 600 tokens free writing | **70.4** tok/s (lookup: 282 of 349 right) | 68.4 tok/s (346 of 505 right) |

- MTP still loses, now by 3–11% instead of 24% (round 2, before E1). Checking a guess still brings in experts the
  card lacks, and only about half the guesses are right on this text.
- **Free writing reached 70.4 tok/s, but the text repeats:** only 68% of its 8-token runs are unique (80% with MTP).
  The built-in lookup guesses gain from the repeats, so 70.4 is above what real answers would get. `--follow` (65.8)
  is the fair number.

## E8: guesses that use only VRAM experts (measured, rejected, reverted)

- **Idea:** check guesses (MTP) at the cost of card work only. In a check window, the first guess row that needs an
  expert outside VRAM is cut, with the rows after it, and no logits are taken from them. The rows before the cut are
  computed in full, so the answer does not change.
- **Result** (1 pair, `--follow`, best config): no draft 65.2 tok/s; MTP with the cut 58.2 tok/s, **0 of 130
  guesses kept**.
- **Why:** a guess row needs 8 experts in each of 40 layers, 320 in all. At 80% of them in VRAM, the chance that all
  320 are on the card is 0.8^320, practically zero. The cut lands on the first guess almost every time. Exact
  checking needs every expert of the row, so this cannot work at this hit rate. Reverted.

## Prompt reading (prefill) at 4K (measured)

- **Speed:** 4,000-token prompt, best config, no swap:

  | Batch | tok/s |
  | --- | --- |
  | 1024 | 738, 731 |
  | 2048 | 738 |
  | 4096 | 719, 718, 741, 769 |

- **Two slow runs (250 and 329 tok/s), both at batch 4096,** had a tool running beside them: `nvidia-smi dmon`
  polling, or nsys. The time went to about 40 gaps of 280–370 ms, one a layer, before the experts' upload, with no
  CUDA call from any thread. With the file cache dropped, and in two plain repeats, batch 4096 was not slow. Not a
  problem of normal use.
- **Where the time goes** (nsys, batch 1024, 731 tok/s): 5.47 s for the prompt; kernels 4.73 s; card busy 88%.
  - `i8m_kernel` (the int8 dp4a matrix product, experts and dense): 3.47 s, 73%.
  - GDN state 0.44 s.
  - fp16/fp32 GEMMs 0.38 s.
  - H2D copies 8.7 GB in 0.71 s, mostly overlapped.
- **Floor:** with the card 100% busy, these kernels allow about 850 tok/s. 1,000 tok/s needs `i8m_kernel` about 30%
  faster. By the work (about 24 T int8 operations for 4,000 tokens) it runs near 7 TOPS, against about 18 TOPS of dp4a
  on this card, so the room exists, but it is kernel work. Profiler counters (`ncu`) need root here
  (`RmProfilingAdminOnly: 1`), so the limiter cannot be measured directly.

## E9: a drafter on the CPU that learns from the chat's expert routing (measured offline, rejected)

- **Idea (the user's):** no draft model. A drafter on the CPU, which the busy card does not wait for, guesses the next
  tokens from the experts the router picked (already on the CPU, free) and learns online from the chat, so it gets
  better as the chat goes on.
- **Test, before building it:** a diagnostic dump of every token's routing (40 layers × 8 experts and weights) over
  4,000 tokens of real text (`--follow`, the built-in lookup off), then drafters simulated in Python, each learning
  only from positions before the one it guesses.
- **Exact keys** (the next token most often seen after the same key):

  | Key | Guesses on | Right when it guesses |
  | --- | --- | --- |
  | last 3 tokens (the existing lookup's way) | 12.1% of tokens | 41.0% |
  | last-layer routing, top 2 experts | 81.5% | 7.8% |
  | last-layer top 2 + last token | 30.0% | 21.8% |
  | last-layer top 2 + last 2 tokens | 12.6% | 35.2% |
  | layers 37–39 top 2 + last 2 tokens | 2.9% | 39.5% |

- **Nearest earlier position** by the routing weights (cosine, 1 to 40 layers): right 9.6–19.2% of the time. It does
  learn: from 7% in the chat's first quarter to 15–25% in the last. But the level is far below the 80% or so that
  guesses need here: MTP at 53–68% right still lost (E7).
- **Why:** a token's routing tells which experts compute it, a coarse code of its hidden state. It holds little about
  the token after it; the hidden state with the output head is where that is, which is what MTP uses.
- The dump was removed again.

## Long system prompts: the shared-prefix disk cache (measured, a setting)

- **Problem:** tools send a long system prompt (about 13K tokens), and every first message waits for it to be read.
- **Already in the engine, off by default:** `--shared-prefix-mib N --shared-prefix-dir DIR`. The server marks where
  the system and tools part of a prompt ends (`prefix_at`). The engine keeps that part's state and saves it to DIR in
  the background. After a restart it loads the file when a request starts with the same part.
- **Measured** through the server (`/v1/chat/completions`, streaming, best config, a 52,000-character system
  prompt, 15,463 tokens with the question):

  | Request | First token after |
  | --- | --- |
  | First, nothing cached | 39.4 s |
  | Second, same system prompt, other question | 0.8 s |
  | After a server restart, same system prompt | **2.3 s** (15,447 tokens loaded from disk in 447 ms) |

- The file is 179 MiB for 15,447 tokens, saved in 650 ms, without holding up the answer.
- Limits: a system prompt is only read once per change. A tool that puts something changing (a date, a time) at the
  start of its prompt makes a new prefix each time; one that puts it at the end loses nothing.

## E2 reversed: no swap backfires in real use (measured)

- The user ran the server with `run-dev-q2-fix.sh` (no swap, all kept settings) with a tool and a browser open.
  Reading an 11.5K prompt went at 325 tok/s and writing at 15–21 tok/s.
- At that point: 218 MB of RAM free, the engine at 10.3 GB resident, about 11,000 major page faults. One 200-token
  request with a 20-token prompt: **956 major faults in 7.5 s**, 30.4 tok/s.
- With no swap allowed, the kernel can only free file pages when RAM runs out, including the engine's own code and
  libraries (cuBLAS and others), which are then read back from the SSD again and again. In the bench runs RAM was not
  full, so the stalls E2 removed were swap's, and no-swap looked better.
- Decision: **no-swap removed from the run script.** E2's result holds only with RAM to spare.

## Long prompts: `--prompt-batch 4096` reads experts from the SSD (measured, fixed by a setting)

- **Symptom:** a 13,625-token prompt through the server read at 311–336 tok/s, with either the old or the new config,
  and 5,700–8,100 major page faults during the read.
- **Engine alone, a 12,000-token prompt** (3 copies of `p4k.txt`), major faults counted from `/proc` during the read:

  | Setting | tok/s | Major faults in the read |
  | --- | --- | --- |
  | `--prompt-batch 4096` | 399 | 8,341 |
  | `--prompt-batch 4096 --stage-read-mib 0` | 436 | 4,395 |
  | `--prompt-batch 2048` | 604 | 176 |
  | `--prompt-batch 1024` (default) | **668** | 281 |

- **Why:** a read of several 4096-token batches takes VRAM from the expert cache for its larger buffers and for a
  wider staging buffer (`--stage-read-mib`). The experts that leave have no RAM copy, so they are staged from the
  model file, whose pages the load dropped: SSD reads in every batch. A 4,000-token prompt is one batch and was not
  affected (719–769 tok/s), which is why the 4K bench did not show it.
- **Fix:** `--prompt-batch 1024` in the configs. Through the server, the same 13,625-token prompt: **311 → 557
  tok/s**, 46 major faults, then 44.5 tok/s writing.

## Correction: `--checkpoint-dtype bf16` removed (quality)

- This morning's config added `--checkpoint-dtype bf16` to save RAM. It stores the recurrent state of saved
  conversations at bf16 (7-bit mantissa), so every turn that continues from a saved conversation, and every saved
  shared prefix, starts from a rounded state. The user then saw a reply loop on a long code answer (8,197 tokens).
- The decode settings were checked and are not the cause: `--follow` over 600 tokens with `--top-probs`, new settings
  against the old, top-1 the same 554/600; old against old, 554/600 (run-to-run noise).
- Removed from all configs; the prefix files saved with it were deleted. Back to f32, the byte-identical default.

## Correction: the shared-prefix cache breaks answers on Qwen3.6 (measured, turned off)

- After the cache was turned on, the user saw replies loop and answers get worse. In the server log every looping
  reply (6,938, 8,197, 26,944, 16,384 and 3,294 tokens, 90–99% of drafts accepted) came right after
  `restored N tokens (shared prefix)`. Replies with no restored prefix did not loop.
- Ruled out: the decode settings. `--follow` over 4,000 tokens, old against new: top-1 the same 91–94% in every
  500-token part (run-to-run level, no drift); top-1 equal to the text 45.8/46.2%, ... 58.0/58.8%. And
  `STRATA_POLY_VERIFY_EXPERTS=1` (new, diagnostic): after 4,000 tokens with 7,483 swaps, 0 of 7,175 mirror copies and
  0 of 3,171 VRAM slots differ from the file.
- Test through the server, a 2,209-token system prompt (the first 9,000 characters of `sys13k.txt`), temperature 0,
  thinking off:

  | Question | Prefix restored from disk | Prefix read fresh |
  | --- | --- | --- |
  | Title of the second `##` section (truth: "Verified baseline and hardware") | "## 2. Core Principles" (made up) | "Verified baseline and hardware" |
  | First line of the system message | a made-up paragraph | "You are a helpful assistant." |

  With the restored prefix the model answers as if the system prompt were not there.
- Turned off in the config. The bug is in the engine's restore of a shared prefix for this hybrid model
  (attention plus recurrent layers); not yet found.

## Fix: restored attention rows under `--kv q4_0` (two engine bugs, measured)

- **Test:** the engine driven over its serve protocol. The prompt is 2,300 tokens of `p4k.txt`, then 30 of its tokens
  repeated; a correct state continues the repeat for 20 tokens. Save points at 2048 (a 1024-batch edge) and 2209.
  "Other" is an unrelated 300-token prompt in between, so the restore cannot use what the engine still holds.
- **Bug 1, `Qwen35::load_card_rows`:** with the q4_0 cache on the card (`--kv-resident 0`), the attention reads Q8
  codes dequantized from the Q4_0 rows. Loading rows wrote the Q4_0 rows only, so the codes kept what was there
  before: another conversation's rows, or nothing after a restart. It hit every conversation brought back from the
  conversation cache, not only shared prefixes. Before the fix, a reply whose copy source lay in the 300 rows
  "other" had overwritten copied 1/20; after, 20/20. The fix dequantizes the loaded rows into the codes.
- **Bug 2, `Conversations::capture_prefix_snapshot`:** the zero-copy path wrote the conversation's row blobs to the
  file back to back. Each blob is shaped over its own row count, and the file is read back in pieces shaped over
  the piece, so two blobs ([0, 2048) and [2048, 2209)) came back as other rows. Loaded from disk: 0–2/20 before,
  20/20 after. The zero-copy path is now taken only for one blob of exactly [0, at) that is one piece.
- **Through the server**, a 2,209-token system prompt saved, the server restarted, the prefix loaded from disk:
  "title of the second section" → "Verified baseline and hardware" (correct; before the fix "## 2. Core Principles").
- The shared-prefix cache is on again in `dev-q2-fix.json`. Files saved before the fix were deleted.

## E10: int8 prompt kernel, the magic add folded into the dp4a chain (static check, not timed)

- **Why:** reading a prompt spends 73% of its kernel time in `i8m_kernel` (nsys above). In the half-stage products,
  each 32-value block's sum was turned into a float as `int_as_float(c + 0x4B400000) - 12582912`. The compiled code
  (CUDA 12.6, `sm_75`, `cuobjdump -sass`) starts every dp4a chain at 0 and then runs a separate
  `IADD3 c, c, 0x4b400000`. That add runs on the integer pipe, which the dp4a also use: one more op for every 8
  dp4a, or for every 4 on Q6_K, Q3_K and IQ2_XS (a scale per 16 values).
- **Change:** start the chain at `0x4B400000` (`I8M_I2F_SEED`) and drop the add (`i8m_i2f_seeded`). `__dp4a(a, b, c)`
  is `c` plus the four products, so the chain gives `0x4B400000 + sum`, the same integer as before. The float is the
  same bits. The sum stays within ±32 × 127 × 128, so nothing overflows.
- **Scope:** only the half-stage products (`multiply_hf`). That code exists only in a `STRATA_I8M_DOT4_CUDA` build.
  Without the flag, the compiled code for `sm_75` and `sm_86` is byte-for-byte the same as before (checked by
  comparing the SASS).
- **Compiled code, before → after** (whole kernel, `sm_75`, `STRATA_I8M_DOT4_CUDA`):

  | Kernel (type, tile) | Instructions | Integer-pipe ops | Magic adds |
  | --- | --- | --- | --- |
  | IQ2_XS, 4 tiles of 16 rows | 5928 → 5448 | 1419 → 932 | 512 → 18 |
  | IQ3_XXS, 4 tiles | 4768 → 4536 | 1141 → 897 | 256 → 10 |
  | Q6_K, 8 tiles | 2744 → 2616 | 1373 → 1244 | 128 → 1 |
  | Q5_K, 8 tiles | 3360 → 3232 | 1173 → 1042 | 128 → 1 |
  | Q4_K, 8 tiles | 3224 → 3096 | 1084 → 957 | 128 → 1 |

  The magic adds left over set up the seed register outside the dp4a blocks.
- **Cost:** the seed takes a register. The tiles held to 128 registers (2 blocks an SM, 4 tiles of 16 rows) spill a
  little more on some types: IQ2_XS 0 → 8 local loads and stores, IQ3_XXS 12 → 23, Q5_K 113 → 117. On others they
  spill less: IQ4_XS 23 → 10, Q8_0 19 → 6. All of them sit in the stage's load and store code (`fetch` / `put`), a
  few each half stage, not in the dp4a blocks.
- **Already there before this change:** Q5_K's 4-tile kernel spills 236 bytes and Q4_K's 108, at the 128-register
  cap. E11 below takes this on.
- **Still to do on the card:**
  1. Bit check: run `poly_mmq_paths_test` with `STRATA_MMQ_TEST_DUMP=DIR` on the old build, then the new one with
     `STRATA_MMQ_TEST_REF=DIR`. Any `OTHER BYTES` line means the output changed.
  2. Kernel time, then the 4K and 16K prompt speed, in alternating pairs.

  **Expected (an estimate, not a measurement):** a few percent on the int8 kernel, more on IQ2_XS than on Q5_K.

## E11: Q4_K and Q5_K, the shared header words read once (static check, not timed)

- **Where these kernels run:** dense launches of more than 64 rows take the 8-tile kernel (up to 245 registers, no
  spill). Grouped experts take at most 4 tiles, and so do dense launches of 33–64 rows. In this model (UD-Q2_K_XL)
  the dense matrices are Q5_K and Q6_K and the experts IQ2_XS and IQ3_XXS. So the Q5_K 4-tile kernel runs only for
  prompts of 33–64 tokens (short follow-ups), and Q4_K's not at all. Models with Q4_K or Q5_K experts (Q4_K_M,
  UD-Q4_K_XL) run every expert through them.
- **Cause:** the 128-register cap (2 blocks an SM). Each thread holds the next stage's 2 sub-blocks in registers
  during the products. For Q5_K that is 20 words a sub-block: 8 code words, 4 header words (d, dmin, the 12 scale
  bytes) and 8 qh words. Q4_K has 12 (no qh). A stage of 256 values is one super-block, so both sub-blocks share
  the header and the qh words. They were read and held twice: the compiled code has 97 four-byte loads.
- **Change** (`I8M_KQ_SHARE`, half stages only): part 0 reads all of its words. The other part reads only its 8
  code words, and `put_h()` gives it part 0's header and qh. That's 12 fewer registers held for Q5_K and 4 for Q4_K.
  The decode gets the same words, so the output is the same bits. `-DSTRATA_I8M_NO_KQ_SHARE` builds without it (its
  code is byte-for-byte E10's).
- **Compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`; "before" is the original, before E10):

  | Kernel | Spill bytes | Local loads and stores a stage | 4-byte global loads |
  | --- | --- | --- | --- |
  | Q5_K, 4 tiles | 236 → 156 | 74 → 43 | 97 → 73 |
  | Q5_K, 2 tiles | 52 → 8 | | |
  | Q5_K, 1 tile | 4 → 0 | | |
  | Q4_K, 4 tiles | 108 → 100 | 26 → 24 | 65 → 57 |

  A stage has 1,024 dp4a a thread, and none of the remaining spills is inside the dp4a blocks.
- **Tried, not kept:** a smaller unroll of the products (`STRATA_I8M_UNK=1`). Without a spill on IQ3_XXS (52 → 0),
  Q8_0, IQ4_NL and others, but Q5_K and Q4_K still spill (128, 68 bytes). Fewer unrolled products may cost more than
  the spill saves: this needs timing on the card, so it stays a build option.
- **What's left:** the 64 registers Q5_K's 4-tile kernel holds across the products (accumulators 16, next stage's
  weights 28, activations 16, their scales 4) plus the products' own operands (about 50) do not fit in 128. Removing
  the rest needs a choice that only a timing can make: one block an SM without spills (`-DSTRATA_I8M_MINB=1`), or
  fewer weight rows held at once.
- **Still to do on the card:** the same bit check as E10 (`poly_mmq_paths_test`, dump then ref), then the kernel
  time for Q5_K and Q4_K experts.

## E12: IQ2_XS and IQ3_XXS, aligned code reads and a shared d (static check, not timed)

- **Why these matter:** they are this model's experts, and grouped experts always run on the kernels of 1–4 tiles,
  which are held to 128 registers. With E10's seed register the 4-tile kernels spilled: IQ2_XS 0 → 16 bytes,
  IQ3_XXS 24 → 52.
- **Cause:** their super-blocks are 74 and 98 bytes, so a sub-block's 8 code bytes are only 2-byte aligned. A
  4-byte word was read as two 16-bit loads, and each load holds a full register until `put` joins them: 4 registers
  for 8 bytes. Also `d` (the super-block's scale) was read and held once per sub-block, though both of a thread's
  sub-blocks share it.
- **Change** (`I8M_IQ_SHARE`, half stages only):
  - `fetch` reads the 3 aligned 4-byte words that hold the 8 bytes. `put_h` shifts them into place
    (`__funnelshift_r` by 8 × (address mod 4)).
  - `d` is read once, by part 0.
  - The loads use `__ldg`: computing the aligned address hid from the compiler that these are read-only weights,
    and it had dropped the read-only cache (`LDG.E.SYS`, not `.CONSTANT`).
  - `-DSTRATA_I8M_NO_IQ_SHARE` builds without it, and its code is byte-for-byte E11's.
- **Same bits:** the words are the same bytes. A CPU check of the reconstruction against the old 16-bit loads passed
  all 1,344 cases (both block sizes, every sub-block, every row alignment). The same check confirms the aligned
  reads stay inside the super-block.
- **Compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`, 4 tiles):

  | | Original | After E10 | Now |
  | --- | --- | --- | --- |
  | IQ2_XS spill bytes | 0 | 16 | 12 |
  | IQ2_XS local loads and stores in a stage | 0 | 3 | 2 |
  | IQ2_XS weight loads (whole kernel) | 20 × 16-bit + 4 × 8-bit | same | 12 × 32-bit + 2 × 16-bit + 4 × 8-bit |
  | IQ3_XXS spill bytes | 24 | 52 | **20** |
  | IQ3_XXS local loads and stores in a stage | 4 | 7 | 3 |
  | IQ3_XXS weight loads (whole kernel) | 28 × 16-bit | same | 12 × 32-bit + 10 × 16-bit |

  The 1- and 2-tile kernels do not spill, before or after. None of the spills is in the dp4a blocks.
- **IQ2_XS still has 2 local ops a stage more than at first.** E10's seed removes 256 integer adds a stage on that
  type (a scale per 16 values: one add per 4 dp4a), so the seed stays. Its two scale bytes per thread (bytes
  66 + wp and 70 + wp) cannot share one aligned read.
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump then ref, as in E10), then the expert
  kernel time and the 4K and 16K prompt speed, in alternating pairs.

## Writing (decode): static review, no code change, and the A/B to run next

No GPU in this session, so nothing here is measured. What was checked by reading the code and the compiled
`sm_75` code (CUDA 12.6):

- **The token is already picked on the card.** For greedy writing, `likeliest()` / `try_bitplane_picks()` copy back
  one `Likeliest`, not the 0.95 MB of logits (GTX16_PLAN item 12 is done).
- **Dense Q5_K / Q6_K / Q4_K at one token** run `native_mmvq.cu`'s kernels, the port of ggml's mmvq ("oracle":
  ggml's sum order, pinned). It's an upstream file, and E4 and E5 already measured its row-per-block options
  (`MMVQ_ROWS4` for the head only; shared-memory staging slower). No static gain found.
- **IQ2_XS cached experts** (`mmvq_slots_staged_ilp_kernel`, the `MmvqIds` variant): the weights are read with
  generic loads (`LD.E.U16`), not global read-only ones (`LDG….CONSTANT`). The pointer comes through a struct and
  loses its address space. Same bytes either way. On a kernel bound by memory reads the effect is likely small, and
  it is an upstream file, so it's left as a lead to time (`__ldg` on those reads), not changed.
- **No dp4a-side waste like E10:** a row's int-to-float is one `I2F` per row, not per block.

### Settings last measured before E1 (when SSD stalls hid differences)

They were "noise" at 40–47 tok/s. Now that the card is the limit (63–66), re-test each against the current best
config, 4 rounds, one switch at a time:

```
python terminal/tools/ab_engine.py <config>.json A: \
  "B:xargs=--vram-reserve-mib;256" \
  "C:xargs=--expert-swaps;32" \
  "D:STRATA_POLY_SWAP_NOWAIT=1" \
  "E:xargs=--kv;q8_0" \
  --rounds 4 --max-new 600 --long-words 3000
```

- `xargs` is appended after the config's arguments, and `strata-poly` takes the last value of a flag, so `--kv q8_0`
  overrides the config's `--kv q4_0`.
- `SWAP_NOWAIT` can change greedy answers run to run (GTX16_CHANGES). Keep it only if the top-1 check (`--follow`
  with `--top-probs`) stays at the run-to-run level.
- `--vram-reserve-mib 256` leaves less VRAM free: watch for out-of-memory with the desktop open.

### The prompt kernel builds (E10–E12), same tool

```
python terminal/tools/ab_engine.py <config>.json A:exe=<old strata-poly> B:exe=<new strata-poly> \
  --rounds 4 --max-new 100 --long-words 6000
```

Run `poly_mmq_paths_test` first (dump with the old build, ref with the new one). If B is slower, build with
`-DSTRATA_I8M_NO_IQ_SHARE` or `-DSTRATA_I8M_NO_KQ_SHARE` to find which part.

## E13: the next stage's reads no longer wait before the products (Q8_0, Q6_K, Q3_K), and fewer spills (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): the loaders of Q8_0, Q6_K and Q3_K
  (`i8m_ldrun`) read whole aligned words and shift them into place right away, in `fetch`. A shift needs the loaded
  words, so the warp waited for the next stage's reads at that point, before the products those reads were issued
  ahead of. In every tile size the order was: loads, then shifts, then dp4a. IQ2_XS and IQ3_XXS (E12) already shift
  in `put`.
- **Why it matters for this model:** dense Q6_K goes through it when reading a prompt. So do the attention keys under
  `STRATA_POLY_ATTN_I8=1`, as Q8_0.
- **Change** (`I8M_AL`, half stages only):
  - **Q8_0, Q6_K, Q3_K:** `fetch` keeps the aligned words as read (`wal`), and `put_h` shifts them, after the
    products. The compiled code now has the loads followed directly by the dp4a, with the shifts between the
    barriers of `put_h`.
  - **Q8_0:** its 34-byte block (d, then the codes) is read as the 9 aligned words that hold it: d comes from the
    first word, with no load of its own.
  - **Q4_0 / IQ4_NL:** same as Q8_0, 5 words for 18 bytes, where 16-bit pairs took 9 registers.
  - **IQ2_XXS / IQ3_S:** codes as whole words (as E12).
  - **d shared:** Q3_K's hmask, scales and d, and the d of Q6_K, IQ2_XXS and IQ3_S, are read once for both of a
    thread's sub-blocks.
  - `-DSTRATA_I8M_NO_AL` builds without it, and its code is byte-for-byte E12's.
- **Same bits:** a CPU copy of the old loaders and of the new `fetch` + `put_h` gave the same words in all 1,920
  cases: Q4_0, Q8_0, Q3_K, Q6_K, IQ2_XXS, IQ3_S, every sub-block, 2 stages, 4 matrix alignments, 5 rows. The same
  check confirms no new read goes past its block, or before the aligned word holding the block's first byte.
- **Spill bytes**, 4-tile kernels unless marked (the original, before E10 → now, after E10–E13):

  | Type | Original | Now | Type | Original | Now |
  | --- | --- | --- | --- | --- | --- |
  | Q5_K | 236 | 156 | Q8_0 | 40 | 8 |
  | Q5_K (2 tiles) | 52 | 8 | Q2_0 | 40 | 4 |
  | Q4_K | 108 | 100 | Q5_0 | 32 | 4 |
  | Q3_K | 88 | 68 | IQ2_XXS | 44 | 20 |
  | Q6_K | 72 | 64 | IQ4_XS | 48 | 20 |
  | IQ3_XXS | 24 | 20 | IQ2_XS | 0 | 12 |
  | IQ3_S | 0 | 20 | Q5_1 | 20 | 32 |

  All types: 816 → 544 bytes. IQ2_XS, IQ3_S and Q5_1 spill more than at first; that's E10's seed register, and the
  seed removes an integer add for every 4 or 8 dp4a in the products.
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump then ref), and the prompt speed (4K and
  16K) in alternating pairs with `-DSTRATA_I8M_NO_AL` as the A side. The gain expected from the removed wait is an
  estimate, not a measurement: a few percent on the Q6_K and Q8_0 kernels.

## E14: Q4_K and Q5_K, no spill store waiting for the next stage's reads (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): after E11, Q4_K's and Q5_K's 4-tile kernels
  still spilled. The values they spilled were the next stage's words, which `fetch` had just asked for. A spill
  store needs its word, so every stage the warp waited for the card's memory right after `fetch`, before the
  products those reads were made ahead of. That is the same kind of wait E13 removed for other types.
  - Per stage, inside the loop: Q4_K had 5 such spill stores and 19 spill loads. Q5_K had 11 and 32.
- **Where it applies:** the kernels of 4 tiles of 16 rows, and Q5_K's of 2 (they were the ones that spilled).
  - Grouped experts on a GTX 16 never take more than 4 tiles. So in a model whose experts are Q4_K or Q5_K, every
    expert with 33–64 rows of a batch runs these kernels.
  - In this model (UD-Q2_K_XL), Q5_K is in the dense matrices. They take 4 tiles only for a prompt piece of 33–64
    tokens, and 2 tiles for 17–32. A longer piece uses the 8-tile kernel, which is unchanged.
- **Change** (`I8M_KQ_LATE`, those kernels only):
  - `fetch` keeps in registers only part 0's 32 code bytes. It asks for the cache lines of the header (and Q5_K's
    qh) and of part 1's codes to be brought into L1. That is a prefetch: it holds no register, and nothing waits for it.
  - `put_h` reads the header (and qh) there for each half, and part 1's codes for the second half.
  - The products take a 32-value block as two 16-value halves, with the integer sums kept in between: 16 weight
    registers at a time, not 32. Same dp4a in the same order, then the same float steps.
  - Moving part 1's reads to before the first half's products was tried and dropped. The activations for the second
    half are held there too, so it spilled more.
  - `-DSTRATA_I8M_NO_KQ_LATE` builds without it, and its code is byte-for-byte E13's.
- **Same bits:** the bytes are the same, and so are the integer and float steps. A CPU copy of the old reads
  (`i8_load`) and the new ones gave the same words in all 48,000 cases: Q4_K and Q5_K, every sub-block, up to 8
  stages, up to 6 rows, 65 matrix offsets. Every new read stays inside its row's super-block of that stage.
- **Compiled result** (the 90 kernels of `i8_mma.cu`): only these 3 changed. The other 87 are byte-for-byte E13's.

  | Kernel | Spill bytes (original → E13 → now) | Inside the loop, a stage: spill stores, spill loads (E13 → now) |
  | --- | --- | --- |
  | Q4_K, 4 tiles | 108 → 100 → 12 | 5, 19 → 0, 2 |
  | Q5_K, 4 tiles | 236 → 156 → 12 | 11, 32 → 0, 2 |
  | Q5_K, 2 tiles | 52 → 8 → 0 | 0, 2 → 0, 0 |

  All types: 816 → 544 → 304 bytes. The 2 spill loads left in the loop are values that do not change between
  stages, so they do not wait for memory.
- **The cost, and what is not known:** `put_h` now reads 4 words more a stage for Q4_K (24, not 20) and 12 more
  for Q5_K (40, not 28). Before each barrier of `put_h`, the warp waits for those reads. They should come from L1
  through the prefetch, about as fast as the spill loads they replace. Whether the prefetched lines are still in L1
  by then has not been checked on a card. Two blocks use about 48 KB of shared memory a multiprocessor, which
  leaves L1 about 32 KB (an estimate from the sizes, not a measurement). If they are not, they come from
  L2, which is slower. In the 4-tile kernels, the number of compiled instructions went up by 2% (Q4_K 4,701 → 4,789; Q5_K
  4,845 → 4,925).
- **Still to do on the card:**
  - The bit check: `poly_mmq_paths_test` with `STRATA_MMQ_TEST_DUMP=DIR` on the E13 build, then
    `STRATA_MMQ_TEST_REF=DIR` on this one.
  - The prompt speed, in alternating pairs, with `-DSTRATA_I8M_NO_KQ_LATE` as the A side. Do it once on this model
    with a prompt of 33–64 tokens, and once on a model with Q4_K or Q5_K experts.
  - If it is slower, turn it off by default.

## E15: Q6_K and Q3_K, the second half's words read late (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): after E13, Q6_K's and Q3_K's 4-tile kernels
  still spilled 64 and 68 bytes. Each thread held the next stage's words for both of its sub-blocks across the
  products: 39 registers for Q6_K, 32 for Q3_K.
  - Q6_K: every stage, one spill store in the loop saved an activation scale that `fetch` had just asked for. The
    store waited for it, so the warp waited for memory before the products (as in E14). There were also 9 spill
    loads a stage.
  - Q3_K: no spill store in the loop, but 10 spill loads a stage.
- **Where it applies:** only these two 4-tile kernels; the 2-tile and 1-tile ones did not spill. In this model, Q6_K
  is in the dense matrices, so this is for a prompt piece of 33–64 tokens; a longer piece uses the 8-tile kernel,
  which is unchanged. In a model whose experts are Q6_K or Q3_K, every expert with 33–64 rows of a batch runs it.
- **Change** (`I8M_AL_LATE`):
  - Part 1's sub-block is in the second half, so its words are needed only by `put_h(S, 1)`. `fetch` no longer reads
    them. It brings their cache lines into L1 (a prefetch: no register, nothing to wait for).
  - `put_h(S, 1)` reads them with the same code `fetch` used (`al_read`, now one function for both).
  - The same reads as before, moved, not more: 19 words for Q6_K, 9 for Q3_K, and 4 and 2 prefetches.
  - `-DSTRATA_I8M_NO_AL_LATE` builds without it, and its code is byte-for-byte E14's.
- **Same bits:** the same function reads the same bytes, at the same stage and row. In `put_h` it runs only for a
  sub-block that is there, where `fetch`'s guarded address is the plain one. Every prefetch address is inside the
  super-block.
- **Compiled result** (the 90 kernels of `i8_mma.cu`): only these 2 changed; the other 88 are byte-for-byte E14's.
  The default build (without the flag) is byte-for-byte the original on `sm_75` and `sm_86`.

  | Kernel | Spill bytes (original → E14 → now) | Inside the loop, a stage: spill stores, spill loads (E14 → now) |
  | --- | --- | --- |
  | Q6_K, 4 tiles | 72 → 64 → 0 | 1, 9 → 0, 0 |
  | Q3_K, 4 tiles | 88 → 68 → 0 | 0, 10 → 0, 0 |

  All types: 816 → 304 → 172 bytes. Instructions about the same (Q6_K 5,644 → 5,645; Q3_K 5,652 → 5,628).
- **What is not known:** `put_h(S, 1)` now waits for part 1's reads before its barrier. They should come from L1
  through the prefetch. If the lines have left L1 (about 32 KB there, an estimate), they come from L2, which is
  slower. Not checked on a card.
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump on the E14 build, ref on this one). Then
  the prompt speed in alternating pairs, with `-DSTRATA_I8M_NO_AL_LATE` as the A side and a prompt of 33–64 tokens.
  If it is slower, turn it off by default.

## E16: IQ2_XXS and IQ4_XS, 4 tiles (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): both 4-tile kernels spilled 20 bytes. Their
  loops had no spill store, so nothing waited for memory before the products, but there were 3 spill loads a stage.
  This is small next to E14 and E15.
- **Tried and dropped:** reading part 1's words late, as E15 does for Q6_K and Q3_K. The compiler then spilled more,
  not less (IQ2_XXS 20 → 60 bytes, IQ4_XS 20 → 32). For these two types, the pressure is not in the next stage's words.
- **Change:**
  - **IQ2_XXS** (`I8M_SPLIT16`): the products take a 32-value block as two 16-value halves, the same code as Q4_K's
    and Q5_K's (E14). That holds 16 weight registers there, not 32. Same dp4a in the same order, then the same float
    steps. `-DSTRATA_I8M_NO_SPLIT16` builds without it.
  - **IQ4_XS** (`I8M_X4_SHARE`): d and the scale bytes belong to the super-block, so they are the same words for both
    of a thread's sub-blocks (a stage is one super-block). Part 0 reads them; part 1 reads only its 16 code bytes, and
    `put_h` takes the rest from part 0. E11 does the same for Q4_K and Q5_K. That is 2 registers and 2 reads fewer a
    stage. Part 1's sub-block is there only when part 0's is (its index is higher), so part 0's words are always
    real ones. `-DSTRATA_I8M_NO_X4_SHARE` builds without it.
  - The other split (IQ2_XXS's) did not help IQ4_XS (20 → 20), so each type takes only its own change.
- **Compiled result** (the 90 kernels of `i8_mma.cu`): only these 2 changed. With both opt-outs, the code is
  byte-for-byte E15's. The default build is byte-for-byte the original on `sm_75` and `sm_86`.

  | Kernel | Spill bytes (original → E15 → now) | Inside the loop, a stage: spill stores, spill loads (E15 → now) |
  | --- | --- | --- |
  | IQ2_XXS, 4 tiles | 44 → 20 → 0 | 0, 3 → 0, 0 |
  | IQ4_XS, 4 tiles | 48 → 20 → 4 | 0, 3 → 0, 1 |

  All types: 816 → 172 → 136 bytes. Instructions: IQ2_XXS 4,392 → 4,488 (2% more), IQ4_XS 4,460 → 4,436.
- **What to expect:** less than E14 and E15. No wait was removed here, only 3 spill loads a stage, which hit L1.
  IQ2_XXS's added instructions could take that back, so measure it before keeping it.
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump on the E15 build, ref on this one). Then
  the prompt speed in alternating pairs, with each opt-out as the A side, on a model whose experts are IQ2_XXS or
  IQ4_XS (in this model some experts are IQ4_XS).

## E17: Q5_1 and IQ3_S, 4 tiles (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): the 4-tile kernels spilled 32 bytes (Q5_1) and
  20 (IQ3_S). E10's seed register is what pushed them there: Q5_1 was at 20 bytes before it, IQ3_S at 0. Their loops
  had no spill store, so nothing waited for memory before the products. There were 4 spill loads a stage (Q5_1)
  and 3 (IQ3_S).
- **Tried:** each of the two earlier changes alone.
  - The 16-value products (E16) alone: Q5_1 32 → 20, IQ3_S 20 → 28.
  - Part 1 read late (E15) alone: IQ3_S 20 → 44.
  - Both together: Q5_1 32 → 0, IQ3_S 20 → 4. Together is what was kept.
- **Change** (`I8M_P1_LATE`, these two 4-tile kernels only):
  - `fetch` no longer reads part 1's words. It brings their cache lines into L1 (a prefetch: no register, nothing to
    wait for).
  - `put_h(S, 1)` reads them with the same code `fetch` used: `al_read` for IQ3_S, `i8_load` for Q5_1.
  - The products take 16 values at a time, the same code as E14 and E16.
  - The same reads, moved, and the same steps in the same order, so the same bits.
  - `-DSTRATA_I8M_NO_P1_LATE` builds without it, and its code is byte-for-byte E16's.
- **Compiled result** (the 90 kernels of `i8_mma.cu`): only these 2 changed. The default build is byte-for-byte the
  original on `sm_75` and `sm_86`.

  | Kernel | Spill bytes (original → E16 → now) | Inside the loop, a stage: spill stores, spill loads (E16 → now) |
  | --- | --- | --- |
  | Q5_1, 4 tiles | 20 → 32 → 0 | 0, 4 → 0, 0 |
  | IQ3_S, 4 tiles | 0 → 20 → 4 | 0, 3 → 0, 1 |

  All types: 816 → 136 → 88 bytes.
- **The cost:** more compiled instructions: Q5_1 4,597 → 4,685 (2% more), IQ3_S 4,616 → 4,800 (4% more). `put_h(S, 1)`
  also waits for part 1's reads, which should come from L1 (not checked). Only 3–4 spill loads a stage were removed,
  and they hit L1, with no wait. So this may well be no faster, or slower.
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump on the E16 build, ref on this one). Then
  the prompt speed in alternating pairs, with `-DSTRATA_I8M_NO_P1_LATE` as the A side, on a model that uses Q5_1 or
  IQ3_S. Keep it only if it is faster. Neither type is among the types this file lists for this model (UD-Q2_K_XL);
  that list was not checked again against the file for this change.

## E18: IQ2_XS, 4 tiles, part 1 read late (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): IQ2_XS's 4-tile kernel spilled 12 bytes. It
  was at 0 before E10's seed register. Its loop had no spill store, so nothing waited for memory before the
  products, but there were 2 spill loads a stage.
- **Why it matters for this model:** IQ2_XS is one of its expert types. Grouped experts on a GTX 16 take at most 4
  tiles, so every IQ2_XS expert with 33–64 rows of a batch runs this kernel.
- **Tried and dropped:** the 16-value products of E16. IQ2_XS has a scale for every 16 values, so its products
  already take 16 values at a time (the `TWO` path), and it changed nothing.
- **Change** (`I8M_IQ_LATE`, this kernel only):
  - `fetch` no longer reads part 1's 3 code words and scale byte. It brings their cache lines into L1 (a prefetch:
    no register, nothing to wait for).
  - `put_h(S, 1)` reads them with the same code `fetch` used (`iq_read`, now one function for both), as E15 does for
    Q6_K and Q3_K.
  - The same reads, moved, so the same bits.
  - `-DSTRATA_I8M_NO_IQ_LATE` builds without it, and its code is byte-for-byte E17's. The move to one function
    changed nothing in IQ3_XXS's code either.
- **Compiled result** (the 90 kernels of `i8_mma.cu`): only this one changed. The default build is byte-for-byte
  the original on `sm_75` and `sm_86`.

  | Kernel | Spill bytes (original → E17 → now) | Inside the loop, a stage: spill stores, spill loads (E17 → now) |
  | --- | --- | --- |
  | IQ2_XS, 4 tiles | 0 → 12 → 0 | 0, 2 → 0, 0 |

  All types: 816 → 88 → 76 bytes. Instructions: 5,456 → 5,499 (1% more).
- **What to expect:** a small change. Only 2 spill loads a stage were removed, and they hit L1. `put_h(S, 1)` now
  waits for part 1's reads, which should come from L1 (not checked).
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump on the E17 build, ref on this one). Then
  the prompt speed (4K) in alternating pairs, with `-DSTRATA_I8M_NO_IQ_LATE` as the A side.

## E19: IQ3_XXS, 4 tiles, the products 16 values at a time (static check, not timed)

- **Found in the compiled code** (`sm_75`, `STRATA_I8M_DOT4_CUDA`): IQ3_XXS's 4-tile kernel still spilled 20
  bytes after E12. Its loop had no spill store, so nothing waited for memory before the products, but there were 3
  spill loads a stage.
- **Why it matters for this model:** IQ3_XXS is one of its expert types. Grouped experts on a GTX 16 take at most 4
  tiles, so every IQ3_XXS expert with 33–64 rows of a batch runs this kernel.
- **Tried:**
  - Part 1 read late, as for IQ2_XS (E18), alone: 20 → 20.
  - The 16-value products (as IQ2_XXS's, E16) alone: 20 → 0.
  - Both together: 20 → 4.
  - Only the products were kept. IQ3_XXS has one scale for every 32 values, so unlike IQ2_XS it takes the path the
    split is in.
- **Change** (`I8M_SPLIT16`, now IQ2_XXS and IQ3_XXS):
  - The products take a 32-value block as two 16-value halves, with the integer sums kept in between. That holds 16
    weight registers there, not 32.
  - Same dp4a in the same order, then the same float steps, so the same bits.
  - `-DSTRATA_I8M_NO_SPLIT16_IQ3` builds without it for IQ3_XXS, and its code is byte-for-byte E18's.
    `-DSTRATA_I8M_NO_SPLIT16` still turns it off for IQ2_XXS alone.
- **Compiled result** (the 90 kernels of `i8_mma.cu`): only this one changed. The default build (without the flag)
  is byte-for-byte the original on `sm_75` and `sm_86`.

  | Kernel | Spill bytes (original → E18 → now) | Inside the loop, a stage: spill stores, spill loads (E18 → now) |
  | --- | --- | --- |
  | IQ3_XXS, 4 tiles | 24 → 20 → 0 | 0, 3 → 0, 0 |

  All types: 816 → 76 → 56 bytes. Instructions: 4,536 → 4,624 (2% more).
- **What to expect:** a small change, which the added instructions could cancel. Only 3 spill loads a stage were
  removed, and they hit L1.
- **Still to do on the card:** the bit check (`poly_mmq_paths_test`, dump on the E18 build, ref on this one). Then
  the prompt speed (4K) in alternating pairs, with `-DSTRATA_I8M_NO_SPLIT16_IQ3` as the A side.

## E20: a 2-bit screen for the output head's greedy pick (static check, not built, not timed)

- **Why:** the greedy pick reads the whole output head every token: Q4_K, 248,320 × 2048, 286 MB, 1.25 ms with
  `STRATA_POLY_MMVQ_ROWS4=1` (E4), about 8% of a token at 63 tok/s. Only the best row is needed.
- **Idea**, from basalt (`q80_screen`): keep a 2-bit copy of every row, score all rows from the copy, then score
  again from the real head only the rows near the copy's best, and pick the best of those.
- **What was there already:** `draft_head_screen.cu` does exactly this for the drafters (DMTP, DFlash2), with a dp4a
  path for `sm_75`, and it takes Q4_K heads of width 2048. Qwen3.5/3.6's own pick did not use it.
- **Change** (`STRATA_POLY_HEAD_SCREEN`, Qwen3.5/3.6 only, CUDA only):
  - At load, before the expert cache is sized, the head is packed into the 2-bit copy (152 MiB for this model).
  - `=1`: the pick (`eval_picks()`, `window()`, `step_picks()`, up to 32 rows a call) comes from the screen. All rows
    are scored from the copy in one read; every row within 12 logits of the copy's best (up to 8 a 32-row tile,
    128 in all) is scored again from the head in fp32; the best wins, the lower row on a tie.
  - `=check`: the picks stay the full head's, so the output is unchanged. The screen runs beside it, and the engine
    prints `STRATA_POLY_HEAD_SCREEN=check: N picks compared, M differ` when it closes. Slower than both.
  - Off (unset or `0`): nothing is packed or allocated, and every pick is the full head's as before.
- **Not the same bits.** The pick is the full head's when the full head's best row is among the rows scored again.
  Nothing proves that it is: a 2-bit copy's score can be off by more than 12 logits in theory. Also, the rows are
  scored again with fp32 inputs, where the full head uses q8_1 inputs, so two rows that nearly tie can swap.
  `check` measures how often this happens on real text.
- **Expected gain (estimate):** the copy is 159 MB against 286 MB. At the head kernel's 182–230 GB/s that is
  0.7–0.9 ms against 1.25 ms, so 0.35–0.5 ms a token, about 2–3%. The 152 MiB come out of the expert cache, which
  can cost some of that back in expert misses. This is lower than the 0.6–0.7 ms in the first estimate, which did not
  count the copy's scales.
- **Not done here:** this container has no CUDA, so the code was not compiled. The existing kernel test
  (`draft_head_screen_test`) covers the screen itself on random weights.
- **To do on the card:**
  1. Build, then run `draft_head_screen_test`.
  2. A normal writing run with `STRATA_POLY_HEAD_SCREEN=check`, without `--follow` (with `--follow` the pick is not
     made on the card). Read the `differ` line at the end. Any difference changes the text from that token on.
  3. If it says 0 or very close: A/B in alternating pairs, A without the switch, B with `=1`, both with
     `STRATA_POLY_MMVQ_ROWS4=1`. Compare tok/s and VRAM hits.
