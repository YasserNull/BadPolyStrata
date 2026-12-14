# GTX 16 changes (branch `dev`)

Changes made to run Qwen3.6-35B-A3B UD-Q2_K_XL faster on a GTX 1660 Ti 6 GB (Turing, no tensor cores) with
16 GB of RAM. Every change is a switch. Most are off unless you turn them on, so the default path stays as it was.
The numbers behind each change are in [GTX16_BENCHMARKS.md](GTX16_BENCHMARKS.md). Tips and things that did not
work are in [GTX16_NOTES.md](GTX16_NOTES.md).

## Build

The int8 prompt kernel for cards without tensor cores needs one build flag:

```
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DCMAKE_CXX_FLAGS=-DSTRATA_I8M_DOT4_CUDA -DCMAKE_CUDA_FLAGS=-DSTRATA_I8M_DOT4_CUDA -DSTRATA_BUILD_POLY=ON
cmake --build build --target strata-poly
```

If cmake prints `gpu tests not registered: neither STRATA_ENABLE_CUDA nor STRATA_ENABLE_HIP is on`, add `-DSTRATA_ENABLE_CUDA=ON` to the first line: without it the build has no CUDA.

Without `STRATA_I8M_DOT4_CUDA` the build is the normal one.

## The switches

| Switch | What it does | Default | Use it? |
| --- | --- | --- | --- |
| build flag `STRATA_I8M_DOT4_CUDA` | The int8 prompt kernel uses `__dp4a` (18 TOPS on a 1660 Ti) instead of emulated tensor-core `mma.sync` (1.8 TOPS), and is on by default in that build. | off (flag not set) | Yes, on GTX 16 cards |
| `STRATA_POLY_BLAS_F32=1` | The BLAS path and prompt attention multiply in fp32, not fp16 (fp16 is emulated and slow on GTX 16). | off | Yes |
| `STRATA_GDN_COLS=2` | The GDN (linear attention) scan takes two columns a warp on CUDA. Same bits. | off | Yes |
| `STRATA_POLY_ATTN_I8=1` | Prompt attention scores on the int8 kernel (keys as Q8_0). `=2` also the values; slower, not used. | off | Yes, for long prompts |
| `STRATA_POLY_LANE_SLOTS=1` | The cached experts' decode launches use the lane-slot kernels (Inkling 2 and Qwen4 already did). Same bits. | off | Yes |
| `STRATA_POLY_EMBED_PIN=1` | Copies the token table (333 MiB for this model) into pinned RAM, so writing never waits for the disk. Same bits. | off | Yes, on 16 GB PCs |
| `STRATA_IQ_SLOT_ILP=2\|4\|8` | IQ2_XS decode expert kernel takes 2, 4 or 8 rows of a warp at once. Same bits. | off | Optional: kernel faster, tok/s within noise |
| `STRATA_IQ3_LANES_R=8\|16` | More rows a warp in the IQ3_XXS lanes kernel. Same bits. | off | No clear gain |
| `STRATA_POLY_BELL35=1` | Qwen4's "doorbell" for Qwen3.5/3.6: a token is routed on the GPU and only the experts it lacks go to the host. | off | Being tested, see below |
| `STRATA_POLY_SWAP_NOWAIT=1` | A token starts without waiting for the expert uploads the last token asked for; the ones that landed are used, the rest keep coming. Each kernel's bits are the same, but greedy answers can differ run to run. Prompt reads still wait. | off | Try it: A/B with `ab_engine.py` (below) |
| `STRATA_POLY_HEAD_SCREEN=1\|check` | Qwen3.5/3.6: the greedy pick reads a 2-bit copy of the output head (152 MiB) instead of the whole 286 MB Q4_K head, then scores the best rows again from the head itself. **Not the same bits:** a pick can differ from the full head's. `check` keeps the full head's picks and prints how many would have differed when the engine closes. Costs 152 MiB of VRAM (fewer cached experts). Not yet built or measured on a card ([E20](GTX16_4K_OPTIMIZATION.md#e20-a-2-bit-screen-for-the-output-heads-greedy-pick-static-check-not-built-not-timed)). | off | Run `check` first, then A/B |
| `STRATA_I8M_TRACE=1\|2`, `STRATA_I8M_NJMAX` | Prints the int8 kernel's launch shapes; caps its tile. For debugging. | off | No |

## Kernel changes inside the `STRATA_I8M_DOT4_CUDA` build

`engine/src/kernels/cuda/i8_mma.cuh`, only in that build:

- A stage is split in two halves of 128 values, so shared memory drops to about 60% and two blocks fit on an SM.
  The sums keep the same order: bit-identical output on IQ2_XS, IQ3_XXS, Q5_K and Q6_K.
- `__launch_bounds__` asks for 2 blocks an SM for tiles up to 64 rows.
- A warp takes 8 weight rows × 4 activation rows in one shared-memory pass.
- IQ2_XS's codebook is read from shared memory. The int-to-float uses a magic-number trick. Whole tiles skip the
  row checks.
- Grouped experts use at most 4 tiles of 16 rows (experts with few tokens were 2× slower with bigger tiles).
- Each dp4a chain starts at the magic number (0x4B400000) instead of 0, so the int-to-float needs no add of its
  own. The integer is the same, so the output is the same bits. Not yet measured on a card; see
  [the static check](GTX16_4K_OPTIMIZATION.md#e10-int8-prompt-kernel-the-magic-add-folded-into-the-dp4a-chain-static-check-not-timed).
- Q4_K and Q5_K: a thread reads and holds the header words (and Q5_K's qh) its two sub-blocks share once, not
  twice. Q5_K's 4-tile kernel spills 156 bytes, not 236. Same bits; not yet measured on a card
  ([E11](GTX16_4K_OPTIMIZATION.md#e11-q4_k-and-q5_k-the-shared-header-words-read-once-static-check-not-timed)).
- IQ2_XS and IQ3_XXS: a sub-block's codes are read as 3 aligned words, not four 16-bit pieces, and `d` once for
  both sub-blocks. IQ3_XXS's 4-tile kernel spills 20 bytes (52 after the change above, 24 at first). Same bits;
  not yet measured on a card
  ([E12](GTX16_4K_OPTIMIZATION.md#e12-iq2_xs-and-iq3_xxs-aligned-code-reads-and-a-shared-d-static-check-not-timed)).
- Q8_0, Q6_K and Q3_K: the next stage's weights are shifted into place after the products, not before, so the
  reads no longer stop the warp before the products. Q4_0, IQ4_NL, IQ2_XXS and IQ3_S are read as whole words.
  Spills of all types 816 → 544 bytes. Same bits; not yet measured on a card
  ([E13](GTX16_4K_OPTIMIZATION.md#e13-the-next-stages-reads-no-longer-wait-before-the-products-q8_0-q6_k-q3_k-and-fewer-spills-static-check-not-timed)).
- Q4_K and Q5_K (4 tiles, and Q5_K's 2): the next stage keeps only one sub-block's codes in registers. The header
  and the other codes are read in `put_h`, from L1 after a prefetch. Spills: Q4_K 100 → 12 bytes, Q5_K 156 → 12.
  No spill store left in the loop to wait for memory. Spills of all types 544 → 304 bytes. Same bits; not yet
  measured on a card
  ([E14](GTX16_4K_OPTIMIZATION.md#e14-q4_k-and-q5_k-no-spill-store-waiting-for-the-next-stages-reads-static-check-not-timed)).
- Q6_K and Q3_K (4 tiles): the second sub-block's words are read in `put_h` of the second half, from L1 after a
  prefetch, not held across the first half's products. The same reads, moved. Spills: Q6_K 64 → 0 bytes, Q3_K
  68 → 0. Spills of all types 304 → 172 bytes. Same bits; not yet measured on a card
  ([E15](GTX16_4K_OPTIMIZATION.md#e15-q6_k-and-q3_k-the-second-halfs-words-read-late-static-check-not-timed)).
- IQ2_XXS (4 tiles): the products in 16-value halves, as Q4_K's and Q5_K's. IQ4_XS (4 tiles): d and the scales
  read once for both sub-blocks. Spills: IQ2_XXS 20 → 0 bytes, IQ4_XS 20 → 4. Spills of all types 172 → 136 bytes.
  Same bits; not yet measured on a card
  ([E16](GTX16_4K_OPTIMIZATION.md#e16-iq2_xxs-and-iq4_xs-4-tiles-static-check-not-timed)).
- Q5_1 and IQ3_S (4 tiles): part 1's words read late (as Q6_K's) and the products in 16-value halves, both at once.
  Spills: Q5_1 32 → 0 bytes, IQ3_S 20 → 4. Spills of all types 136 → 88 bytes. 2–4% more instructions, so this may
  not be faster. Same bits; not yet measured on a card
  ([E17](GTX16_4K_OPTIMIZATION.md#e17-q5_1-and-iq3_s-4-tiles-static-check-not-timed)).
- IQ2_XS (4 tiles): part 1's code words and scale byte read late, in `put_h` of the second half, from L1 after a
  prefetch. Spill 12 → 0 bytes; spills of all types 88 → 76. Same bits; not yet measured on a card
  ([E18](GTX16_4K_OPTIMIZATION.md#e18-iq2_xs-4-tiles-part-1-read-late-static-check-not-timed)).
- IQ3_XXS (4 tiles): the products in 16-value halves, as IQ2_XXS's. Spill 20 → 0 bytes; spills of all types
  76 → 56. 2% more instructions. Same bits; not yet measured on a card
  ([E19](GTX16_4K_OPTIMIZATION.md#e19-iq3_xxs-4-tiles-the-products-16-values-at-a-time-static-check-not-timed)).

## Commits

1. `[Engine] GTX 16 prompt speed: dp4a int8 path, fp32 BLAS option`
2. `[Engine] poly: STRATA_GDN_COLS=2 runs the GDN scan two columns a warp on CUDA`
3. `[Engine] poly: drop the STRATA_GDN_COLS=4 path (changed a token)`
4. `[Engine] GTX 16 int8 prompt kernel: half stages, 2 blocks an SM, grouped tiles of 4`
5. `[Engine] poly: STRATA_POLY_ATTN_I8=1 runs prompt attention's scores on the int8 kernel`
6. `[Engine] poly: STRATA_POLY_LANE_SLOTS=1 takes the lane slot kernels for any model`
7. `[Engine] poly: STRATA_POLY_EMBED_PIN=1 keeps the token table in pinned RAM`
8. `[Engine] opt-in: STRATA_IQ_SLOT_ILP=2|4|8 decode expert rows together; STRATA_POLY_BELL35=1 doorbell for Qwen3.6`
9. `[Engine] poly: STRATA_POLY_SWAP_NOWAIT=1 lets a decode token start before the last token's expert swaps land`
10. `[Engine] poly: STRATA_POLY_HEAD_SCREEN=1|check picks the greedy token from a 2-bit screen of the output head`

On this branch, commit 7 needed one hand merge: the engine destructor here also prints pass-graph stats. Both parts
are kept.

## The config used

Environment (`"env"` in `strata-<model>.json`):

```json
{
  "STRATA_ROUTE_TAIL_SKIP": "0",
  "STRATA_IO_PREFETCH": "0",
  "STRATA_POLY_BLAS_F32": "1",
  "STRATA_GDN_COLS": "2",
  "STRATA_POLY_ATTN_I8": "1",
  "STRATA_POLY_LANE_SLOTS": "1",
  "STRATA_POLY_EMBED_PIN": "1"
}
```

Engine arguments: `--max-context 255036 --kv q4_0 --kv-resident 0 --tail-skip 0`, plus the model and the expert
profile.

`--tail-skip` stays 0: skipping the last experts makes thinking worse.

Under test: the same config plus `STRATA_POLY_BELL35=1` and `--defer-rank 0` (see the benchmarks: steadiest in a
small test, but inside the noise).

## How to undo

Remove a switch from `"env"` (or set it to `0`) and restart the server. The build flag only changes the int8 prompt
kernel; a build without it is the normal engine.
