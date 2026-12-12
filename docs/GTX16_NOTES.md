# GTX 16 notes: tips, findings, dead ends

What was learned while speeding up Qwen3.6-35B-A3B UD-Q2_K_XL on a GTX 1660 Ti 6 GB with 16 GB of RAM. The numbers are
in [GTX16_BENCHMARKS.md](GTX16_BENCHMARKS.md), the switches in [GTX16_CHANGES.md](GTX16_CHANGES.md).

## Tips for users

- **Close big programs before starting the server.** With other apps holding RAM (ollama, a browser with many tabs)
  the PC swaps, the file cache shrinks and writing gets slower. Runs on a busy PC were around 50 tok/s, on a quiet
  one 58–65.
- **Keep `--tail-skip 0`.** Skipping experts makes thinking worse.
- **8 CPU threads is best on a 6-core CPU.** More threads share cores with the engine's main thread, which drives the
  card every layer. Pinning threads to cores made it much slower.
- **The prompt cache works.** A chat that goes on reads only the new message. If every message reads the whole chat
  again, the app changes the start of the prompt (a date or time in the system prompt, or old thinking sent back in
  another form), or the server restarted. Check `cached_tokens` in the reply.
- **The first replies after a start are slower.** The expert cache in VRAM settles over the first few messages.
- **Loading takes about 90 s.** Most of it (about 63 s) copies 7.7 GB of experts into pinned RAM.

## Why the GTX 16 needs its own path

GTX 16 cards (TU116/TU117) are Turing without tensor cores. Code written for tensor cores still runs, but
`mma.sync` is emulated: int8 at 1.8 TOPS and fp16 at 1.1 TFLOPS, against 18 TOPS for `__dp4a` and 4.5 TFLOPS for plain
fp32. So on these cards:

- int8 work should use `__dp4a` (the build flag `STRATA_I8M_DOT4_CUDA`)
- half-precision cuBLAS should be fp32 (`STRATA_POLY_BLAS_F32=1`)

## What limits writing speed

1. **Experts that are not in VRAM.** Only 2,950 of 10,240 experts fit (2.8 GiB). They are hit 78–91% of the time. The
   rest run on the CPU from pinned RAM. That is the main reason runs swing between 52 and 83 tok/s.
2. **The CPU expert math.** One expert is about 1 MB. The AVX2 kernels for IQ2_XS and IQ3_XXS unpack a codebook with
   16 table lookups every 128 weights, about 4 GB/s a thread. Eight threads reach 18 GB/s, while the RAM can deliver
   32–39 GB/s.
3. **The card's own work** is about 10–11 ms a token and close to its memory speed for the dense layers.

## Dead ends (measured, not kept)

- **`--cold-lut`** (T-MAC repack of the CPU experts): the experts grew from 7.0 to 9.4 GiB, the PC ran out of RAM and
  writing fell to 3.3 tok/s.
- **Four-row CPU kernels for IQ2_XS and IQ3_XXS** (like the existing IQ4_XS one): identical bits, but IQ2_XS 15%
  slower and IQ3_XXS the same. Sharing the activation loads does not help; the codebook lookups are the cost.
- **`--vram-pool`**: the KV cache was already small at the start, so no room was freed for experts.
- **More threads, pinned threads:** slower (see the table in the benchmarks).
- **`STRATA_GDN_COLS=4`**: changed a token in one run; removed.
- **`STRATA_POLY_ATTN_I8=2`** (values on int8 too): slower than `=1`.

## How to measure on this kind of PC

- **Alternate the runs.** Run A, B, A, B, A, B. GPU boost clocks drop from about 1935 to 1500 MHz as the card warms,
  and expert placement changes between runs.
- **Engine runs are not deterministic** run to run: which experts are in VRAM decides whether an expert runs on the
  card or the CPU, and the two round differently. Do not use token-for-token parity of two engine runs as a bit test.
  For kernels, write a microbenchmark and compare the output files with `cmp`.
- **Quality:** `--follow @tokens.txt --top-probs 8` forces a known continuation and prints the top probabilities for
  each step. Compare top-1 hits and the mean log-probability of the true token against a default run.
- **nsys needs `--cuda-graph-trace=node`** to see decode kernels, which run inside CUDA graphs.
- **Token lists over 128 KB** go in a file: `--tokens @file`.
- **zsh does not split `$VAR`** into words; run loops that pass several options through `bash -c`.
- After an nsys run the model file may have left the page cache; the next run is slow. Throw that run away.

## Ideas not tried yet

- Keep the doorbell's routing on the card but bring back the early upload of predicted experts, so the VRAM hit rate
  does not drop from about 88% to 80%.
- Lower `--vram-reserve-mib` from 512 to 256 to fit about 9% more experts (some risk when the desktop needs VRAM).
- A CPU expert format that is cheaper to unpack, without growing the experts in RAM.
