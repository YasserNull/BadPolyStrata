# Qwen4-35B-A3B: the qwen4-phone pack (2-bit NVQ2 experts)

Back to [qwen4.md](qwen4.md)

> **Status: experimental and opt-in.** The code is tested only with small made-up files. Nobody has run the real pack
> on `strata-poly` yet, so there are no speed or quality numbers on this engine. See [What was checked](#what-was-checked).

## What it is

[qwen4-phone](https://github.com/off-grid-ai/qwen4-phone) by off-grid-ai runs Qwen4-35B-A3B on an Android phone with
12 GB of RAM. Its model pack is `qwen4-35b-a3b-nvq2-r13`, on Hugging Face as
[off-grid-ai/qwen4-35b-a3b-phone](https://huggingface.co/off-grid-ai/qwen4-35b-a3b-phone). The pack keeps the routed
experts in a 2-bit format of its own, NVQ2: all 256 experts of the 40 layers in one file of 8,635,026,256 bytes.

`strata-poly` can now read that pack on a PC, so you can try the same model files. Two new options do it:

- `--nvq-experts FILE.nvq`: the routed experts come from the NVQ2 file, not from the GGUF.
- `--dense-gguf A,B,C`: tensors in these GGUF files replace the model's own. For each tensor, the first file in the list
  that has it wins.

Both are off unless you pass them. Without them, nothing changes.

## Where it runs

The NVQ2 experts run on the CPU. There is no GPU code for NVQ2 yet, so `--nvq-experts` also does what
`--no-gpu-experts` does: the graphics card keeps no routed experts. It still runs the rest of the model (attention,
DeltaNet, the shared expert and the router).

The CPU code uses AVX2 when the CPU has it, and plain C++ when it does not. Both give the same bits.

These options work on experts in GGUF types, so `strata-poly` refuses them with `--nvq-experts`: `--cold-lut`,
`--cold-q2-lut`, `--expert-gpu`, `--layer-split` and `--lock-experts`. `--nvq-experts` works only with a `qwen4exp`
model.

## Files

`terminal/tools/qwen4_phone_pack.py` downloads the five files `strata-poly` reads. It checks each one against the
SHA-256 in the pack's manifest (`pack/manifest.json` in the qwen4-phone repository). The byte sizes below are from the
pack's own docs (`docs/PIPELINE.md` there). They do not give the size of `trunk-slim.gguf`.

| File | Bytes | What it is |
| --- | ---: | --- |
| `trunk-slim.gguf` | not given | The rest of the model: token table, output head, attention, DeltaNet, the shared expert, and the PLE n-gram table (IQ4_NL, about 11.5 GB by the pack's docs) |
| `qwen4-experts-nvq2-v3hi.nvq` | 8,635,026,256 | The routed experts, NVQ2 |
| `router-e256.gguf` | 83,888,768 | The router for all 256 experts (F32). The trunk was cut to 192 experts, so its own router is not used |
| `d4-hc.gguf` | 190,229,152 | The hyper-connection matrices, IQ4_NL |
| `d-qkv-iq4.gguf` | 424,675,360 | DeltaNet's `attn_qkv_gate`, IQ4_NL |

The pack's README gives about 24 GB for the whole pack. These files are left out:

- `dense-qkv.gguf` and `mtp2-exp-q2r.gguf`: they use types only the phone's engine has (its Q4S and Q2R). On the phone
  too, `d-qkv-iq4.gguf` takes the place of `dense-qkv.gguf`.
- `nord-mtp-h4s300.gguf` and `nord-draft-vocab.bin`: the phone's draft head. It is not wired here, so the run config
  passes `--no-draft`.
- `nvq-rank-chat.bin`: the phone's list of which experts to keep in RAM. On a PC the system's file cache does this.
- The picture files (`mmproj-qwen4.gguf`, `vocab-qwen4.gguf`, `nordvis-android`).

## Steps

1. Build `strata-poly` from this version. Older builds and the ready-made engines do not have `--nvq-experts`. For a
   GTX 16 card (sm_75) the build is in [GTX16_CHANGES.md](../GTX16_CHANGES.md#build). Add `-DSTRATA_ENABLE_CUDA=ON` to
   its first line.
2. Download and check the pack:

   ```bash
   python terminal/tools/qwen4_phone_pack.py download ~/qwen4-phone
   python terminal/tools/qwen4_phone_pack.py check ~/qwen4-phone
   ```

   A stopped download goes on from where it stopped. A file whose SHA-256 is wrong is renamed `.bad`. `check` reads
   every byte again (`--fast` checks only that the files are there). Then it reads the headers: the NVQ2 shape
   (40 layers, 256 experts, 2,048 by 512), the trunk's architecture and sizes, and the router's shape.
3. Write the run config:

   ```bash
   python terminal/tools/qwen4_phone_pack.py config ~/qwen4-phone --exe PATH/TO/strata-poly
   ```

   If setup already installed a Qwen4 model, `--like strata-qwen4-<model>.json` (in PolyStrata's folder) takes the
   library folders, GPU and API key settings from it. `--exe` still picks the program. `config` runs
   `strata-poly --help` first and stops if the program has no `--nvq-experts`.

   Options: `--ctx` (context length, default 8192), `--ple direct|mmap`, `--port` (default 8095), and
   `--tokenizer-from FILE.gguf` if the trunk has no tokenizer (any Unsloth Qwen4-35B-A3B GGUF's first file has one).
   `--ple direct` (the default) reads the 11.5 GB n-gram table from the disk a row at a time, which leaves the RAM to
   the experts.
4. Start the server with the command `config` prints:

   ```bash
   python terminal/serve/server.py --engine strata --config ~/qwen4-phone/strata-qwen4-phone.json --port 8095
   ```

The engine's arguments are in the config's `args`: `--model trunk-slim.gguf --nvq-experts qwen4-experts-nvq2-v3hi.nvq
--dense-gguf router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf --max-context 8192 --no-draft --ple-direct`.

## Memory

Not measured. What is known: the expert file is 8.6 GB, and the system maps it and keeps the parts it reads in its file
cache. Each token reads 8 experts in each of the 40 layers. That is 40 × 8 × 843,264 bytes, about 270 MB a token
(arithmetic, not a measurement). The experts a token needs and the RAM does not hold come from the disk, which is much
slower.

## Differences from the phone

- **8 experts a token**: `strata-poly` uses the trunk's `expert_used_count`, which is 8 for Qwen4-35B-A3B (not
  read from `trunk-slim.gguf` itself yet). The phone uses 4 (`NORD_TOPK=4`) to go faster. The pack's README
  gives these scores, measured by off-grid-ai on their setup, not by us: GSM8K 93.0 with 8 experts and 80.6 with 4;
  the full Q8_0 model gets 97.2.
- **No draft head**, as said above.
- **No hot-expert list.** The phone copies the hottest 192 experts of each layer into reserved memory. Here the
  system's file cache decides.

## The format

An NVQ2 file starts with `NVQ2`, a version (1), the layer count and the expert count. Then come 3 entries a layer
(gate, up, down): rows, columns, the file offset and the bytes of one expert. Each expert starts with 16 codebooks of
2 × 16 int8 values. Each row is a 16-bit float scale, then one byte for each 64 values (a 4-bit scale step and a
4-bit codebook number), then a 4-bit index for each pair of values (2 bits a value). The products round the input to 8 bits per 256 values first (like Q8_K).

The code is in `engine/src/poly/nvq2.hpp`, `nvq2.cpp` and `nvq2_avx2.cpp`. A separate reader in Python is in
`terminal/tools/nvq2_ref.py`. The qwen4-phone repository has no license file, so none of its code is copied. This code
was written from the format's description.

## What was checked

On Linux x86-64, in a container with no GPU (CUDA 12.6 compiler, sm_75 target, no card to run it on):

- `poly_nvq2_test` passes, with AVX2 and with `STRATA_FORCE_ISA=sse` (plain C++). It covers:
  - the file reader, on a good file, 10 bad ones and a missing one;
  - the products against a float64 reference;
  - AVX2 against plain C++, bit for bit, for 1 to 8 rows;
  - the experts path against a one-thread reference, bit for bit, on 1, 3 and 8 threads.
- The Python reader writes a file, and the C++ reader decodes the same 54 rows to the same bits.
- Four planted bugs each made the test fail: a swapped AVX2 half, the gate read as up, a wrong high nibble, and a
  dropped router weight.
- `terminal/tools/test_qwen4_phone_pack.py`: 18 tests of `download`, `check` and `config`, on toy files.
- The full `strata-poly` CUDA build links. The real program:
  - refuses `--nvq-experts` on a model that is not `qwen4exp`;
  - refuses a missing file;
  - opens a good NVQ2 file;
  - refuses `--cold-lut` and `--lock-experts` with it.

Not checked:

- the real pack (it could not be downloaded there);
- any run on a GPU;
- speed;
- output quality on this engine;
- whether `trunk-slim.gguf` has a tokenizer;
- the HIP, SYCL and Metal builds (their build files list the new code, but they were not built).

`poly_cpu_x4_test` fails in that build with and without this change: two of its IQ2_XS and IQ3_S multi-row checks
differ. It is not from this change.
