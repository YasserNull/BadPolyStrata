"""NVQ2 expert files (the qwen4-phone pack's .nvq), read in plain Python from the format alone.

This is a second reader, written apart from the engine's (engine/src/poly/nvq2.cpp): `poly_nvq2_test --fixture`
checks that both give the same weights, bit for bit.  The pack tool (qwen4_phone_pack.py) also uses it to check a
downloaded file's header.  No code of the qwen4-phone project is used; the format is the one its pack documents:

    char magic[4] = "NVQ2"; u32 version = 1; u32 n_layer; u32 n_expert
    n_layer * 3 entries (gate, up, down): u32 rows; u32 cols; u64 offset; u64 bytes_per_expert
    at offset: n_expert blobs, each 512 bytes of codebooks (16 books of 16 int8 coordinate-0 values, then 16 int8
    coordinate-1 values) and rows rows of: fp16 D | cols/64 meta bytes (low nibble s, high nibble book) | cols/4 codes
    chunk c, code byte j, lo = code & 15, hi = code >> 4, k = D * (s + 1):
        w[64c+j] = k * c0[lo]   w[64c+16+j] = k * c1[lo]   w[64c+32+j] = k * c0[hi]   w[64c+48+j] = k * c1[hi]

    python terminal/tools/nvq2_ref.py info FILE
    python terminal/tools/nvq2_ref.py fixture DIR      # DIR/fixture.nvq and DIR/expected.bin for poly_nvq2_test
"""
from __future__ import annotations

import os
import random
import struct
import sys
from pathlib import Path
from typing import NamedTuple

MAGIC = b"NVQ2"
BOOK_BYTES = 512
HEADER = 16
ENTRY = 24
WHICH = ("gate", "up", "down")


def row_bytes(cols: int) -> int:
    return 2 + cols // 64 + cols // 4


def matrix_bytes(rows: int, cols: int) -> int:
    return BOOK_BYTES + rows * row_bytes(cols)


class Entry(NamedTuple):
    rows: int
    cols: int
    offset: int
    expert_bytes: int


class Header(NamedTuple):
    n_layer: int
    n_expert: int
    entries: list          # [layer][which] -> Entry


def read_header(path) -> Header:
    """The header and every entry, checked against the file's size; ValueError says what is wrong."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as f:
        head = f.read(HEADER)
        if len(head) < HEADER:
            raise ValueError(f"{path.name}: too short for an NVQ2 header ({size} bytes)")
        magic, version, n_layer, n_expert = struct.unpack("<4sIII", head)
        if magic != MAGIC:
            raise ValueError(f"{path.name}: not an NVQ2 file")
        if version != 1:
            raise ValueError(f"{path.name}: NVQ2 version {version}, this reader takes version 1")
        if not 0 < n_layer <= 4096 or not 0 < n_expert <= 65536:
            raise ValueError(f"{path.name}: bad counts ({n_layer} layers, {n_expert} experts)")
        table = f.read(n_layer * 3 * ENTRY)
    if len(table) < n_layer * 3 * ENTRY:
        raise ValueError(f"{path.name}: too short for its {n_layer} layers' entries")
    entries = []
    for il in range(n_layer):
        row = []
        for w in range(3):
            e = Entry(*struct.unpack_from("<IIQQ", table, (il * 3 + w) * ENTRY))
            at = f"{path.name}: layer {il} {WHICH[w]}"
            if e.rows == 0 or e.cols == 0 or e.cols % 256:
                raise ValueError(f"{at}: {e.rows} x {e.cols}, the inputs must be a whole number of 256")
            if e.expert_bytes != matrix_bytes(e.rows, e.cols):
                raise ValueError(f"{at}: {e.expert_bytes} bytes an expert, the format gives {matrix_bytes(e.rows, e.cols)}")
            if e.offset < HEADER + n_layer * 3 * ENTRY or e.offset + n_expert * e.expert_bytes > size:
                raise ValueError(f"{at}: its experts do not fit the file's {size} bytes")
            row.append(e)
        entries.append(row)
    return Header(n_layer, n_expert, entries)


def dequant_row(blob: bytes, row: int, cols: int) -> list:
    """Row `row` of one expert matrix (`blob`: its codebooks and rows) as Python floats.  Every weight is exact in
    float32: D has 11 significant bits, (s + 1) * code at most 11 more."""
    books = struct.unpack_from("<512b", blob, 0)
    at = BOOK_BYTES + row * row_bytes(cols)
    (d,) = struct.unpack_from("<e", blob, at)
    nch = cols // 64
    meta = blob[at + 2: at + 2 + nch]
    codes = blob[at + 2 + nch: at + row_bytes(cols)]
    w = [0.0] * cols
    for c in range(nch):
        k_s = (meta[c] & 15) + 1
        b = meta[c] >> 4
        c0 = books[32 * b: 32 * b + 16]
        c1 = books[32 * b + 16: 32 * b + 32]
        for j in range(16):
            code = codes[16 * c + j]
            lo, hi = code & 15, code >> 4
            w[64 * c + j] = d * k_s * c0[lo]
            w[64 * c + 16 + j] = d * k_s * c1[lo]
            w[64 * c + 32 + j] = d * k_s * c0[hi]
            w[64 * c + 48 + j] = d * k_s * c1[hi]
    return w


def expert_blob(path, header: Header, layer: int, which: int, expert: int) -> bytes:
    e = header.entries[layer][which]
    with Path(path).open("rb") as f:
        f.seek(e.offset + expert * e.expert_bytes)
        return f.read(e.expert_bytes)


def write(path, n_layer: int, n_expert: int, n_embd: int, n_ff: int, seed: int = 1) -> None:
    """A file of random experts in the format: books over the whole int8 range, scales of either sign."""
    rng = random.Random(seed)
    blobs, entries = [], []
    at = HEADER + n_layer * 3 * ENTRY
    for _ in range(n_layer):
        for w in range(3):
            rows, cols = (n_embd, n_ff) if w == 2 else (n_ff, n_embd)
            per = matrix_bytes(rows, cols)
            entries.append(struct.pack("<IIQQ", rows, cols, at, per))
            for _ in range(n_expert):
                blob = bytearray(rng.getrandbits(8) for _ in range(BOOK_BYTES))
                for _ in range(rows):
                    d = rng.choice((-1, 1)) * rng.uniform(0.0005, 0.02)
                    blob += struct.pack("<e", d)
                    blob += bytes(rng.getrandbits(8) for _ in range(row_bytes(cols) - 2))
                blobs.append(bytes(blob))
                at += per
    with Path(path).open("wb") as f:
        f.write(struct.pack("<4sIII", MAGIC, 1, n_layer, n_expert))
        for e in entries:
            f.write(e)
        for b in blobs:
            f.write(b)


def fixture(out_dir, seed: int = 7) -> int:
    """DIR/fixture.nvq and DIR/expected.bin: {u32 layer, which, expert, row, cols float32} for a few rows of every
    matrix.  Returns the number of rows written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fixture.nvq"
    write(path, n_layer=2, n_expert=3, n_embd=512, n_ff=256, seed=seed)
    h = read_header(path)
    n = 0
    with (out / "expected.bin").open("wb") as f:
        for il in range(h.n_layer):
            for w in range(3):
                e = h.entries[il][w]
                for ex in range(h.n_expert):
                    blob = expert_blob(path, h, il, w, ex)
                    for r in (0, 1, e.rows - 1):
                        f.write(struct.pack("<4I", il, w, ex, r))
                        f.write(struct.pack(f"<{e.cols}f", *dequant_row(blob, r, e.cols)))
                        n += 1
    return n


def main(argv: list) -> int:
    if len(argv) == 2 and argv[0] == "info":
        h = read_header(argv[1])
        e0 = h.entries[0]
        per = sum(e.expert_bytes for e in e0)
        print(f"{argv[1]}: NVQ2, {h.n_layer} layers, {h.n_expert} experts a layer, {per:,} bytes an expert "
              f"(gate {e0[0].rows}x{e0[0].cols}, up {e0[1].rows}x{e0[1].cols}, down {e0[2].rows}x{e0[2].cols})")
        return 0
    if len(argv) == 2 and argv[0] == "fixture":
        n = fixture(argv[1])
        print(f"wrote {os.path.join(argv[1], 'fixture.nvq')} and expected.bin ({n} rows)")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
