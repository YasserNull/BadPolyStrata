"""Tests for nvq2_ref.py and qwen4_phone_pack.py, without the pack, a GPU or the network.

    python terminal/tools/test_qwen4_phone_pack.py
    POLY_NVQ2_TEST=engine/build/poly_nvq2_test python terminal/tools/test_qwen4_phone_pack.py   # + the C++ reader
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nvq2_ref  # noqa: E402
import qwen4_phone_pack as pack  # noqa: E402


class NvqRef(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.nvq"
            nvq2_ref.write(p, n_layer=2, n_expert=3, n_embd=512, n_ff=256, seed=3)
            h = nvq2_ref.read_header(p)
            self.assertEqual((h.n_layer, h.n_expert), (2, 3))
            g, u, dn = h.entries[1]
            self.assertEqual((g.rows, g.cols, u.rows, u.cols, dn.rows, dn.cols), (256, 512, 256, 512, 512, 256))
            self.assertEqual(g.expert_bytes, 512 + 256 * (2 + 8 + 128))
            self.assertEqual(p.stat().st_size, dn.offset + 3 * dn.expert_bytes)

    def test_positions(self):
        # book 2: coordinate 0 is 10..25, coordinate 1 is -1..-16; the rest of the books are zero
        books = bytearray(512)
        books[64:80] = bytes(range(10, 26))
        books[80:96] = struct.pack("<16b", *range(-1, -17, -1))
        cols = 256
        row = bytearray(struct.pack("<e", 0.5))
        row += bytes([0x23] * 4)                       # scale 3 (so 4), book 2, for each of the 4 chunks
        row += bytes((j % 16) | ((15 - j % 16) << 4) for j in range(64))   # lo = j, hi = 15 - j
        w = nvq2_ref.dequant_row(bytes(books) + bytes(row), 0, cols)
        k = 0.5 * 4
        for c in range(4):
            for j in range(16):
                self.assertEqual(w[64 * c + j], k * (10 + j))
                self.assertEqual(w[64 * c + 16 + j], k * (-1 - j))
                self.assertEqual(w[64 * c + 32 + j], k * (10 + 15 - j))
                self.assertEqual(w[64 * c + 48 + j], k * (-1 - (15 - j)))

    def test_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.nvq"
            nvq2_ref.write(p, n_layer=1, n_expert=2, n_embd=256, n_ff=256)
            good = p.read_bytes()
            cases = [
                (b"NVQ3" + good[4:], "not an NVQ2 file"),
                (good[:4] + struct.pack("<I", 2) + good[8:], "version 2"),
                (good[:10], "too short"),
                (good[:40], "entries"),
                (good[:-1], "do not fit"),
                (good[:16 + 16] + struct.pack("<Q", 1) + good[16 + 24:], "bytes an expert"),
            ]
            for data, what in cases:
                p.write_bytes(data)
                with self.assertRaises(ValueError) as cm:
                    nvq2_ref.read_header(p)
                self.assertIn(what, str(cm.exception))

    @unittest.skipUnless(os.environ.get("POLY_NVQ2_TEST"), "POLY_NVQ2_TEST: the built poly_nvq2_test")
    def test_cpp_reader_agrees(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertGreater(nvq2_ref.fixture(d), 0)
            r = subprocess.run([os.environ["POLY_NVQ2_TEST"], "--fixture", d], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("same bits", r.stdout)


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, length: int | None = None):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class Fetch(unittest.TestCase):
    BODY = bytes(range(256)) * 40

    def test_whole_and_resumed(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "f.bin"
            seen = []

            def opener(req, timeout):
                seen.append(req.get_header("Range"))
                start = int(req.get_header("Range")[6:-1]) if req.get_header("Range") else 0
                return FakeResponse(self.BODY[start:], status=206 if start else 200)

            pack.fetch("https://example.invalid/f", dest, opener=opener, chunk=1000, say=lambda *_: None)
            self.assertEqual(dest.read_bytes(), self.BODY)
            dest.unlink()
            (Path(d) / "f.bin.part").write_bytes(self.BODY[:3000])   # a stopped run's part
            pack.fetch("https://example.invalid/f", dest, opener=opener, chunk=1000, say=lambda *_: None)
            self.assertEqual(dest.read_bytes(), self.BODY)
            self.assertEqual(seen, [None, "bytes=3000-"])

    def test_range_ignored_starts_again(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "f.bin"
            (Path(d) / "f.bin.part").write_bytes(b"x" * 500)
            pack.fetch("https://example.invalid/f", dest, opener=lambda req, timeout: FakeResponse(self.BODY, status=200), chunk=777,
                       say=lambda *_: None)
            self.assertEqual(dest.read_bytes(), self.BODY)

    def test_whole_part_416(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "f.bin"
            (Path(d) / "f.bin.part").write_bytes(self.BODY)

            def opener(req, timeout):
                raise urllib.error.HTTPError("u", 416, "range", {}, None)

            pack.fetch("https://example.invalid/f", dest, opener=opener, say=lambda *_: None)
            self.assertEqual(dest.read_bytes(), self.BODY)

    def test_short_body_fails(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "f.bin"
            with self.assertRaises(OSError):
                pack.fetch("https://example.invalid/f", dest, opener=lambda req, timeout: FakeResponse(self.BODY[:100], length=len(self.BODY)),
                           say=lambda *_: None)
            self.assertFalse(dest.exists())
            self.assertEqual((Path(d) / "f.bin.part").stat().st_size, 100)   # kept for the next run


class Download(unittest.TestCase):
    def test_hash_checked(self):
        good, bad = b"good bytes", b"other bytes"
        files = {"a.gguf": hashlib.sha256(good).hexdigest()}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(pack, "FILES", files):
            pack.download(Path(d), opener=lambda req, timeout: FakeResponse(good), say=lambda *_: None)
            self.assertEqual((Path(d) / "a.gguf").read_bytes(), good)
            calls = []
            pack.download(Path(d), opener=lambda req, timeout: calls.append(1), say=lambda *_: None)
            self.assertEqual(calls, [])   # already there: not fetched again
            (Path(d) / "a.gguf").unlink()
            with self.assertRaises(ValueError) as cm:
                pack.download(Path(d), opener=lambda req, timeout: FakeResponse(bad), say=lambda *_: None)
            self.assertIn("SHA-256", str(cm.exception))
            self.assertTrue((Path(d) / "a.gguf.bad").exists())
            self.assertFalse((Path(d) / "a.gguf").exists())


def fake_pack(d: Path, tokenizer: bool = True, router_experts: int = 4, arch: str = "qwen4exp",
              meta: dict | None = None) -> None:
    """A pack of the right files at a toy size: 2 layers of 4 experts, 256 wide (the module's sizes patched)."""
    import numpy as np
    from gguf_writer import GGUFWriter
    nvq2_ref.write(d / pack.EXPERTS, n_layer=2, n_expert=4, n_embd=256, n_ff=256)
    w = GGUFWriter()
    w.add("general.architecture", arch)
    w.add("qwen4exp.expert_count", 3, "u32")
    keys = {"block_count": 3, "nextn_predict_layers": 1, "embedding_length": 256, "expert_feed_forward_length": 256}
    keys.update(meta or {})
    for k, v in keys.items():
        if v is not None:
            w.add("qwen4exp." + k, v, "u32")
    if tokenizer:
        w.add("tokenizer.ggml.tokens", ["a", "b"])
    w.add_f32("token_embd.weight", np.zeros((2, 256), np.float32))
    w.write(d / pack.TRUNK)
    r = GGUFWriter()
    r.add("general.architecture", arch)
    r.add_f32("blk.0.ffn_gate_inp.weight", np.zeros((256, router_experts), np.float32))
    r.write(d / "router-e256.gguf")
    for n in ("d4-hc.gguf", "d-qkv-iq4.gguf"):
        x = GGUFWriter()
        x.add("general.architecture", arch)
        x.add_f32("blk.0.hc_attn_up.weight", np.zeros((1, 256), np.float32))
        x.write(d / n)


TOY = dict(N_LAYER=2, N_EXPERT=4, N_EMBD=256, N_FF=256)


class Check(unittest.TestCase):
    def test_good_pack(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
            fake_pack(Path(d))
            files = {n: pack.sha256(Path(d) / n) for n in pack.FILES}
            with mock.patch.object(pack, "FILES", files):
                found = pack.check(Path(d), say=lambda *_: None)
            self.assertEqual(found["arch"], "qwen4exp")
            self.assertTrue(found["tokenizer"])
            self.assertEqual(found["expert_count"], 3)
            self.assertEqual(found["trunk_experts"], 0)

    def test_problems_named(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
            fake_pack(Path(d))
            with self.assertRaises(ValueError) as cm:   # the real hashes: the toy files are not the pack's
                pack.check(Path(d), say=lambda *_: None)
            self.assertIn("SHA-256", str(cm.exception))
            (Path(d) / "d4-hc.gguf").unlink()
            with self.assertRaises(ValueError) as cm:
                pack.check(Path(d), fast=True, say=lambda *_: None)
            self.assertIn("d4-hc.gguf is missing", str(cm.exception))
        for kw, what in ((dict(router_experts=3), "ffn_gate_inp"), (dict(arch="llama"), "not qwen4exp"),
                         (dict(meta={"embedding_length": 512}), "embedding_length is 512"),
                         (dict(meta={"expert_feed_forward_length": None}), "expert_feed_forward_length is None"),
                         (dict(meta={"nextn_predict_layers": 0}), "nextn_predict_layers is 3")):
            with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
                fake_pack(Path(d), **kw)
                with self.assertRaises(ValueError) as cm:
                    pack.check(Path(d), fast=True, say=lambda *_: None)
                self.assertIn(what, str(cm.exception))
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, N_LAYER=40, N_EXPERT=4, N_EMBD=256, N_FF=256):
            fake_pack(Path(d))
            with self.assertRaises(ValueError) as cm:
                pack.check(Path(d), fast=True, say=lambda *_: None)
            self.assertIn("40", str(cm.exception))


class Config(unittest.TestCase):
    def test_engine_args(self):
        p = Path("/p")
        a = pack.engine_args(p, 4096, "direct")
        self.assertEqual(a[a.index("--nvq-experts") + 1], str(p / pack.EXPERTS))
        self.assertEqual(a[a.index("--dense-gguf") + 1].split(","), [str(p / n) for n in pack.DENSE])
        self.assertEqual(a[a.index("--max-context") + 1], "4096")
        self.assertIn("--ple-direct", a)
        self.assertIn("--no-draft", a)
        self.assertIn("--ple-mmap", pack.engine_args(p, 4096, "mmap"))
        # the pack's order, and nothing the engine cannot read
        self.assertEqual(pack.DENSE, ("router-e256.gguf", "d4-hc.gguf", "d-qkv-iq4.gguf"))
        self.assertNotIn("dense-qkv.gguf", " ".join(a))

    def test_no_tokenizer_named(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
            fake_pack(Path(d), tokenizer=False)
            with self.assertRaises(ValueError) as cm:
                pack.config(Path(d), Path("/x/strata-poly"), 4096, "direct", 8095, say=lambda *_: None)
            self.assertIn("--tokenizer-from", str(cm.exception))

    def test_written(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
            fake_pack(Path(d))
            tok = Path(d) / "tokenizer"
            tok.mkdir()
            (tok / "vocab.json").write_text("{}")   # an extracted tokenizer is kept
            out = pack.config(Path(d), Path("/x/strata-poly"), 4096, "mmap", 8099, say=lambda *_: None)
            cfg = json.loads(out.read_text())
            self.assertEqual(cfg["exe"], str(Path("/x/strata-poly")))
            self.assertEqual(cfg["arch"], "qwen4exp")
            self.assertEqual(cfg["tokenizer"], str(tok))
            self.assertEqual(cfg["port"], 8099)
            self.assertEqual(cfg["args"], pack.engine_args(Path(d), 4096, "mmap"))
            self.assertIs(cfg["mtp"], False)   # the server must not turn drafting on (serve/server.py)
            self.assertNotIn("lib_dirs", cfg)

    def test_like(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
            fake_pack(Path(d))
            (Path(d) / "tokenizer").mkdir()
            (Path(d) / "tokenizer" / "vocab.json").write_text("{}")
            setup_cfg = {"exe": "/e/strata-poly.exe", "args": ["--model", "other.gguf"], "lib_dirs": ["/e/cuda"],
                         "cuda": 12, "api_key": "k", "host": "127.0.0.1", "model_name": "qwen4-ud-q4_k_xl",
                         "port": 8095, "mtp": True, "tokenizer": "/t"}
            lp = Path(d) / "strata-qwen4-ud-q4_k_xl.json"
            lp.write_text(json.dumps(setup_cfg))
            like = pack.like_keys(lp)
            self.assertEqual(like, {"exe": "/e/strata-poly.exe", "lib_dirs": ["/e/cuda"], "cuda": 12,
                                    "api_key": "k", "host": "127.0.0.1"})
            out = pack.config(Path(d), Path("/x/strata-poly"), 4096, "direct", 8096, say=lambda *_: None, like=like)
            cfg = json.loads(out.read_text())
            self.assertEqual(cfg["exe"], str(Path("/x/strata-poly")))   # the program given wins
            self.assertEqual((cfg["lib_dirs"], cfg["cuda"], cfg["api_key"]), (["/e/cuda"], 12, "k"))
            self.assertEqual(cfg["args"], pack.engine_args(Path(d), 4096, "direct"))   # not the other model's
            self.assertEqual((cfg["model_name"], cfg["port"], cfg["mtp"]), (pack.MODEL_NAME, 8096, False))
            for text, what in (("not json", "--like"), ('{"args": []}', "no exe"),
                               ('{"exe": "/e/strata.exe"}', "not strata-poly")):
                lp.write_text(text)
                with self.assertRaises(ValueError) as cm:
                    pack.like_keys(lp)
                self.assertIn(what, str(cm.exception))


class EngineKnowsNvq(unittest.TestCase):
    def test_fake_runs(self):
        seen = {}

        def runner(out="", err="", fail=None):
            def run(cmd, **kw):
                seen.update(cmd=cmd, env=kw["env"])
                if fail:
                    raise fail
                return mock.Mock(stdout=out, stderr=err, returncode=2)
            return run
        with tempfile.TemporaryDirectory() as d:
            pack.engine_knows_nvq(Path("/e/strata-poly"), [d, d + "-missing"], run=runner(err="  --nvq-experts PATH"))
            self.assertEqual(seen["cmd"], [str(Path("/e/strata-poly")), "--help"])
            var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            self.assertEqual(seen["env"][var].split(os.pathsep)[0], d)   # the library folder first; a missing one left out
            self.assertNotIn(d + "-missing", seen["env"][var])
        pack.engine_knows_nvq(Path("/e/strata-poly"), run=runner(out="--nvq-experts"))
        with self.assertRaises(ValueError) as cm:
            pack.engine_knows_nvq(Path("/e/strata-poly"), run=runner(out="--model FILE"))
        self.assertIn("no --nvq-experts", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            pack.engine_knows_nvq(Path("/e/strata-poly"), run=runner(fail=OSError("no such file")))
        self.assertIn("cannot run", str(cm.exception))

    @unittest.skipIf(os.name == "nt", "a shell script stands in for the program")
    def test_cli_config(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(pack, **TOY):
            fake_pack(Path(d))
            (Path(d) / "tokenizer").mkdir()
            (Path(d) / "tokenizer" / "vocab.json").write_text("{}")
            for help_text, rc in (("  --nvq-experts PATH", 0), ("  --model FILE", 1)):
                exe = Path(d) / "bin" / "strata-poly"
                exe.parent.mkdir(exist_ok=True)
                exe.write_text(f"#!/bin/sh\necho '{help_text}'\nexit 2\n")
                exe.chmod(0o755)
                lp = Path(d) / "strata-qwen4-x.json"
                lp.write_text(json.dumps({"exe": str(exe), "lib_dirs": [], "cuda": 12}))
                (Path(d) / pack.CONFIG).unlink(missing_ok=True)
                with mock.patch("sys.stdout", new=io.StringIO()), \
                        mock.patch("sys.stderr", new=io.StringIO()):
                    self.assertEqual(pack.main(["config", d, "--like", str(lp)]), rc)
                self.assertEqual((Path(d) / pack.CONFIG).exists(), rc == 0)

    @unittest.skipUnless(os.environ.get("POLY_STRATA_POLY"), "set POLY_STRATA_POLY to a strata-poly build")
    def test_real_engine(self):
        dirs = [x for x in os.environ.get("POLY_LIB_DIRS", "").split(os.pathsep) if x]
        pack.engine_knows_nvq(Path(os.environ["POLY_STRATA_POLY"]), dirs)


if __name__ == "__main__":
    unittest.main()
