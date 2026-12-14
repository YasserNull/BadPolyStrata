#!/usr/bin/env python3
"""Run the qwen4-phone model pack on strata-poly: Qwen4-35B-A3B with its routed experts in 2-bit NVQ2.

The pack is the one https://github.com/off-grid-ai/qwen4-phone runs on Android phones (pack qwen4-35b-a3b-nvq2-r13,
Hugging Face off-grid-ai/qwen4-35b-a3b-phone).  strata-poly reads five of its files: the trunk GGUF, the NVQ2 experts
(--nvq-experts, computed on the CPU) and three dense GGUFs that take the trunk's tensors' place (--dense-gguf).  How
it runs and what it was measured on: docs/models/qwen4-phone.md.

    python terminal/tools/qwen4_phone_pack.py download DIR        # 5 files, the NVQ2 experts alone 8.6 GB; a stopped one goes on
    python terminal/tools/qwen4_phone_pack.py check DIR [--fast]  # SHA-256 (--fast: sizes) and the files' headers
    python terminal/tools/qwen4_phone_pack.py config DIR (--exe PATH/strata-poly | --like strata-qwen4-....json)
        [--ctx 8192] [--ple direct|mmap]
        # writes DIR/tokenizer and DIR/strata-qwen4-phone.json, and prints the server's command line
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nvq2_ref  # noqa: E402

PACK_REPO = "off-grid-ai/qwen4-35b-a3b-phone"
PACK_URL = f"https://huggingface.co/{PACK_REPO}/resolve/main"
# What strata-poly reads, with the SHA-256 the pack's manifest gives (pack/manifest.json of the qwen4-phone repository,
# pack qwen4-35b-a3b-nvq2-r13).  The download is not pinned to a commit: a file the pack changes fails the check.
FILES = {
    "trunk-slim.gguf": "0cefc2cb346852a1e694b6333670d3e0afee85253728286ac26460ed98327873",
    "qwen4-experts-nvq2-v3hi.nvq": "da952de1b3d184cc645ccda35a4991c098fe526ae3b953b032356faa0e746871",
    "router-e256.gguf": "193edf638defdd0fcc010dbd45659c5700b60186fa1c1c18a47ce5bf03a736d5",
    "d4-hc.gguf": "3e73d55435e96eef0873a08bfb07f9cec14b5609523922a214fbde6b48c7bedd",
    "d-qkv-iq4.gguf": "64a4686ae8615c739b8de4f3e9be95d99f07c4f6e9adea5b8b2f6ccd2ee31ae3",
}
TRUNK, EXPERTS = "trunk-slim.gguf", "qwen4-experts-nvq2-v3hi.nvq"
# in the pack's order: for a tensor in several of them, the first wins
DENSE = ("router-e256.gguf", "d4-hc.gguf", "d-qkv-iq4.gguf")
# the pack's other files, and why strata-poly does without them
LEFT_OUT = {
    "dense-qkv.gguf": "attn_qkv_gate in the phone engine's own Q4S type (202); d-qkv-iq4.gguf has the same tensors "
                      "and comes first in the pack's own list",
    "nord-mtp-h4s300.gguf": "the drafting head; its experts are in the phone engine's own Q2R type (200)",
    "mtp2-exp-q2r.gguf": "the drafting head's experts in Q2R (200)",
    "nord-draft-vocab.bin": "the drafting head's vocabulary",
    "mmproj-qwen4.gguf": "pictures: run by the phone's own helper (not checked with strata-poly's vision encoder)",
    "vocab-qwen4.gguf": "the phone's picture helper's vocabulary",
    "nvq-rank-chat.bin": "the phone's expert order for RAM; strata-poly's file cache takes the place",
}
N_LAYER, N_EXPERT, N_EMBD, N_FF = 40, 256, 2048, 512
CONFIG = "strata-qwen4-phone.json"
# What a run config setup wrote for Qwen4 says of how to start its strata-poly: --like copies these keys
LIKE_KEYS = ("exe", "lib_dirs", "cuda", "backend", "hip_ordinal", "gpu", "gpus_asked", "host", "api_key")
MODEL_NAME = "qwen4-35b-a3b-phone-nvq2"


def sha256(path: Path, chunk: int = 1 << 23) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                return h.hexdigest()
            h.update(b)


def fetch(url: str, dest: Path, opener=urllib.request.urlopen, chunk: int = 1 << 23, say=print) -> None:
    """url into dest, through dest.part: a part from a stopped run is continued with a Range request (a server that
    answers 200 to it starts the file again)."""
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    req = urllib.request.Request(url, headers={"User-Agent": "polystrata-qwen4-phone"})
    if have:
        req.add_header("Range", f"bytes={have}-")
    try:
        resp = opener(req, timeout=60)
    except urllib.error.HTTPError as e:
        if e.code == 416 and have:   # the part is already whole
            part.replace(dest)
            return
        raise
    with resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if have and status == 206 else "wb"
        if mode == "wb":
            have = 0
        total = resp.headers.get("Content-Length")
        total = have + int(total) if total and total.isdigit() else None
        next_say = have + (1 << 30)
        with part.open(mode) as f:
            while True:
                b = resp.read(chunk)
                if not b:
                    break
                f.write(b)
                have += len(b)
                if have >= next_say:
                    say(f"  {dest.name}: {have / 1e9:.1f}" + (f" of {total / 1e9:.1f} GB" if total else " GB"))
                    next_say = have + (1 << 30)
    if total is not None and have != total:
        raise OSError(f"{dest.name}: the download stopped at {have:,} of {total:,} bytes; run it again to go on")
    part.replace(dest)


def download(dest_dir: Path, names=None, opener=urllib.request.urlopen, say=print) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for name in names or FILES:
        path = dest_dir / name
        if path.exists() and sha256(path) == FILES[name]:
            say(f"{name}: already here, SHA-256 checked")
            continue
        if path.exists():
            path.replace(path.with_name(name + ".bad"))
            say(f"{name}: the file here has another SHA-256, kept as {name}.bad and downloaded again")
        say(f"{name}: downloading from {PACK_URL}")
        fetch(f"{PACK_URL}/{name}", path, opener=opener, say=say)
        got = sha256(path)
        if got != FILES[name]:
            path.replace(path.with_name(name + ".bad"))
            raise ValueError(f"{name}: SHA-256 {got}, the pack's manifest gives {FILES[name]}: kept as {name}.bad "
                             "(the pack may have changed on Hugging Face)")
        say(f"{name}: done, SHA-256 checked")


def check(pack: Path, fast: bool = False, say=print) -> dict:
    """The files' presence and SHA-256 (fast: only that they are there), then what strata-poly needs of their
    headers.  Returns what it found; ValueError names the first problem."""
    for name in FILES:
        p = pack / name
        if not p.is_file():
            raise ValueError(f"{name} is missing from {pack}: run 'download {pack}'")
        if not fast:
            got = sha256(p)
            if got != FILES[name]:
                raise ValueError(f"{name}: SHA-256 {got}, the pack's manifest gives {FILES[name]}")
    say("files: all there" + ("" if fast else ", SHA-256 checked"))
    h = nvq2_ref.read_header(pack / EXPERTS)
    if (h.n_layer, h.n_expert) != (N_LAYER, N_EXPERT):
        raise ValueError(f"{EXPERTS}: {h.n_layer} layers of {h.n_expert} experts, Qwen4-35B-A3B has {N_LAYER} of {N_EXPERT}")
    for il, (g, u, d) in enumerate(h.entries):
        if (g.rows, g.cols, u.rows, u.cols, d.rows, d.cols) != (N_FF, N_EMBD, N_FF, N_EMBD, N_EMBD, N_FF):
            raise ValueError(f"{EXPERTS}: layer {il}'s matrices are not Qwen4-35B-A3B's")
    say(f"experts: NVQ2, {h.n_layer} layers of {h.n_expert}, "
        f"{sum(e.expert_bytes for e in h.entries[0]):,} bytes an expert")
    from gguf_reader import GGUFFile
    trunk = GGUFFile(pack / TRUNK)
    arch = trunk.metadata.get("general.architecture")
    if arch != "qwen4exp":
        raise ValueError(f"{TRUNK} is a '{arch}' model, not qwen4exp")
    # what strata-poly's load_shape() reads; the experts file must match it (Engine::check_nvq_shape)
    meta = {k[len("qwen4exp."):]: v for k, v in trunk.metadata.items() if k.startswith("qwen4exp.")}
    layers = (meta.get("block_count") or 0) - (meta.get("nextn_predict_layers") or 0)
    for what, got, want in (("embedding_length", meta.get("embedding_length"), N_EMBD),
                            ("expert_feed_forward_length", meta.get("expert_feed_forward_length"), N_FF),
                            ("block_count - nextn_predict_layers", layers, N_LAYER)):
        if got != want:
            raise ValueError(f"{TRUNK}: qwen4exp.{what} is {got}, {EXPERTS} needs {want}")
    found = {
        "arch": arch,
        "expert_count": trunk.metadata.get("qwen4exp.expert_count"),
        "tokenizer": "tokenizer.ggml.tokens" in trunk.metadata,
        "trunk_experts": sum(1 for t in trunk.tensors if "_exps." in t.name),
    }
    router = GGUFFile(pack / "router-e256.gguf")
    gate = next((t for t in router.tensors if t.name == "blk.0.ffn_gate_inp.weight"), None)
    if gate is None or list(gate.shape) != [N_EMBD, N_EXPERT]:
        raise ValueError(f"router-e256.gguf: blk.0.ffn_gate_inp.weight is {gate.shape if gate else 'missing'}, "
                         f"expected [{N_EMBD}, {N_EXPERT}]")
    say(f"trunk: qwen4exp, metadata expert_count {found['expert_count']} (the router and the experts have "
        f"{N_EXPERT}), {'a' if found['tokenizer'] else 'NO'} tokenizer, {found['trunk_experts']} expert tensors of its own")
    return found


def engine_args(pack: Path, ctx: int, ple: str) -> list:
    return ["--model", str(pack / TRUNK), "--nvq-experts", str(pack / EXPERTS),
            "--dense-gguf", ",".join(str(pack / n) for n in DENSE),
            "--max-context", str(ctx), "--no-draft", "--ple-direct" if ple == "direct" else "--ple-mmap"]


def like_keys(path: Path) -> dict:
    """The keys of LIKE_KEYS a run config of strata-poly has (one setup wrote, strata-qwen4-<model>.json)."""
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ValueError(f"--like {path}: {e}") from e
    if not isinstance(cfg, dict) or not cfg.get("exe"):
        raise ValueError(f"--like {path}: not a run config (it has no exe)")
    if Path(str(cfg["exe"])).stem.lower() != "strata-poly":
        raise ValueError(f"--like {path}: it starts {cfg['exe']}, not strata-poly")
    return {k: cfg[k] for k in LIKE_KEYS if k in cfg}


def engine_knows_nvq(exe: Path, lib_dirs=(), run=subprocess.run) -> None:
    """ValueError unless `exe --help` names --nvq-experts: an engine from before it would stop at the option."""
    env = dict(os.environ)
    dirs = [str(d) for d in lib_dirs if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    try:
        r = run([str(exe), "--help"], capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError) as e:
        raise ValueError(f"cannot run {exe} --help: {e}") from e
    if "--nvq-experts" not in (r.stdout or "") + (r.stderr or ""):
        raise ValueError(f"{exe} has no --nvq-experts option (exit code {r.returncode}): it is from before this tool; "
                         "build strata-poly from this version (docs/models/qwen4-phone.md)")


def config(pack: Path, exe: Path, ctx: int, ple: str, port: int, tokenizer_from: Path | None = None,
           say=print, like: dict | None = None) -> Path:
    tok = pack / "tokenizer"
    if not (tok / "vocab.json").is_file():
        src = tokenizer_from or pack / TRUNK
        from gguf_reader import GGUFFile
        if "tokenizer.ggml.tokens" not in GGUFFile(src).metadata:
            raise ValueError(f"{src.name} has no tokenizer: give a Qwen4-35B-A3B GGUF that has one with "
                             "--tokenizer-from FILE (any Unsloth Qwen4-35B-A3B GGUF's first file)")
        import strata_tokenizer
        strata_tokenizer.extract(src, pack)
        say(f"tokenizer: written to {tok} from {src.name}")
    cfg = {"exe": str(exe), "args": engine_args(pack, ctx, ple), "cwd": str(pack), "tokenizer": str(tok),
           "model_name": MODEL_NAME, "display_name": "Qwen4 35B-A3B phone pack (NVQ2 experts)", "arch": "qwen4exp",
           "log": str(pack / "strata-qwen4-phone.log"), "port": port,
           "mtp": False}   # the pack's own draft head is not read: the server must not turn drafting on
    cfg.update({k: v for k, v in (like or {}).items() if k != "exe"})
    out = pack / CONFIG
    out.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    say(f"run config: {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download the five files strata-poly reads, and check their SHA-256")
    d.add_argument("dir", type=Path)
    c = sub.add_parser("check", help="the files' SHA-256 and headers")
    c.add_argument("dir", type=Path)
    c.add_argument("--fast", action="store_true", help="skip the SHA-256 (it reads every byte of the files)")
    g = sub.add_parser("config", help="the tokenizer and a run config for terminal/serve/server.py")
    g.add_argument("dir", type=Path)
    g.add_argument("--exe", type=Path, help="strata-poly (built with --nvq-experts)")
    g.add_argument("--like", type=Path, help="a Qwen4 run config setup wrote (strata-qwen4-<model>.json): its "
                   "strata-poly, library folders, GPU and API key settings (--exe still wins for the program)")
    g.add_argument("--ctx", type=int, default=8192, help="context length (default 8192)")
    g.add_argument("--ple", choices=("direct", "mmap"), default="direct",
                   help="the 11.5 GB n-gram table: read from disk a row at a time (direct, the default: it leaves "
                        "RAM to the experts) or mapped (mmap)")
    g.add_argument("--port", type=int, default=8095)
    g.add_argument("--tokenizer-from", type=Path, help="a GGUF to take the tokenizer from, if the trunk has none")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "download":
            download(a.dir)
            for name, why in LEFT_OUT.items():
                print(f"  not downloaded: {name} ({why})")
        elif a.cmd == "check":
            check(a.dir, fast=a.fast)
        else:
            like = like_keys(a.like) if a.like else {}
            exe = a.exe or (Path(str(like["exe"])) if like.get("exe") else None)
            if exe is None:
                raise ValueError("give --exe PATH/strata-poly, or --like a Qwen4 run config setup wrote")
            if not exe.is_file():
                raise ValueError(f"{exe} is not a file: give the strata-poly program")
            engine_knows_nvq(exe, like.get("lib_dirs") or [])
            check(a.dir, fast=True)
            out = config(a.dir.resolve(), exe.resolve(), a.ctx, a.ple, a.port, a.tokenizer_from, like=like)
            root = HERE.parent
            print("start the server with:")
            print(f"  python {root / 'serve' / 'server.py'} --engine strata --config {out} --port {a.port}")
    except (ValueError, OSError) as e:
        print(f"qwen4_phone_pack: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
