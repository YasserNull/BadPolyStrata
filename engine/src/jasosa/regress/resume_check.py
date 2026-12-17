#!/usr/bin/env python3
"""Does --resume-ids / --resume-at reproduce a saved run?  For each question and several K: resume the no-spy run at K
and compare (1) the whole token line with the full run, (2) the logits at step K with the full run's trace: whether the
top-8 ids are equal, the largest absolute difference of their logits, and whether the top-2 order flips.

  python3 engine/src/jasosa/regress/resume_check.py [--model M.gguf] [--experts 1600] [--mode step|batch]
                                                    [--only id,id] [--ks 1,10,50,100,200,300,-5]

K below 0 counts from the end (-5: five tokens before the end).  It needs the build in build-cuda.  The full runs are
made here (STRATA_JASOSA_TRACE, no spy), not read from expected/, so the traces hold the logits.
"""
import argparse, os, re, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def questions():
    out = {}
    for line in open(os.path.join(HERE, "questions.tsv"), encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        out[f[0]] = f[-1]
    return out


def run(args, prompt, trace, resume=None):
    env = dict(os.environ, STRATA_GPU_EXPERTS=str(args.experts), STRATA_JASOSA_TRACE=trace)
    cmd = [args.bin, "--model", args.model, "--prompt", prompt, "--max-new", "4096"]
    if resume:
        cmd += ["--resume-ids", resume[0], "--resume-at", str(resume[1])]
        cmd += ["--resume-mode", args.mode]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", cwd=ROOT)
    if p.returncode != 0:
        sys.exit("strata-poly failed:\n" + p.stderr[-600:])
    return p.stdout.splitlines()[0].strip().split(","), p.stderr


def top_of(args, trace, step):
    out = subprocess.run([args.tool, "show", trace], capture_output=True, text=True, errors="replace").stdout
    for line in out.splitlines():
        m = re.match(r"step (\d+) .* top (.*)$", line)
        if m and int(m.group(1)) == step:
            return [(int(a), float(b)) for a, b in re.findall(r"(\d+)\(([-\d.eE+]+)\)", m.group(2))]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.expanduser("~/qwen3.6_mini-lododo.gguf"))
    ap.add_argument("--experts", type=int, default=1600)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build-cuda", "strata-poly"))
    ap.add_argument("--tool", default=os.path.join(ROOT, "build-cuda", "jasosa_tool"))
    ap.add_argument("--mode", default="step", choices=["batch", "step"])
    ap.add_argument("--only", default="q1,q5,q6,q7,omar54,yusuf")
    ap.add_argument("--ks", default="1,10,50,100,200,300,-5")
    args = ap.parse_args()
    qs = questions()
    print(f"resume mode: {args.mode}, STRATA_GPU_EXPERTS={args.experts}")
    print(f"{'q':8s}{'K':>5s}{'tokens':>7s} {'same text':>10s}{'1st diff':>9s}  {'top8 ids':>9s}{'max |dlogit|':>13s}  top-2 order")
    total = diverged = flips = idsdiff = 0
    with tempfile.TemporaryDirectory() as tmp:
        for qid in args.only.split(","):
            full_trace = os.path.join(tmp, qid + ".jstr")
            full, _ = run(args, qs[qid], full_trace)
            idsfile = os.path.join(tmp, qid + ".ids")
            open(idsfile, "w").write(",".join(full) + "\n")
            for k in [int(x) for x in args.ks.split(",")]:
                k = len(full) + k if k < 0 else k
                if not 0 < k < len(full):
                    continue
                rtrace = os.path.join(tmp, f"{qid}_{k}.jstr")
                res, err = run(args, qs[qid], rtrace, (idsfile, k))
                assert f"resumed at {k}" in err, "no 'resumed at' line on stderr"
                same = res == full
                d = next((i for i, (a, b) in enumerate(zip(res, full)) if a != b), None if len(res) == len(full) else min(len(res), len(full)))
                a, b = top_of(args, full_trace, k), top_of(args, rtrace, 0)
                ids_eq = [x for x, _ in a] == [x for x, _ in b]
                bd = dict(b)
                md = max(abs(v - bd[i]) for i, v in a if i in bd) if a and b else float("nan")
                flip = a[0][0] != b[0][0] or a[1][0] != b[1][0]
                total += 1; diverged += not same; flips += flip; idsdiff += not ids_eq
                print(f"{qid:8s}{k:5d}{len(full):7d} {'yes' if same else 'NO':>10s}{str(d) if d is not None else '-':>9s}  {'equal' if ids_eq else 'DIFFER':>9s}{md:13.4f}  {'FLIPS' if flip else 'same'}")
    print(f"\n{total} resumes: {diverged} with other text, {idsdiff} with other top-8 ids at step K, {flips} with another top-2 order")
    return 0


if __name__ == "__main__":
    sys.exit(main())
