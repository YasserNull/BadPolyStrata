#!/usr/bin/env python3
"""Regression set for the penalty spy (jasosa): the questions in questions.tsv, run without and with both.jssa.

  python3 engine/src/jasosa/regress/run.py [--model M.gguf] [--experts 1600] [--bin build-cuda/strata-poly]
                                           [--only id,id] [--quick] [--save] [--early]

--early stops each run after the answer's first paragraph (--stop-after-answer) and compares it with the beginning of
the saved whole runs.  It saves little (the looping questions run to 4096 either way: 10.8 min against 12 for the set)
and cuts answers that come in a later paragraph (khalid, sara, yusuf, q4, contrast fail their answer regex), so it is
off by default.  --save always runs whole runs.

For each question it runs strata-poly greedy, thinking on, --max-new 4096, with STRATA_GPU_EXPERTS fixed and a
STRATA_JASOSA_TRACE file (thrown away) so the engine takes its one-token-at-a-time path in both runs:
  1. without the spy, and compares the token ids with expected/<id>.ids (a mismatch means the build, the card or the
     expert count differs from the one the baselines came from: meta.json says which; this is not a spy failure);
  2. with the spy (both.jssa) and then again with STRATA_JASOSA_LOOP=24:4 on top (the loop guard: a control and a fixer
     must come out the same as the spy run; a loop question must finish within 4096 tokens with its answer), and checks N (how many tokens the spy acted on) and the final answer.
A control (expect_n 0) must give the same tokens as the run without the spy.  A fixer (expect_n 1) must give the
right answer; spy_text "strict" also keeps its tokens equal to expected/<id>.spy.ids, "answer" only checks the answer
(a fire on a run that was right may change the text).  --quick skips step 1 and compares with the saved baselines.
--save writes expected/ and meta.json from the runs.  Exit code 0 only when every check passed.
The .jssa file is tied to the exact model file; the traces are not kept (1 MB each).
"""
import argparse, json, os, re, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))


def sh(*a):
    try:
        return subprocess.run(a, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except OSError:
        return "unknown"


def current_meta(args):
    gpu = sh("nvidia-smi", "--query-gpu=name", "--format=csv,noheader") or "unknown"
    dirty = "+dirty" if sh("git", "status", "--porcelain", "--untracked-files=no", "engine") else ""
    st = os.stat(args.model)
    return {"STRATA_GPU_EXPERTS": str(args.experts), "gpu": gpu.splitlines()[0] if gpu else "unknown",
            "commit": sh("git", "rev-parse", "--short", "HEAD") + dirty,
            "model": f"{os.path.basename(args.model)} ({st.st_size} bytes)", "max_new": "4096"}


def questions():
    rows = []
    for line in open(os.path.join(HERE, "questions.tsv"), encoding="utf-8"):
        if line.startswith("#") or not line.strip():
            continue
        i, n, mode, rx, lrx, name, prompt = line.rstrip("\n").split("\t")
        rows.append(dict(id=i, n=int(n), mode=mode, rx=rx, lrx=lrx, name=name, prompt=prompt))
    return rows


def run(args, prompt, record, loop=False):
    env = dict(os.environ, STRATA_GPU_EXPERTS=str(args.experts))
    env.pop("STRATA_JASOSA_LOOP", None)
    if loop:
        env["STRATA_JASOSA_LOOP"] = args.loop
    env.pop("STRATA_JASOSA_RUN", None)
    if record:
        env["STRATA_JASOSA_RUN"] = record
    # The engine decodes one token at a time only when a jasosa variable is set; without one it may take another
    # path (MTP windows) with other numbers.  So every run records a trace (thrown away), with or without the spy.
    with tempfile.TemporaryDirectory() as tmp:
        env["STRATA_JASOSA_TRACE"] = os.path.join(tmp, "run.jstr")
        cmd = [args.bin, "--model", args.model, "--prompt", prompt, "--max-new", "4096"]
        if args.early:
            cmd.append("--stop-after-answer")   # stop at the end of the answer's first paragraph
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace", cwd=ROOT)
    if p.returncode != 0:
        sys.exit("strata-poly failed:\n" + p.stderr[-800:])
    ids = p.stdout.splitlines()[0].strip() if p.stdout else ""
    text = p.stdout.split("--- the answer as text ---", 1)[-1].split("--- end ---")[0]
    m = re.search(r"spy acted on (\d+) of (\d+)", p.stderr)
    return ids.split(",") if ids else [], text, (int(m.group(1)) if m else None), p.stderr


def same(run_ids, saved, full):
    """A full run equals the saved ids; an early-stopped one equals their beginning."""
    if saved is None:
        return False
    return run_ids == saved if full else (len(run_ids) <= len(saved) and run_ids == saved[:len(run_ids)])


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def answer_ok(q, text):
    closed = "</think>" in text
    if q["rx"] == "LOOP":
        return not closed, "no answer (loops)" if not closed else "answered but a loop was expected"
    body = text.split("</think>", 1)[1] if closed else text
    ok = re.search(q["rx"], body) is not None
    return ok, ("answer matches /%s/" % q["rx"]) if ok else "answer does not match /%s/" % q["rx"]


def read_ids(path):
    return open(path).read().strip().split(",") if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.expanduser("~/qwen3.6_mini-lododo.gguf"))
    ap.add_argument("--experts", type=int, default=1600)
    ap.add_argument("--bin", default=os.path.join(ROOT, "build-cuda", "strata-poly"))
    ap.add_argument("--record", default=os.path.join(HERE, "both.jssa"))
    ap.add_argument("--only", default="")
    ap.add_argument("--loop", default="24:4", help="STRATA_JASOSA_LOOP for the third run of each question")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--early", action="store_true", help="stop each run after the answer's first paragraph (--stop-after-answer): the saved ids are compared as a prefix, but an answer in a later paragraph is cut and its regex fails")
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    if args.save:
        args.early = False   # the baselines are whole runs
    qs = [q for q in questions() if not args.only or q["id"] in args.only.split(",")]
    exp = os.path.join(HERE, "expected")
    os.makedirs(exp, exist_ok=True)
    now = current_meta(args)
    saved = json.load(open(os.path.join(HERE, "meta.json"))) if os.path.exists(os.path.join(HERE, "meta.json")) else None
    if saved and not args.save:
        diffs = {k: (saved.get(k), now[k]) for k in now if saved.get(k) != now[k]}
        if any(k != "commit" for k in diffs):  # a new commit alone is normal; it is shown when a baseline fails
            print("baselines were saved under other conditions (saved -> now):")
            for k, (a, b) in diffs.items():
                print(f"  {k}: {a} -> {b}")
            print("a baseline mismatch below is probably this, not the spy.\n")
    rows, failed, looped = [], False, []
    for q in qs:
        t0 = time.time()
        base_path, spy_path = os.path.join(exp, q["id"] + ".ids"), os.path.join(exp, q["id"] + ".spy.ids")
        saved_base = read_ids(base_path)
        if args.quick:
            base = saved_base
            base_note = "saved" if base else "none saved"
        else:
            base, btext, _, _ = run(args, q["prompt"], None)
            base_note = "-" if args.save else ("same as saved" if same(base, saved_base, not args.early) else
                                               f"DIFFERS from saved at step {first_diff(base, saved_base or [])}")
        spy, text, n, _ = run(args, q["prompt"], args.record)
        lids, ltext, _, lerr = run(args, q["prompt"], args.record, loop=True)
        lacts = "%d raise, %d block, %d fallback" % (lerr.count("raised </think>"), lerr.count("<|im_end|> was the likeliest"), lerr.count(": fallback,"))
        checks = []
        if base_note.startswith("DIFFERS") or base_note == "none saved":
            checks.append(("baseline", base_note))
        if n != q["n"]:
            checks.append(("N", f"{n} instead of {q['n']}"))
        ok, why = answer_ok(q, text)
        if not ok:
            checks.append(("answer", why))
        d = first_diff(base or [], spy)
        if args.early and base and len(spy) <= len(base) and spy == base[:len(spy)]:
            d = None   # stopped early: the beginning of the whole run
        if q["n"] == 0 and d is not None:
            checks.append(("control", f"text differs from the no-spy run at step {d}"))
        if q["n"] > 0 and q["mode"] == "strict" and not args.save:
            s = read_ids(spy_path)
            if s is not None and not same(spy, s, not args.early):
                checks.append(("spy text", f"differs from saved at step {first_diff(spy, s)}"))
            elif s is None:
                checks.append(("spy text", "none saved"))
        loop_path = os.path.join(exp, q["id"] + ".loop.ids")
        if q["lrx"] == "SAME":   # the guard must not change a run that is not looping
            if lids != spy or "loop: the" in lerr:
                checks.append(("loop", f"the guard changed this run (first diff step {first_diff(spy, lids)}; {lacts})"))
        else:                    # a loop: it must finish within the token budget and give the answer
            lclosed = "</think>" in ltext
            lbody = ltext.split("</think>", 1)[1] if lclosed else ltext
            if len(lids) >= 4096:
                checks.append(("loop", f"still running at 4096 tokens ({lacts})"))
            elif re.search(q["lrx"], lbody) is None:
                checks.append(("loop", "finished but the answer does not match /%s/" % q["lrx"]))
            if not args.save and os.path.exists(loop_path) and not same(lids, read_ids(loop_path), not args.early):
                checks.append(("loop text", f"differs from saved at step {first_diff(lids, read_ids(loop_path))}"))
            looped.append((q["id"], len(lids), lacts, lclosed, lbody.strip()[:240].replace("\n", " ")))
        if args.save:
            if q["lrx"] != "SAME":
                open(loop_path, "w").write(",".join(lids) + "\n")
            open(base_path, "w").write(",".join(base) + "\n")
            if q["n"] > 0 and q["mode"] == "strict":
                open(spy_path, "w").write(",".join(spy) + "\n")
            checks = [c for c in checks if c[0] in ("N", "answer", "control")]
        bad = bool(checks)
        failed |= bad
        rows.append((q["id"], len(base or []), len(spy), n, d if d is not None else "-", "FAIL" if bad else "ok",
                     "; ".join(f"{a}: {b}" for a, b in checks) or why, int(time.time() - t0)))
    print(f"{'id':9s}{'no-spy':>7s}{'spy':>6s}{'N':>3s}{'1st diff':>9s}  {'':5s}{'s':>5s}  detail")
    for r in rows:
        print(f"{r[0]:9s}{r[1]:7d}{r[2]:6d}{str(r[3]):>3s}{str(r[4]):>9s}  {r[5]:5s}{r[7]:5d}  {r[6]}")
    if args.save and not failed:
        json.dump(now, open(os.path.join(HERE, "meta.json"), "w"), indent=2)
        print("saved expected/ and meta.json")
    if looped:
        print("\nwith the loop guard on (STRATA_JASOSA_LOOP=%s): tokens, what the guard did, thinking closed, answer text" % args.loop)
        for i, n_tok, acts, closed, body in looped:
            print(f"  {i:9s}{n_tok:6d} tokens  ({acts})  {'closed' if closed else 'NOT closed (ended inside the thinking)'}: {body}")
    if any("baseline" in r[6] for r in rows) and saved:
        print("baselines saved under (saved -> now):")
        for k in now:
            print(f"  {k}: {saved.get(k)} -> {now[k]}")
    print("ALL PASSED" if not failed else "FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
