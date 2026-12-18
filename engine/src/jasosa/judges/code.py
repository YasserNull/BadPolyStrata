#!/usr/bin/env python3
"""A judge for code answers (jasosa_tool find/learn --judge).

Reads the model's answer on stdin, takes its code block, builds it and runs it.
Exit 0: the code built, ran and (with --expect-output) printed what was asked.
Exit 1: it did not; the reason (compiler errors, the traceback, the wrong
output) is printed and becomes the note-writing prompt's evidence.
Exit 2: the judge itself could not work (no code block is a fail, not this).

It runs code the model wrote, as you, with only a timeout around it.  Use it
on tasks whose code cannot harm the machine, or run the tool in a container.

  code.py --lang python [--expect-output TEXT] [--stdin FILE] [--timeout 20]
  code.py --lang cpp    [--std c++20] ...
  code.py --lang c ...
  code.py --ext rs [--tag rust] -- CMD...     any build or test: CMD runs in a shell with {file} (the code's path)
                                              and {dir} (its folder) filled in; exit 0 passes

Example:
  jasosa_tool find ... --full-answer \\
      --judge "python3 judges/code.py --lang cpp --expect-output 55"
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

FENCE = re.compile(r"```([A-Za-z0-9_+#-]*)[ \t]*\n(.*?)```", re.S)
TAGS = {
    "python": {"python", "py", "python3"},
    "cpp": {"cpp", "c++", "cc", "cxx", "hpp"},
    "c": {"c", "h"},
}
MAX_REASON = 3000


def code_block(answer, lang):
    """The first fenced block tagged for `lang`; else the first untagged one; else None."""
    blocks = FENCE.findall(answer)
    for tag, body in blocks:
        if tag.lower() in TAGS[lang]:
            return body
    for tag, body in blocks:
        if tag == "":
            return body
    return None


def cut(text):
    text = text.strip()
    return text if len(text) <= MAX_REASON else text[:MAX_REASON] + "\n..."


def fail(reason):
    print(cut(reason))
    sys.exit(1)


def run(cmd, timeout, stdin_data=None, cwd=None):
    try:
        return subprocess.run(cmd, input=stdin_data, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        fail(f"timed out after {timeout} s: {' '.join(os.path.basename(c) for c in cmd)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=sorted(TAGS))
    ap.add_argument("--ext", help="with -- CMD: the code file's extension (cpp, py, rs, ...)")
    ap.add_argument("--tag", action="append", default=[], help="with -- CMD: a code block tag to look for (default: the extension)")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- CMD...: the command that builds and runs the code")
    ap.add_argument("--expect-output", help="what the program must print (both trimmed)")
    ap.add_argument("--stdin", help="a file given to the program on its stdin")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--std", default=None, help="the C or C++ standard (default c17 / c++20)")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if (a.lang is None) == (not cmd):
        print("give --lang LANG, or --ext EXT -- CMD")
        sys.exit(2)
    if cmd and not a.ext:
        print("-- CMD needs --ext EXT")
        sys.exit(2)

    answer = sys.stdin.read()
    if cmd:
        TAGS["custom"] = {t.lower() for t in (a.tag or [a.ext])}
        lang = "custom"
    else:
        lang = a.lang
    code = code_block(answer, lang)
    if code is None:
        fail(f"the answer has no ```{(a.tag or [a.ext])[0] if cmd else a.lang} code block")
    feed = None
    if a.stdin:
        with open(a.stdin, encoding="utf-8") as f:
            feed = f.read()

    with tempfile.TemporaryDirectory(prefix="jasosa_code_") as d:
        if cmd:
            src = os.path.join(d, "main." + a.ext.lstrip("."))
            with open(src, "w", encoding="utf-8") as f:
                f.write(code)
            line = " ".join(cmd).replace("{file}", src).replace("{dir}", d)
            r = run(["sh", "-c", line], a.timeout, stdin_data=feed, cwd=d)
            if r.returncode != 0:
                fail(f"the command exits with status {r.returncode}:\n" + (r.stdout + r.stderr).replace(d + os.sep, ""))
            if a.expect_output is not None and r.stdout.strip() != a.expect_output.strip():
                fail(f"it prints {r.stdout.strip()[:500]!r}, expected {a.expect_output.strip()[:500]!r}")
            print("ok")
            sys.exit(0)
        if a.lang == "python":
            src = os.path.join(d, "main.py")
            exe = [sys.executable, src]
        else:
            compiler = "g++" if a.lang == "cpp" else "gcc"
            if shutil.which(compiler) is None:
                print(f"{compiler} is not installed")
                sys.exit(2)
            src = os.path.join(d, "main.cpp" if a.lang == "cpp" else "main.c")
            std = a.std or ("c++20" if a.lang == "cpp" else "c17")
            exe = [os.path.join(d, "main")]
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        if a.lang != "python":
            b = run([compiler, f"-std={std}", "-O0", "-o", exe[0], src], a.timeout, cwd=d)
            if b.returncode != 0:
                fail("it does not compile:\n" + b.stderr.replace(d + os.sep, ""))
        r = run(exe, a.timeout, stdin_data=feed, cwd=d)
        if r.returncode != 0:
            fail(f"it exits with status {r.returncode}:\n" + (r.stderr or r.stdout).replace(d + os.sep, ""))
        if a.expect_output is not None and r.stdout.strip() != a.expect_output.strip():
            fail(f"it prints {r.stdout.strip()[:500]!r}, expected {a.expect_output.strip()[:500]!r}")
    print("ok")
    sys.exit(0)


if __name__ == "__main__":
    main()
