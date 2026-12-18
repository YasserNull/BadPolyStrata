#!/bin/sh
# End to end check of `jasosa_tool learn` on the CPU, with jasosa_toy_poly
# standing in for strata-poly. The toy answers 6 unless its close call at
# "is " goes the other way or a note is in its thinking; learn must find
# that step, get a note from the toy, prove it with a rerun and add it.
# usage: learn_toy.sh JASOSA_TOOL JASOSA_TOY_POLY WORKDIR
set -eu
TOOL=$1; TOY=$2; W=$3
rm -rf "$W"; mkdir -p "$W"
"$TOY" --write-gguf "$W/toy.gguf"
run() { "$TOOL" learn --model "$W/toy.gguf" --prompt "Add 2 and 3." --bin "$TOY" "$@"; }

# 1. a judged mistake becomes one record, and the rerun with it passes
run --expect '\b5\b' --out "$W/a.jssa" --work "$W/w1" >"$W/1.txt" 2>&1
grep -q "^6. record .* added to" "$W/1.txt" || { cat "$W/1.txt"; echo "FAIL: no record added"; exit 1; }
"$TOOL" info "$W/a.jssa" | grep -q "note" || { echo "FAIL: record has no note"; exit 1; }

# 2. the same mistake again: refused, a record of --out already fires there
if run --expect '\b5\b' --out "$W/a.jssa" --work "$W/w2" >"$W/2.txt" 2>&1; then
  cat "$W/2.txt"; echo "FAIL: added a second record at the same step"; exit 1; fi

# 3. a judge no trial can satisfy: nothing written
if run --expect '\b7\b' --out "$W/b.jssa" --work "$W/w3" >"$W/3.txt" 2>&1; then
  echo "FAIL: --expect 7 should fail"; exit 1; fi
[ ! -e "$W/b.jssa" ] || { echo "FAIL: b.jssa written"; exit 1; }

# 4. a broken judge is an error, not a failed answer
if run --judge 'exit 5' --out "$W/c.jssa" --work "$W/w4" >"$W/4.txt" 2>&1; then
  echo "FAIL: broken judge passed"; exit 1; fi
grep -q "judge broke" "$W/4.txt" || { cat "$W/4.txt"; echo "FAIL: no judge message"; exit 1; }

# 5. notes at once (WAIT 0) with --action both
STRATA_JASOSA_NOTES=3:0 run --expect '\b5\b' --action both --check "$W/w1/run.jstr" --check "$W/w1/validate.jstr" --out "$W/d.jssa" --work "$W/w5" >"$W/5.txt" 2>&1 \
  || { cat "$W/5.txt"; echo "FAIL: WAIT 0 run"; exit 1; }
echo "learn_toy: all 5 cases pass"
