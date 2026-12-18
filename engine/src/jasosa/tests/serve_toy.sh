#!/bin/sh
# The JASOSA line of --serve (serve.hpp) end to end on the CPU, with
# jasosa_toy_poly --serve standing in for strata-poly --serve. It first runs
# learn_toy.sh for a record that makes the toy answer 5 in place of 6.
# usage: serve_toy.sh JASOSA_TOOL JASOSA_TOY_POLY WORKDIR
set -eu
TOOL=$1; TOY=$2; W=$3
sh "$(dirname "$0")/learn_toy.sh" "$TOOL" "$TOY" "$W/learn" >/dev/null
L=$W/learn
serve() { "$TOY" --model "$L/toy.gguf" --serve 2>"$W/err.txt"; }
fail() { echo "FAIL: $1"; cat "$W/out.txt"; exit 1; }
text() { awk '/^T /{printf "%c", ($2 == 10 ? 32 : $2)} /^DONE/{print ""}' "$W/out.txt"; }

# 1. no JASOSA line: no spy, the toy answers 6, and no J lines
printf 'GEN Add 2 and 3.\n' | serve >"$W/out.txt"
text | grep -q "answer is 6" || fail "plain GEN"
! grep -q "^J" "$W/out.txt" || fail "J lines with no JASOSA line"
awk '/^T /{print $2}' "$W/out.txt" | paste -sd, - >"$W/ids.txt"

# 2. a record and a trace for one GEN: the note goes in, the toy answers 5; the GEN after it is plain again
printf 'JASOSA run=%s trace=%s\nGEN Add 2 and 3.\nGEN Add 2 and 3.\n' "$L/a.jssa" "$W/t.jstr" | serve >"$W/out.txt"
grep -q "^JASOSA ok records=1 notes=on trace=yes$" "$W/out.txt" || fail "ok line"
grep -q "^JNOTE [0-9][0-9]* 0 $L/a.jssa$" "$W/out.txt" || fail "JNOTE line"
grep -q "^JSPY [1-9][0-9]* [0-9][0-9]*$" "$W/out.txt" || fail "JSPY line"
grep -q "^JTRACE [0-9][0-9]* $W/t.jstr$" "$W/out.txt" || fail "JTRACE line"
[ -s "$W/t.jstr" ] || fail "no trace file"
[ "$(text | sed -n 1p | grep -c 'answer is 5')" = 1 ] || fail "first GEN should answer 5"
[ "$(text | sed -n 2p | grep -c 'answer is 6')" = 1 ] || fail "second GEN should be plain"
[ "$(grep -c '^JSPY' "$W/out.txt")" = 1 ] || fail "J lines for the second GEN"

# 3. two files are one set; a file that is not there is refused and the GEN runs plain
printf 'JASOSA run=%s run=%s\nJASOSA run=%s/none.jssa\nGEN Add 2 and 3.\n' "$L/a.jssa" "$L/d.jssa" "$W" | serve >"$W/out.txt"
grep -q "^JASOSA ok records=2 " "$W/out.txt" || fail "two files"
grep -q "^ERR JASOSA: .*none.jssa" "$W/out.txt" || fail "missing file"
text | grep -q "answer is 6" || fail "GEN after a refused line"

# 4. follow=: the plain answer of case 1 replayed with a trace, the same ids and one trace step each
IDS=$(cat "$W/ids.txt"); N=$(echo "$IDS" | tr , '\n' | wc -l | tr -d ' ')
printf 'JASOSA trace=%s follow=%s\nGEN Add 2 and 3.\n' "$W/r.jstr" "$IDS" | serve >"$W/out.txt"
[ "$(awk '/^T /{print $2}' "$W/out.txt" | paste -sd, -)" = "$IDS" ] || fail "follow= ids"
grep -q "^JTRACE $N $W/r.jstr$" "$W/out.txt" || fail "follow= trace steps"

# 5. follow= with run= or with no trace is refused
printf 'JASOSA run=%s trace=%s follow=1,2\nJASOSA follow=1,2\n' "$L/a.jssa" "$W/x.jstr" | serve >"$W/out.txt"
[ "$(grep -c '^ERR JASOSA' "$W/out.txt")" = 2 ] || fail "follow= refusals"
echo "serve_toy: all 5 cases pass"
