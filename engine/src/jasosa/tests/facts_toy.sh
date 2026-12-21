#!/bin/sh
# Fact records (FACTS.md) end to end on the CPU, with jasosa_toy_poly --serve standing in for strata-poly --serve:
# captures of a subject in three wordings and of three names that must stay quiet, jasosa_tool fact, then the record
# on a wording it was not made from (the note goes in, the toy answers from it) and on another name (nothing).
# usage: facts_toy.sh JASOSA_TOOL JASOSA_TOY_POLY WORKDIR
set -eu
TOOL=$1; TOY=$2; W=$3
mkdir -p "$W"
rm -f "$W"/*.jssa "$W"/*.jstr   # a run before this one: jasosa_tool fact adds to its --out
"$TOY" --write-gguf "$W/toy.gguf"
serve() { "$TOY" --model "$W/toy.gguf" --serve 2>"$W/err.txt"; }
fail() { echo "FAIL: $1"; cat "$W/out.txt"; exit 1; }
text() { awk '/^T /{printf "%c", ($2 == 10 ? 32 : $2)} /^DONE/{print ""}' "$W/out.txt"; }
# the prompt position of the last letter of WORD in QUESTION: the toy's chat prompt starts "<|im_start|>user\n" (6 tokens)
pos() { awk -v s="$1" -v w="$2" 'BEGIN { i = index(s, w); if (i == 0) exit 1; print 6 + i + length(w) - 2 }'; }
cap() {   # cap NAME QUESTION: a capture at layers 0..3
    printf 'JASOSA capture=%s layers=0,1,2,3\nGEN %s\n' "$W/$1.jstr" "$2" | serve >"$W/out.txt"
    grep -q "^JCAPTURE [1-9][0-9]* 0 $W/$1.jstr$" "$W/out.txt" || fail "capture $1"
}

# 1. the toy does not know the subject
printf 'GEN Who is Zorvex?\n' | serve >"$W/out.txt"
text | grep -q "I do not know" || fail "plain answer"

# 2. captures: three wordings of the subject, a well-known name, a made-up one and a near name
cap p1 "Who is Zorvex?"
cap p2 "Tell me about Zorvex."
cap p3 "What does Zorvex make?"
cap n1 "Who is Ada?"
cap n2 "Who is Marlo?"
cap n3 "Who is Zorvan?"
P1=$(pos "Who is Zorvex?" Zorvex); P2=$(pos "Tell me about Zorvex." Zorvex); P3=$(pos "What does Zorvex make?" Zorvex)
N1=$(pos "Who is Ada?" Ada); N2=$(pos "Who is Marlo?" Marlo); N3=$(pos "Who is Zorvan?" Zorvan)

# 3. the record: a layer above 0 tells them apart (layer 0 holds only the last bytes)
"$TOOL" fact --pos "$W/p1.jstr:$P1" --pos "$W/p2.jstr:$P2" --pos "$W/p3.jstr:$P3" \
    --neg "$W/n1.jstr:$N1" --neg "$W/n2.jstr:$N2" --neg "$W/n3.jstr:$N3" \
    --note "Zorvex is a toy robot made in 2026." --out "$W/f.jssa" --json >"$W/out.txt" || fail "jasosa_tool fact"
grep -q '"ok":true' "$W/out.txt" || fail "fact plan ok"
grep -q '"layer":0,' "$W/out.txt" && ! grep -q '"layer":0,"ok":false' "$W/out.txt" && fail "layer 0 should not tell them apart"
"$TOOL" info "$W/f.jssa" | grep -q "fact (prompt)" || fail "info names the fact record"

# 4. a wording the record was not made from: the note goes in at step 0 and the toy answers from it
printf 'JASOSA run=%s\nGEN Can you tell me who Zorvex is?\n' "$W/f.jssa" | serve >"$W/out.txt"
grep -q "^JASOSA ok records=1 notes=on " "$W/out.txt" || fail "ok line"
grep -q "^JNOTE 0 0 $W/f.jssa$" "$W/out.txt" || fail "the note at step 0"
grep -q "^JFACT [1-9][0-9]* 0$" "$W/out.txt" || fail "JFACT line"
grep -q "^JFACTSCORE 0 0\.[0-9]* $W/f.jssa$" "$W/out.txt" || fail "JFACTSCORE line"
text | grep -q "answer is Zorvex is a toy robot made in 2026." || fail "the answer from the fact"

# 5. another name, and the near name: no note, the toy does not know
for q in "Who is Quillon?" "Who is Zorvan?"; do
    printf 'JASOSA run=%s\nGEN %s\n' "$W/f.jssa" "$q" | serve >"$W/out.txt"
    ! grep -q "^JNOTE" "$W/out.txt" || fail "a note for $q"
    text | grep -q "I do not know" || fail "plain answer for $q"
done

# 6. no layer tells them apart (a wording given as a quiet name too): exit 3, no record
if "$TOOL" fact --pos "$W/p1.jstr:$P1" --pos "$W/p2.jstr:$P2" --neg "$W/p1.jstr:$P1" --layers 1 --note "x" --out "$W/g.jssa" >"$W/out.txt" 2>&1; then
    fail "a plan with a wording as a quiet name should be refused"
else
    [ $? -eq 3 ] || fail "exit code 3"
fi
[ ! -e "$W/g.jssa" ] || fail "no file for a refused plan"
echo "facts_toy: all 6 cases pass"
