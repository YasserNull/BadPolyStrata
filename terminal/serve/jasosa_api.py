"""serve/jasosa_api.py - note records (engine/src/jasosa) for one chat request, and where the server keeps them.

A request asks for them with a top-level field on POST /v1/chat/completions:

    "strata_jasosa": {"lessons": "all" | ["L1", "L4"],   saved records of the loaded model (default: none)
                      "candidate": "c3f0...",             a record made by POST /v1/jasosa/record, not saved yet
                      "notes": "3:0",                     STRATA_JASOSA_NOTES for this request (MAX:WAIT)
                      "trace": true}                      keep this reply's trace (for /v1/jasosa/record)

The server sends strata-poly a JASOSA line (jasosa/serve.hpp) before the GEN, and the last chunk (the one with
`usage`) carries what came of it:

    "strata_jasosa": {"notes": [{"lesson": "L4", "step": 57}], "spy": {"acted": 1, "seen": 212},
                      "trace": {"id": "t8e2...", "steps": 212} | null}

A candidate's note is reported as {"candidate": "c3f0...", "step": N}.  Such a reply runs greedy (temperature 0),
one token at a time, and alone (not in a batch slot), because a record only fires on the run it was made from.  A
reply made of several legs (a tool call, then more) sends the line with the first leg only.

The folder: $STRATA_JASOSA_DIR, else <cache_dir>/jasosa, else <config>.jasosa beside the run config, else
~/.strata/jasosa.  In it: lessons/<model>/<id>.jssa, candidates/<model>/<id>.jssa, traces/<id>.jstr, where <model>
is the id strata-poly gives in its INFO line (jasosa_model=0x...), so a record never goes to another model.
"""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path

ID_RE = re.compile(r"[A-Za-z0-9_-]{1,32}\Z")
MODEL_RE = re.compile(r"0x([0-9a-f]{16})\Z")
NOTES_RE = re.compile(r"[0-9]{1,2}:[0-9]{1,4}\Z")
FIELDS = ("lessons", "candidate", "notes", "trace")


def model_id(engine) -> str | None:
    """The jasosa id of the loaded model (16 hex digits), or None when the engine takes no JASOSA lines."""
    info = getattr(engine, "info", None) or {}
    if info.get("jasosa") != 1:
        return None
    m = MODEL_RE.match(str(info.get("jasosa_model", "")))
    return m.group(1) if m else None


def base_dir(svc) -> Path:
    env = os.environ.get("STRATA_JASOSA_DIR", "").strip()
    if env:
        return Path(env)
    if getattr(svc, "cache_dir", None):
        return Path(svc.cache_dir) / "jasosa"
    if getattr(svc, "config_path", None):
        cfg = Path(svc.config_path)
        return cfg.with_name(cfg.stem + ".jasosa")
    return Path.home() / ".strata" / "jasosa"


def lessons_dir(svc, mid: str) -> Path:
    return base_dir(svc) / "lessons" / mid


def candidates_dir(svc, mid: str) -> Path:
    return base_dir(svc) / "candidates" / mid


def traces_dir(svc) -> Path:
    return base_dir(svc) / "traces"


def check_id(value, what: str) -> str:
    if not isinstance(value, str) or not ID_RE.match(value):
        raise ValueError(f"{what} must be 1..32 characters of A-Z, a-z, 0-9, '_', '-'")
    return value


def need_model(svc) -> str:
    mid = model_id(svc.engine)
    if mid is None:
        raise ValueError("this engine takes no note records (strata_jasosa needs strata-poly with jasosa)")
    return mid


def saved_lessons(svc, mid: str) -> list[str]:
    d = lessons_dir(svc, mid)
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.jssa") if ID_RE.match(p.stem))


def _plain(path: Path) -> str:
    s = str(path)
    if any(c.isspace() for c in s):
        raise ValueError(f"the jasosa folder {s!r} holds white space; set STRATA_JASOSA_DIR to a path without it")
    return s


def parse_request(svc, req: dict) -> dict | None:
    """The request's `strata_jasosa`, checked and turned into a JASOSA line, or None when it has none.  Sets the
    request's temperature to 0.  -> {"line": str | None, "names": {path: (kind, id)}, "trace": id | None, "out": {}}
    ("line" None: nothing to send, e.g. "all" with no saved lesson).  Raises ValueError for the 400."""
    spec = req.get("strata_jasosa")
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise ValueError("strata_jasosa must be an object")
    unknown = [k for k in spec if k not in FIELDS]
    if unknown:
        raise ValueError(f"strata_jasosa: unknown field {unknown[0]!r}")
    mid = need_model(svc)
    names: dict[str, tuple[str, str]] = {}
    lessons = spec.get("lessons", [])
    if lessons == "all":
        lessons = saved_lessons(svc, mid)
    elif not isinstance(lessons, list):
        raise ValueError('strata_jasosa.lessons must be "all" or a list of lesson ids')
    for lid in lessons:
        p = lessons_dir(svc, mid) / (check_id(lid, "a lesson id") + ".jssa")
        if not p.is_file():
            raise ValueError(f"strata_jasosa: no saved lesson {lid!r} for the loaded model")
        names[_plain(p)] = ("lesson", lid)
    cand = spec.get("candidate")
    if cand is not None:
        p = candidates_dir(svc, mid) / (check_id(cand, "strata_jasosa.candidate") + ".jssa")
        if not p.is_file():
            raise ValueError(f"strata_jasosa: no candidate {cand!r} for the loaded model")
        names[_plain(p)] = ("candidate", cand)
    notes = spec.get("notes")
    if notes is not None and (not isinstance(notes, str) or not NOTES_RE.match(notes)):
        raise ValueError('strata_jasosa.notes must be "MAX:WAIT", e.g. "3:0"')
    trace = spec.get("trace", False)
    if not isinstance(trace, bool):
        raise ValueError("strata_jasosa.trace must be true or false")
    req["temperature"] = 0
    line = None
    trace_id = None
    if names or trace:
        line = "JASOSA" + "".join(f" run={p}" for p in names)
        if notes is not None and names:
            line += f" notes={notes}"
        if trace:
            trace_id = "t" + uuid.uuid4().hex[:20]
            d = traces_dir(svc)
            d.mkdir(parents=True, exist_ok=True)
            line += f" trace={_plain(d / (trace_id + '.jstr'))}"
    return {"line": line, "names": names, "trace": trace_id, "out": {}}


def read_line(out: dict, line: str) -> bool:
    """One of the engine's JNOTE / JSPY / JTRACE / JCAPTURE / JFACT / JFACTSCORE lines into `out`; False for any
    other line."""
    f = line.split()
    if not f:
        return False
    try:
        if f[0] == "JNOTE" and len(f) >= 4:
            out.setdefault("notes", []).append((int(f[1]), int(f[2]), " ".join(f[3:])))
        elif f[0] == "JSPY" and len(f) == 3:
            out["spy"] = (int(f[1]), int(f[2]))
        elif f[0] == "JTRACE" and len(f) >= 3:
            out["trace"] = (int(f[1]), " ".join(f[2:]))
        elif f[0] == "JCAPTURE" and len(f) >= 4:
            out["capture"] = (int(f[1]), int(f[2]), " ".join(f[3:]))
        elif f[0] == "JFACT" and len(f) == 3:
            out["facts"] = (int(f[1]), int(f[2]))
        elif f[0] == "JFACTSCORE" and len(f) >= 4:
            score = None if f[2] == "nan" else float(f[2])
            out.setdefault("fact_scores", []).append((int(f[1]), score, " ".join(f[3:])))
        else:
            return False
    except ValueError:
        return False
    return True


def result(job: dict) -> dict:
    """What the reply's last chunk says of the request's records (see the top of this file)."""
    out = job.get("out") or {}
    notes = []
    for step, _index, path in out.get("notes", []):
        kind, rid = job["names"].get(path, ("lesson", None))
        notes.append({kind: rid, "step": step})
    spy = out.get("spy")
    tr = out.get("trace")
    r = {"notes": notes,
         "spy": {"acted": spy[0], "seen": spy[1]} if spy else None,
         "trace": {"id": job["trace"], "steps": tr[0]} if tr and job.get("trace") else None}
    if out.get("facts"):                                      # fact records (FACTS.md): what they saw of the prompt
        scores = []
        for _index, score, path in out.get("fact_scores", []):
            kind, rid = job["names"].get(path, ("lesson", None))
            scores.append({kind: rid, "score": score})
        r["facts"] = {"rows": out["facts"][0], "missed": out["facts"][1], "scores": scores}
    return r


# ---------------------------------------------------------------------------------------------- POST /v1/jasosa/trace
#
#   {"messages": [...], "reply": {"reasoning": "...", "content": "..."}, "reasoning_effort": ..., "tools": [...]}
#     -> {"trace": "t8e2...", "exact": true|false, "think_end": N | null,
#         "steps": [{"step": 0, "part": "think" | "answer", "offset": 0, "text": "Okay"}, ...]}
#
# The trace of a reply that was written before (hurairah's last answer), so a lesson can be keyed at one of its
# steps.  The prompt is rendered from the messages as the chat request was; the reply's tokens are the ones the
# engine wrote when "keep_reply_tokens" kept them ("exact": true), else the reply's text encoded again, with the
# thinking closed as the template does (a token or two may then differ from what the model wrote).  The engine
# replays them with follow= and writes the trace; step N is the reply's Nth token.  `offset`: where the step's text
# starts in the reply as the steps spell it.

MAX_REPLY_TOKENS = 32768
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


def _kept_reply(svc, ids: list[int]) -> list[int] | None:
    rt = svc.reply_tokens() if hasattr(svc, "reply_tokens") else None
    if rt is None:
        return None
    want = svc.tok.decode(ids)
    with rt.lock:
        kept = list(rt.kept)
    for seq, n in reversed(kept):
        if svc.tok.decode(seq[:n]) == want:
            reply = list(seq[n:])
            while reply and reply[-1] in getattr(svc, "stop_ids", ()):
                reply.pop()
            return reply or None
    return None


def reply_text(prompt_text: str, reasoning: str, content: str) -> str:
    """The reply as the model wrote it after a prompt that ends as `prompt_text`."""
    reasoning = reasoning.strip("\n")
    if prompt_text.endswith(THINK_OPEN + "\n"):          # the template opened the thinking
        return reasoning + "\n" + THINK_CLOSE + "\n\n" + content
    if reasoning:
        return THINK_OPEN + "\n" + reasoning + "\n" + THINK_CLOSE + "\n\n" + content
    return content


def trace_reply(svc, body: dict, cancel, to_messages) -> dict:
    """POST /v1/jasosa/trace (see above).  `to_messages`: the server's openai_to_messages."""
    need_model(svc)
    reply = body.get("reply")
    if not isinstance(reply, dict) or not isinstance(reply.get("content", ""), str) \
            or not isinstance(reply.get("reasoning", ""), str):
        raise ValueError('reply must be {"reasoning": "...", "content": "..."}')
    req = {k: v for k, v in body.items() if k != "reply"}
    messages, tools, kw = to_messages(req)
    if not messages:
        raise ValueError("messages: the conversation before the reply")
    ids, thinking, _ = svc.prepare(messages, tools, kw, 1, req=req, cancel=cancel)
    if not (reply.get("reasoning") or "").strip() and not (reply.get("content") or "").strip():
        raise ValueError("reply: nothing to trace")
    follow = _kept_reply(svc, ids)
    exact = follow is not None
    if follow is None:
        text = reply_text(svc.tok.decode(ids), reply.get("reasoning", ""), reply.get("content", ""))
        follow = svc.tok.encode(text, parse_special=True) if text else []
    if not follow:
        raise ValueError("reply: nothing to trace")
    if len(follow) > MAX_REPLY_TOKENS:
        raise ValueError(f"reply: {len(follow)} tokens, more than {MAX_REPLY_TOKENS}")
    trace_id = "t" + uuid.uuid4().hex[:20]
    d = traces_dir(svc)
    d.mkdir(parents=True, exist_ok=True)
    path = _plain(d / (trace_id + ".jstr"))
    job = {"line": f"JASOSA trace={path} follow=" + ",".join(str(int(t)) for t in follow), "names": {},
           "trace": trace_id, "out": {}}
    for kind, _x in svc.run(ids, thinking, None, len(follow), {"temperature": 0, "_jasosa": job}, cancel):
        pass
    if not job.get("sent"):
        raise ValueError("the engine was not asked for the trace")
    got = (job["out"].get("trace") or (0, ""))[0]
    if got != len(follow):
        raise ValueError(f"the trace holds {got} steps, the reply {len(follow)} tokens")
    # a step is "think" up to and with the one that ends THINK_CLOSE (one token, or several in a byte tokenizer)
    steps, offset, so_far, think_end = [], 0, "", None
    part = "think" if THINK_CLOSE in svc.tok.decode(follow) else "answer"
    for i, t in enumerate(follow):
        piece = svc.tok.decode([t])
        steps.append({"step": i, "part": part, "offset": offset, "text": piece})
        offset += len(piece)
        so_far += piece
        if part == "think" and THINK_CLOSE in so_far:
            part, think_end = "answer", i
    return {"trace": trace_id, "exact": exact, "think_end": think_end, "steps": steps}


# ------------------------------------------------------------------------------------- records: make, save, list, remove
#
#   POST /v1/jasosa/record  {"trace": "t8e2...", "step": 57, "note": "Ask which GTK version ...",
#                            "action": "note" | "both", "threshold": 0.9}
#     -> {"candidate": "c41a...", "note_tokens": 31, "bad": 1234}
#        jasosa_tool mark TRACE STEP --note NOTE (no shell): one record in a candidate file of its own, which a chat
#        request can load with strata_jasosa.candidate before it is saved.  "both" also penalizes the step's token
#        (--alt none --strength 8).
#   POST /v1/jasosa/lessons/save  {"candidate": "c41a...", "id": "L3"}  -> {"id": "L3"}
#   GET  /v1/jasosa/lessons  -> {"model": "...", "lessons": [{"id", "note", "step", "action", "created"}]}
#   DELETE /v1/jasosa/lessons/L3  -> {"removed": "L3"}
#
# jasosa_tool: $STRATA_JASOSA_TOOL, else beside the engine's program, else on PATH.

NOTE_MAX = 400
KEEP_CANDIDATES = 50


def check_note(note) -> str:
    if not isinstance(note, str) or not note.strip():
        raise ValueError("note: the text the model reads, 1..400 printable ASCII bytes")
    note = " ".join(note.split())
    if len(note) > NOTE_MAX or any(not (32 <= ord(c) < 127) for c in note):
        raise ValueError("note: 1..400 printable ASCII bytes (no other letters, no line breaks)")
    for bad in ("<|", "<think>", "</think>"):
        if bad in note:
            raise ValueError(f"note: must not hold {bad!r}")
    return note


def tool_path(svc) -> str:
    import shutil
    env = os.environ.get("STRATA_JASOSA_TOOL", "").strip()
    if env:
        return env
    spawn = getattr(svc.engine, "spawn", None)
    name = "jasosa_tool.exe" if os.name == "nt" else "jasosa_tool"
    if spawn:
        p = Path(spawn[0]).resolve().parent / name
        if p.is_file():
            return str(p)
    found = shutil.which("jasosa_tool")
    if not found:
        raise ValueError("jasosa_tool was not found: build it beside strata-poly or set STRATA_JASOSA_TOOL")
    return found


def run_tool(svc, args: list[str], timeout: float = 120.0) -> str:
    import subprocess
    try:
        r = subprocess.run([tool_path(svc), *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"jasosa_tool did not run: {e}") from None
    out = (r.stdout or "") + (r.stderr or "")
    if r.returncode != 0:
        raise ValueError("jasosa_tool: " + (out.strip().splitlines() or ["failed"])[-1])
    return out


def _meta(path: Path) -> dict:
    import json
    try:
        return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def make_record(svc, body: dict) -> dict:
    import json
    import time
    mid = need_model(svc)
    trace = check_id(body.get("trace"), "trace")
    tpath = traces_dir(svc) / (trace + ".jstr")
    if not tpath.is_file():
        raise ValueError(f"no trace {trace!r} (POST /v1/jasosa/trace makes one)")
    step = body.get("step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("step: the trace step to key the record at (0 or more)")
    note = check_note(body.get("note"))
    action = body.get("action", "note")
    if action not in ("note", "both"):
        raise ValueError('action: "note" or "both" (both also penalizes the step\'s token)')
    thr = body.get("threshold", 0.9)
    if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not 0.5 <= float(thr) <= 1.0:
        raise ValueError("threshold: 0.5 .. 1.0")
    d = candidates_dir(svc, mid)
    d.mkdir(parents=True, exist_ok=True)
    old = sorted(d.glob("*.jssa"), key=lambda p: p.stat().st_mtime)
    for p in old[:max(0, len(old) - KEEP_CANDIDATES + 1)]:   # the oldest go: a candidate is for one /learn
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)
    cid = "c" + uuid.uuid4().hex[:20]
    out = d / (cid + ".jssa")
    args = ["mark", str(tpath), str(step), "--out", str(out), "--threshold", f"{float(thr):.4f}",
            "--note", note, "--action", action]
    if action == "both":
        args += ["--alt", "none", "--strength", "8"]
    model = getattr(svc.engine, "model_path", None)
    if isinstance(model, str) and model.endswith(".gguf"):
        args += ["--model", model]
    text = run_tool(svc, args)
    m = re.search(r"the note is (\d+) tokens", text)
    bad = re.search(r"bad (\d+)", text)
    meta = {"note": note, "step": step, "action": action, "threshold": float(thr), "trace": trace,
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return {"candidate": cid, "note_tokens": int(m.group(1)) if m else None, "bad": int(bad.group(1)) if bad else None}


def save_lesson(svc, body: dict) -> dict:
    mid = need_model(svc)
    cid = check_id(body.get("candidate"), "candidate")
    lid = check_id(body.get("id"), "id")
    src = candidates_dir(svc, mid) / (cid + ".jssa")
    if not src.is_file():
        raise ValueError(f"no candidate {cid!r} for the loaded model")
    d = lessons_dir(svc, mid)
    d.mkdir(parents=True, exist_ok=True)
    dst = d / (lid + ".jssa")
    if dst.exists():
        raise ValueError(f"a lesson {lid!r} is saved already")
    os.replace(src, dst)
    if src.with_suffix(".json").is_file():
        os.replace(src.with_suffix(".json"), dst.with_suffix(".json"))
    return {"id": lid}


def list_lessons(svc) -> dict:
    mid = need_model(svc)
    d = lessons_dir(svc, mid)
    out = []
    for lid in saved_lessons(svc, mid):
        m = _meta(d / (lid + ".jssa"))
        out.append({"id": lid, **{k: m.get(k) for k in ("note", "step", "action", "created")}})
    return {"model": mid, "lessons": out}


def remove_lesson(svc, lid: str) -> dict:
    mid = need_model(svc)
    p = lessons_dir(svc, mid) / (check_id(lid, "lesson id") + ".jssa")
    if not p.is_file():
        raise ValueError(f"no saved lesson {lid!r} for the loaded model")
    p.unlink()
    p.with_suffix(".json").unlink(missing_ok=True)
    return {"removed": lid}


# ---------------------------------------------------------------------------------------------- POST /v1/jasosa/check
#
#   {"candidate": "c41a...", "prompts": [{"id": "L2", "prompt": "..."}], "regress": true, "max_tokens": 1500,
#    "reasoning_effort": ...}
#     -> an event stream: {"total": N}, then one event per question as it ends:
#        {"id": "q5", "fired": false, "same": true}  (with "before"/"after", the answers, when they differ)
#        and last {"result": {"same": 9, "changed": ["q1"], "fired": ["q1"], "total": 10}}, then [DONE]
#
# Does a candidate change answers it should leave alone?  Each question (the jasosa regression set, regress/
# questions.tsv, and the client's own, e.g. the prompts of saved lessons) runs greedy with every saved lesson and the
# candidate.  Where the candidate's record did not fire, the answer is the one the saved lessons alone give (a greedy
# jasosa run repeats with a fixed STRATA_GPU_EXPERTS), so only those where it fired run again without it; those
# answers are kept for the next check while the saved lessons stay the same.

CHECK_MAX_TOKENS = 1500
MAX_PROMPTS = 40


def regress_questions() -> list[dict]:
    env = os.environ.get("STRATA_JASOSA_REGRESS", "").strip()
    path = Path(env) if env else Path(__file__).resolve().parents[2] / "engine/src/jasosa/regress/questions.tsv"
    rows = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return rows
    for line in lines:
        if line.startswith("#") or not line.strip():
            continue
        f = line.split("\t")
        if len(f) >= 7:
            rows.append({"id": f[0], "prompt": f[6]})
    return rows


def _answer(svc, prompt: str, effort, max_tokens: int, spec: dict, cancel, to_messages) -> tuple[str, dict]:
    req = {"messages": [{"role": "user", "content": prompt}], "strata_jasosa": spec}
    if effort is not None:
        req["reasoning_effort"] = effort
    job = parse_request(svc, req)
    messages, tools, kw = to_messages(req)
    ids, thinking, max_new = svc.prepare(messages, tools, kw, max_tokens, req=req, cancel=cancel)
    parts = []
    sampling = {"temperature": 0}
    if job and job["line"]:
        sampling["_jasosa"] = job
    for kind, x in svc.run(ids, thinking, None, max_new, sampling, cancel):
        if kind == "event" and getattr(x, "kind", None) in ("reasoning", "content"):
            parts.append(x.text or "")
    return "".join(parts), (result(job) if job else {"notes": []})


def check(svc, body: dict, cancel, to_messages):
    """POST /v1/jasosa/check (see above): yields the events."""
    import hashlib
    mid = need_model(svc)
    cid = check_id(body.get("candidate"), "candidate")
    if not (candidates_dir(svc, mid) / (cid + ".jssa")).is_file():
        raise ValueError(f"no candidate {cid!r} for the loaded model")
    prompts = body.get("prompts", [])
    if not isinstance(prompts, list) or len(prompts) > MAX_PROMPTS or any(
            not isinstance(p, dict) or not isinstance(p.get("prompt"), str) or not p["prompt"].strip()
            or len(p["prompt"]) > 8000 for p in prompts):
        raise ValueError(f'prompts: at most {MAX_PROMPTS} of {{"id": "...", "prompt": "..."}} (8000 characters each)')
    qs = [{"id": check_id(p.get("id"), "a prompt id"), "prompt": p["prompt"]} for p in prompts]
    if body.get("regress", True) is not False:
        qs = regress_questions() + qs
    if not qs:
        raise ValueError("no question to check (the regression set was not found and no prompts were given)")
    max_tokens = body.get("max_tokens", CHECK_MAX_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 16 <= max_tokens <= 8192:
        raise ValueError("max_tokens: 16 .. 8192")
    effort = body.get("reasoning_effort")
    saved = saved_lessons(svc, mid)
    stamp = [(lid, (lessons_dir(svc, mid) / (lid + ".jssa")).stat().st_mtime_ns) for lid in saved]
    cache = svc.__dict__.setdefault("_jasosa_base", {})
    yield {"total": len(qs)}
    same, changed, fired = 0, [], []
    for q in qs:
        if cancel is not None and cancel.is_set():
            return
        key = hashlib.sha256(json_key(mid, stamp, q["prompt"], max_tokens, effort).encode()).hexdigest()
        after, r = _answer(svc, q["prompt"], effort, max_tokens, {"lessons": saved, "candidate": cid}, cancel,
                           to_messages)
        hit = any("candidate" in n for n in r.get("notes", []))
        acted = bool((r.get("spy") or {}).get("acted"))      # a record acted (a penalty shows no note)
        ev = {"id": q["id"], "fired": hit}
        if hit:
            fired.append(q["id"])
        if not hit and not acted:
            cache[key] = after                                # nothing acted: what the saved lessons alone give
            ev["same"] = True
        else:
            before = cache.get(key)
            if before is None:
                before, _ = _answer(svc, q["prompt"], effort, max_tokens, {"lessons": saved}, cancel, to_messages)
                cache[key] = before
            ev["same"] = before == after
            if not ev["same"]:
                ev["before"], ev["after"] = before[-2000:], after[-2000:]
        if ev["same"]:
            same += 1
        else:
            changed.append(q["id"])
        yield ev
    yield {"result": {"same": same, "changed": changed, "fired": fired, "total": len(qs)}}


# ------------------------------------------------------------------------------------------ fact records (FACTS.md)
#
#   POST /v1/jasosa/fact/capture  {"messages": [...], "subject": "Ada Lovelace", "layers": [12, 16, 20],
#                                  "reasoning_effort": ...}
#     -> {"capture": "k3c1...", "pos": 41, "token": "lace", "first": 30, "rows": 14, "layers": [12, 16, 20]}
#        No "layers": the middle of the model (MIDDLE_LAYERS spread over its second and third quarters, where the
#        papers in FACTS.md find a subject's facts), from the engine's INFO n_layer.
#        The prompt's rows at those layers (JASOSA capture=, GEN of one token).  `pos` is the prompt position of the
#        subject's last token, found in the last user message from the tokenizer's own text (its last occurrence
#        there).  The engine reads only the tokens it does not hold already: when the subject is among those it held,
#        the server drops the engine's held conversations (FORGET, as a new chat does) and captures once more.
#   POST /v1/jasosa/fact/record  {"pos": [{"capture": "k3c1...", "pos": 41}, ...], "neg": [...],
#                                 "note": "Ada Lovelace wrote ...", "layers": [16]}
#     -> {"candidate": "c41a..." | null, "layer": 16, "threshold": 0.71, "layers": [{"layer", "ok", "lowest_fire",
#         "highest_quiet"}, ...]}
#        jasosa_tool fact: the layer that tells the wordings (pos) from the names that must stay quiet (neg), into a
#        candidate of its own; "candidate": null when no layer does.  The candidate is used, checked, saved and
#        removed like any other (strata_jasosa.candidate, /check, /lessons/save, DELETE /lessons/<id>).

CAPTURE_TAIL = 512        # tokens of the prompt's end searched for the subject
KEEP_CAPTURES = 200
MAX_SUBJECT = 200


def captures_dir(svc) -> Path:
    return base_dir(svc) / "captures"


def subject_pos(tok, ids: list[int], subject: str) -> tuple[int, str]:
    """The prompt position of the last token that holds the subject's last character, the subject's last
    occurrence in the last user message.  -> (pos, that token's text).  Raises ValueError when it is not there."""
    start = max(0, len(ids) - CAPTURE_TAIL)
    tail = ids[start:]
    text = tok.decode(tail)
    at = text.rfind(subject)
    user = text.rfind("<|im_start|>user")
    if at < 0 or (user >= 0 and at < user):
        raise ValueError("subject: not found in the last user message")
    end = at + len(subject) - 1                               # the subject's last character
    for i in range(len(tail)):
        if len(tok.decode(tail[:i + 1])) > end:
            return start + i, tok.decode([tail[i]])
    raise ValueError("subject: not found in the last user message")


MIDDLE_LAYERS = 8


def middle_layers(n_layer: int, count: int = MIDDLE_LAYERS) -> list[int]:
    """Layers spread over [n/4, 3n/4): where a client that knows nothing of the model captures."""
    if not isinstance(n_layer, int) or isinstance(n_layer, bool) or n_layer < 1:
        raise ValueError("layers: the engine did not say how many layers the model has; give them")
    lo, hi = n_layer // 4, max(n_layer // 4 + 1, (3 * n_layer) // 4)
    count = max(1, min(count, hi - lo))
    return sorted({lo + (i * (hi - lo)) // count for i in range(count)})


def _check_layers(layers, what="layers") -> list[int]:
    if not isinstance(layers, list) or not 1 <= len(layers) <= 16 or any(
            isinstance(x, bool) or not isinstance(x, int) or not 0 <= x < 1024 for x in layers) \
            or len(set(layers)) != len(layers):
        raise ValueError(f"{what}: 1..16 different layer numbers")
    return layers


def capture(svc, body: dict, cancel, to_messages) -> dict:
    """POST /v1/jasosa/fact/capture (see above)."""
    need_model(svc)
    subject = body.get("subject")
    if not isinstance(subject, str) or not subject.strip() or len(subject) > MAX_SUBJECT:
        raise ValueError(f"subject: the name as the last user message writes it (1..{MAX_SUBJECT} characters)")
    if body.get("layers") is None:
        layers = middle_layers((getattr(svc.engine, "info", None) or {}).get("n_layer"))
    else:
        layers = _check_layers(body.get("layers"))
    req = {k: v for k, v in body.items() if k not in ("subject", "layers")}
    messages, tools, kw = to_messages(req)
    if not messages:
        raise ValueError("messages: the prompt with the subject in its last user message")
    ids, thinking, _ = svc.prepare(messages, tools, kw, 1, req=req, cancel=cancel)
    pos, token = subject_pos(svc.tok, ids, subject)
    d = captures_dir(svc)
    d.mkdir(parents=True, exist_ok=True)
    old = sorted(d.glob("*.jstr"), key=lambda p: p.stat().st_mtime)
    for p in old[:max(0, len(old) - KEEP_CAPTURES + 1)]:
        p.unlink(missing_ok=True)
    kid = "k" + uuid.uuid4().hex[:20]
    path = _plain(d / (kid + ".jstr"))
    for attempt in (0, 1):
        job = {"line": f"JASOSA capture={path} layers=" + ",".join(str(x) for x in layers), "names": {},
               "trace": None, "out": {}}
        for _kind, _x in svc.run(ids, thinking, None, 1, {"temperature": 0, "_jasosa": job}, cancel):
            pass
        if not job.get("sent"):
            raise ValueError("the engine was not asked for the capture")
        got = job["out"].get("capture")
        if not got or got[0] < 1:
            raise ValueError("the engine captured no row")
        rows, first, _file = got
        if first <= pos:
            return {"capture": kid, "pos": pos, "token": token, "first": first, "rows": rows, "layers": layers}
        if attempt or not getattr(svc.engine, "forgets", False):
            raise ValueError("subject: the engine held that part of the prompt already, so it gave no row for it")
        svc.engine.forget()                                   # as a new chat: the engine reads the prompt again
    raise ValueError("unreachable")


def make_fact(svc, body: dict) -> dict:
    """POST /v1/jasosa/fact/record (see above)."""
    import json
    import subprocess
    import time
    mid = need_model(svc)

    def refs(key, need):
        xs = body.get(key, [])
        if not isinstance(xs, list) or len(xs) > 32 or (need and not xs):
            raise ValueError(f"{key}: {'1' if need else '0'}..32 of {{\"capture\": id, \"pos\": N}}")
        out = []
        for x in xs:
            if not isinstance(x, dict):
                raise ValueError(f'{key}: each is {{"capture": id, "pos": N}}')
            kid = check_id(x.get("capture"), "capture")
            p = captures_dir(svc) / (kid + ".jstr")
            if not p.is_file():
                raise ValueError(f"no capture {kid!r} (POST /v1/jasosa/fact/capture makes one)")
            pos = x.get("pos")
            if isinstance(pos, bool) or not isinstance(pos, int) or pos < 0:
                raise ValueError(f"{key}: pos, the prompt position (0 or more)")
            out.append(f"{_plain(p)}:{pos}")
        return out
    pos, neg = refs("pos", True), refs("neg", False)
    note = check_note(body.get("note"))
    args = []
    for r in pos:
        args += ["--pos", r]
    for r in neg:
        args += ["--neg", r]
    if body.get("layers") is not None:
        args += ["--layers", ",".join(str(x) for x in _check_layers(body["layers"]))]
    d = candidates_dir(svc, mid)
    d.mkdir(parents=True, exist_ok=True)
    old = sorted(d.glob("*.jssa"), key=lambda p: p.stat().st_mtime)
    for p in old[:max(0, len(old) - KEEP_CANDIDATES + 1)]:
        p.unlink(missing_ok=True)
        p.with_suffix(".json").unlink(missing_ok=True)
    cid = "c" + uuid.uuid4().hex[:20]
    out = d / (cid + ".jssa")
    try:
        r = subprocess.run([tool_path(svc), "fact", *args, "--note", note, "--out", str(out), "--json"],
                           capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"jasosa_tool did not run: {e}") from None
    if r.returncode not in (0, 3):
        raise ValueError("jasosa_tool: " + (((r.stdout or "") + (r.stderr or "")).strip().splitlines() or ["failed"])[-1])
    try:
        plan = json.loads((r.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ValueError("jasosa_tool fact gave no numbers") from None
    if r.returncode == 3 or not plan.get("ok"):
        return {"candidate": None, "layer": None, "threshold": None, "layers": plan.get("layers", [])}
    meta = {"note": note, "step": None, "action": "fact", "layer": plan["layer"], "threshold": plan["threshold"],
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    out.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return {"candidate": cid, "layer": plan["layer"], "threshold": plan["threshold"], "layers": plan["layers"]}


def json_key(*parts) -> str:
    import json
    return json.dumps(parts, sort_keys=True)
