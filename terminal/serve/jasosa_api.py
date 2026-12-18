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
    """One of the engine's JNOTE / JSPY / JTRACE lines into `out`; False for any other line."""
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
    return {"notes": notes,
            "spy": {"acted": spy[0], "seen": spy[1]} if spy else None,
            "trace": {"id": job["trace"], "steps": tr[0]} if tr and job.get("trace") else None}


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
