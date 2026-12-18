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
