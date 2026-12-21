"""serve/test_jasosa_api.py - strata_jasosa on /v1/chat/completions (serve/jasosa_api.py), against the mock engine
(no GPU): the JASOSA line sent, what the last chunk says of it, the refusals, /props.

    python -m unittest serve.test_jasosa_api -v
"""
from __future__ import annotations

import io
import json
import os
import queue
import threading
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, StrataEngine, serve  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from serve import jasosa_api  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MODEL = "00000000000070e1"


def answer_lines(line, ids):
    """As strata-poly answers a JASOSA line's GEN: a note from each run= record at step 5, the spy, the trace."""
    out = []
    runs = [w[4:] for w in line.split() if w.startswith("run=")]
    for i, path in enumerate(runs):
        out.append(f"JNOTE {5 + i} 0 {path}")
    out.append(f"JSPY {len(runs)} 12")
    for w in line.split():
        if w.startswith("trace="):
            Path(w[6:]).write_bytes(b"JSTR")
            out.append(f"JTRACE 12 {w[6:]}")
        if w.startswith("capture="):                     # the mock reads the whole prompt unless told it held some
            Path(w[8:]).write_bytes(b"JSTR")
            first = len(ids) - 1 if answer_lines.held and answer_lines.held.pop(0) else 0
            out.append(f"JCAPTURE {len(ids) - first} {first} {w[8:]}")
    return out


answer_lines.held = []   # per capture to come: True, the mock held all of the prompt but its last token


class FollowEngine(MockEngine):
    """Writes follow= ids when a JASOSA line asks for them, as strata-poly replays them."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        job = (sampling or {}).get("_jasosa")
        line = job.get("line") if job and not job.get("sent") else None
        follow = next((w[7:] for w in (line or "").split() if w.startswith("follow=")), None)
        if follow is None:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
            return
        job["sent"] = True
        self.jasosa_lines = getattr(self, "jasosa_lines", []) + [line]
        self.last_prompt = list(ids)
        out = [int(x) for x in follow.split(",")]
        yield from out[:max_new]
        for l in answer_lines(line, ids):
            jasosa_api.read_line(job["out"], l.replace("JTRACE 12", f"JTRACE {len(out)}"))


class Base(unittest.TestCase):
    jasosa = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"STRATA_JASOSA_DIR": self.tmp.name})
        self.env.start()
        tok = ByteTokenizer()
        self.engine = FollowEngine(tok, "<think>\nhm\n</think>\n\nok")
        self.engine.info = {"jasosa": 1, "jasosa_model": "0x" + MODEL} if self.jasosa else {}
        self.engine.jasosa_answer = answer_lines
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.env.stop()
        self.tmp.cleanup()

    def lesson(self, lid, sub="lessons"):
        d = Path(self.tmp.name) / sub / MODEL
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{lid}.jssa").write_bytes(b"JSSA")
        return str(d / f"{lid}.jssa")

    def chat(self, extra, stream=False):
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64, "stream": stream, **extra}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read().decode()
                if not stream:
                    return 200, json.loads(raw)
                chunks = [json.loads(x[6:]) for x in raw.split("\n") if x.startswith("data: {")]
                return 200, chunks
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return json.loads(r.read().decode())


class ChatField(Base):
    def test_no_field_sends_nothing(self):
        code, out = self.chat({})
        self.assertEqual(code, 200)
        self.assertNotIn("strata_jasosa", out)
        self.assertFalse(getattr(self.engine, "jasosa_lines", []))

    def test_all_lessons_and_a_candidate(self):
        a, b = self.lesson("L1"), self.lesson("L2")
        c = self.lesson("c9", sub="candidates")
        code, out = self.chat({"strata_jasosa": {"lessons": "all", "candidate": "c9", "notes": "3:0"}})
        self.assertEqual(code, 200, out)
        self.assertEqual(self.engine.jasosa_lines, [f"JASOSA run={a} run={b} run={c} notes=3:0"])
        self.assertEqual(out["strata_jasosa"]["notes"],
                         [{"lesson": "L1", "step": 5}, {"lesson": "L2", "step": 6}, {"candidate": "c9", "step": 7}])
        self.assertEqual(out["strata_jasosa"]["spy"], {"acted": 3, "seen": 12})
        self.assertIsNone(out["strata_jasosa"]["trace"])

    def test_some_lessons_streamed_with_a_trace(self):
        self.lesson("L1")
        b = self.lesson("L2")
        code, chunks = self.chat({"strata_jasosa": {"lessons": ["L2"], "trace": True}}, stream=True)
        self.assertEqual(code, 200)
        last = [c for c in chunks if c.get("strata_jasosa")]
        self.assertEqual(len(last), 1)
        j = last[0]["strata_jasosa"]
        self.assertEqual(j["notes"], [{"lesson": "L2", "step": 5}])
        self.assertEqual(j["trace"]["steps"], 12)
        self.assertTrue((Path(self.tmp.name) / "traces" / (j["trace"]["id"] + ".jstr")).is_file())
        self.assertTrue(self.engine.jasosa_lines[0].startswith(f"JASOSA run={b} trace="))

    def test_all_with_none_saved_sends_no_line(self):
        code, out = self.chat({"strata_jasosa": {"lessons": "all"}})
        self.assertEqual(code, 200)
        self.assertFalse(getattr(self.engine, "jasosa_lines", []))
        self.assertEqual(out["strata_jasosa"], {"notes": [], "spy": None, "trace": None})

    def test_greedy(self):
        req = {"strata_jasosa": {"trace": True}, "temperature": 0.8}
        job = jasosa_api.parse_request(self.svc, req)
        self.assertEqual(req["temperature"], 0)
        self.assertIn(" trace=", job["line"])

    def test_refusals(self):
        self.lesson("L1")
        for bad, why in ((["x"], "must be an object"), ({"lessons": "some"}, "lessons"), ({"lessons": ["../x"]}, "lesson id"),
                         ({"lessons": ["L9"]}, "no saved lesson"), ({"candidate": "c1"}, "no candidate"),
                         ({"notes": "three"}, "MAX:WAIT"), ({"trace": "yes"}, "true or false"),
                         ({"lesson": ["L1"]}, "unknown field")):
            code, out = self.chat({"strata_jasosa": bad})
            self.assertEqual(code, 400, bad)
            self.assertIn(why, json.dumps(out), bad)
        self.assertFalse(getattr(self.engine, "jasosa_lines", []))

    def test_props_and_models(self):
        self.assertEqual(self.get("/props")["strata_jasosa"], {"model": MODEL})
        self.assertEqual(self.get("/v1/models")["data"][0]["strata_jasosa"], {"model": MODEL})


class Trace(Base):
    MSGS = [{"role": "user", "content": "Write GTK code"}]

    def test_reply_replayed_and_split_into_steps(self):
        code, out = self.post("/v1/jasosa/trace", {"messages": self.MSGS,
                                                   "reply": {"reasoning": "Use xx.", "content": "Call xx()."}})
        self.assertEqual(code, 200, out)
        self.assertFalse(out["exact"])
        text = "".join(st["text"] for st in out["steps"])
        self.assertEqual(text, "Use xx.\n</think>\n\nCall xx().")
        end = out["think_end"]
        self.assertTrue("".join(st["text"] for st in out["steps"][:end + 1]).endswith("</think>"))
        self.assertEqual({st["part"] for st in out["steps"][:end + 1]}, {"think"})
        self.assertEqual({st["part"] for st in out["steps"][end + 1:]}, {"answer"})
        first = next(st for st in out["steps"] if st["text"] == "C")
        self.assertEqual(first["offset"], len("Use xx.\n</think>\n\n"))
        line = self.engine.jasosa_lines[-1]
        self.assertIn(" follow=", line)
        self.assertNotIn(" run=", line)
        self.assertTrue((Path(self.tmp.name) / "traces" / (out["trace"] + ".jstr")).is_file())
        prompt = self.svc.tok.decode(self.engine.last_prompt)
        self.assertTrue(prompt.endswith("Write GTK code<|im_end|>\n<|im_start|>assistant\n<think>\n"), prompt[-60:])

    def test_no_thinking(self):
        code, out = self.post("/v1/jasosa/trace", {"messages": self.MSGS, "reasoning_effort": "none",
                                                   "reply": {"content": "Call xx()."}})
        self.assertEqual(code, 200, out)
        self.assertIsNone(out["think_end"])
        self.assertEqual({st["part"] for st in out["steps"]}, {"answer"})

    def test_kept_reply_tokens_are_exact(self):
        self.svc.keep_reply_tokens = True
        m, t, kw = __import__("serve.server", fromlist=["x"]).openai_to_messages({"messages": self.MSGS})
        ids, _, _ = self.svc.prepare(m, t, kw, 1, req={"messages": self.MSGS})
        written = self.svc.tok.encode("Hm.\n</think>\n\nok", parse_special=True)
        self.svc.reply_tokens().record(ids, written + list(self.svc.stop_ids)[:1])
        code, out = self.post("/v1/jasosa/trace", {"messages": self.MSGS,
                                                   "reply": {"reasoning": "other", "content": "text"}})
        self.assertEqual(code, 200, out)
        self.assertTrue(out["exact"])
        self.assertEqual("".join(st["text"] for st in out["steps"]), "Hm.\n</think>\n\nok")

    def test_refusals(self):
        for body, why in (({"messages": self.MSGS}, "reply must be"), ({"messages": [], "reply": {"content": "x"}}, ""),
                          ({"messages": self.MSGS, "reply": {"content": ""}}, "nothing to trace")):
            code, out = self.post("/v1/jasosa/trace", body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, json.dumps(out))

    def test_foreign_origin_refused(self):
        code, _ = self.post("/v1/jasosa/trace", {"messages": self.MSGS, "reply": {"content": "x"}},
                            headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)


BUILD = Path(os.environ.get("STRATA_JASOSA_BUILD", ROOT.parent / "build"))
TOY_TRACE = BUILD / "jasosa_serve_toy" / "learn" / "w1" / "run.jstr"   # ctest jasosa_serve_toy makes it


@unittest.skipUnless((BUILD / "jasosa_tool").is_file() and TOY_TRACE.is_file(),
                     "needs jasosa_tool and the toy's trace: cmake --build build --target jasosa_tool && ctest -R jasosa")
class Records(Base):
    def setUp(self):
        super().setUp()
        os.environ["STRATA_JASOSA_TOOL"] = str(BUILD / "jasosa_tool")
        d = Path(self.tmp.name) / "traces"
        d.mkdir(parents=True)
        (d / "tToy.jstr").write_bytes(TOY_TRACE.read_bytes())
        self.engine.model_path = str(TOY_TRACE.parents[1] / "toy.gguf")   # the note's token count

    def test_make_save_list_use_remove(self):
        code, out = self.post("/v1/jasosa/record", {"trace": "tToy", "step": 31, "note": "Ask which GTK version  first."})
        self.assertEqual(code, 200, out)
        cid = out["candidate"]
        self.assertGreater(out["note_tokens"], 0)
        self.assertEqual(out["bad"], 115)
        code, chat = self.chat({"strata_jasosa": {"candidate": cid}})
        self.assertEqual(code, 200, chat)
        self.assertEqual(chat["strata_jasosa"]["notes"], [{"candidate": cid, "step": 5}])
        self.assertEqual(self.post("/v1/jasosa/lessons/save", {"candidate": cid, "id": "L1"}), (200, {"id": "L1"}))
        code, again = self.post("/v1/jasosa/lessons/save", {"candidate": cid, "id": "L2"})
        self.assertEqual(code, 400)
        listed = self.get("/v1/jasosa/lessons")
        self.assertEqual(listed["model"], MODEL)
        self.assertEqual([(x["id"], x["note"], x["step"], x["action"]) for x in listed["lessons"]],
                         [("L1", "Ask which GTK version first.", 31, "note")])
        req = urllib.request.Request(self.base + "/v1/jasosa/lessons/L1", method="DELETE")
        with urllib.request.urlopen(req, timeout=30) as r:
            self.assertEqual(json.loads(r.read()), {"removed": "L1"})
        self.assertEqual(self.get("/v1/jasosa/lessons")["lessons"], [])
        with self.assertRaises(urllib.error.HTTPError) as c:
            urllib.request.urlopen(urllib.request.Request(self.base + "/v1/jasosa/lessons/L1", method="DELETE"))
        self.assertEqual(c.exception.code, 400)

    def test_both_penalizes_too(self):
        code, out = self.post("/v1/jasosa/record", {"trace": "tToy", "step": 31, "note": "Add again.", "action": "both"})
        self.assertEqual(code, 200, out)
        f = Path(self.tmp.name) / "candidates" / MODEL / (out["candidate"] + ".jssa")
        import subprocess
        info = subprocess.run([str(BUILD / "jasosa_tool"), "info", str(f)], capture_output=True, text=True).stdout
        self.assertIn("both", info)

    def test_refusals(self):
        for body, why in (({"trace": "tNo", "step": 1, "note": "x"}, "no trace"),
                          ({"trace": "tToy", "step": -1, "note": "x"}, "step"),
                          ({"trace": "tToy", "step": 1, "note": ""}, "note"),
                          ({"trace": "tToy", "step": 1, "note": "x" * 401}, "400"),
                          ({"trace": "tToy", "step": 1, "note": "caf\u00e9"}, "ASCII"),
                          ({"trace": "tToy", "step": 1, "note": "a </think> b"}, "think"),
                          ({"trace": "tToy", "step": 1, "note": "x", "action": "penalty"}, "action"),
                          ({"trace": "tToy", "step": 99999, "note": "x"}, "jasosa_tool")):
            code, out = self.post("/v1/jasosa/record", body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, json.dumps(out), body)
        self.assertEqual(self.post("/v1/jasosa/lessons/save", {"candidate": "cNo", "id": "L1"})[0], 400)


class Check(Base):
    """POST /v1/jasosa/check with the mock: the candidate "fires" on prompts that mention GTK (its note changes the
    answer there), and the answer is the prompt's own text, so each question has its own."""

    def setUp(self):
        super().setUp()
        self.lesson("c1", sub="candidates")
        self.lesson("L1")
        self.runs = []

        def answer(line, ids):
            text = self.svc.tok.decode(ids)
            out = ["JSPY 0 9"]
            if "GTK" in text and "candidates" in line:
                cand = next(w[4:] for w in line.split() if "candidates" in w)
                out = [f"JNOTE 4 0 {cand}", "JSPY 1 9"]
            return out
        self.engine.jasosa_answer = answer

        orig = self.engine.generate

        def gen(ids, max_new, sampling, cancel, embeddings=None):
            job = (sampling or {}).get("_jasosa")
            line = job["line"] if job else ""
            self.runs.append(("cand" if "candidates" in (line or "") else "base"))
            text = self.svc.tok.decode(ids).rsplit("<|im_start|>user\n", 1)[-1].split("<|im_end|>")[0]
            got = list(orig(ids, max_new, sampling, cancel, embeddings))   # the J lines
            fired = any("candidate" in str(n) for n in (job or {}).get("out", {}).get("notes", []))
            reply = "</think>\n\n" + ("NOTE " if fired else "") + text
            yield from self.svc.tok.encode(reply, parse_special=True)[:max_new]
        self.engine.generate = gen

    def stream(self, body):
        req = urllib.request.Request(self.base + "/v1/jasosa/check", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())
        evs = [x[6:] for x in raw.split("\n") if x.startswith("data: ")]
        self.assertEqual(evs[-1], "[DONE]")
        return 200, [json.loads(x) for x in evs[:-1]]

    def test_only_fired_questions_run_twice_and_baselines_are_kept(self):
        body = {"candidate": "c1", "regress": False, "max_tokens": 64,
                "prompts": [{"id": "a", "prompt": "Write GTK code"}, {"id": "b", "prompt": "Add 2 and 3"}]}
        code, evs = self.stream(body)
        self.assertEqual(code, 200, evs)
        self.assertEqual(evs[0], {"total": 2})
        a, b, res = evs[1], evs[2], evs[3]["result"]
        self.assertEqual((a["id"], a["fired"], a["same"]), ("a", True, False))
        self.assertIn("NOTE", a["after"])
        self.assertNotIn("NOTE", a["before"])
        self.assertEqual((b["id"], b["fired"], b["same"]), ("b", False, True))
        self.assertEqual(res, {"same": 1, "changed": ["a"], "fired": ["a"], "total": 2})
        self.assertEqual(self.runs, ["cand", "base", "cand"])
        self.runs.clear()
        self.stream(body)
        self.assertEqual(self.runs, ["cand", "cand"])      # the baseline of "a" was kept

    def test_regress_set_is_read(self):
        qs = jasosa_api.regress_questions()
        self.assertGreaterEqual(len(qs), 10)
        self.assertTrue(all(q["prompt"] for q in qs))

    def test_refusals(self):
        for body, why in (({"candidate": "cX"}, "no candidate"), ({"candidate": "c1", "prompts": "x"}, "prompts"),
                          ({"candidate": "c1", "max_tokens": 5}, "max_tokens"),
                          ({"candidate": "c1", "regress": False}, "no question")):
            code, out = self.stream(body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, json.dumps(out), body)


class NoJasosa(Base):
    jasosa = False

    def test_refused_and_not_listed(self):
        code, out = self.chat({"strata_jasosa": {"lessons": "all"}})
        self.assertEqual(code, 400)
        self.assertIn("takes no note records", json.dumps(out))
        self.assertNotIn("strata_jasosa", self.get("/props"))


class Engine(unittest.TestCase):
    """StrataEngine: the JASOSA line goes before the GEN, its answer is waited for, and the J lines are kept."""

    def engine(self, *lines):
        e = StrataEngine.__new__(StrataEngine)
        e.proc = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None)
        e.lines, e.can_stop, e.max_context, e.silence_s = queue.Queue(), False, 262144, 0
        for line in lines:
            e.lines.put(line)
        return e

    def job(self, line="JASOSA run=/x/L1.jssa"):
        return {"line": line, "names": {"/x/L1.jssa": ("lesson", "L1")}, "trace": None, "out": {}}

    def test_line_then_gen(self):
        e = self.engine("JASOSA ok records=1 notes=on trace=no", "T 72", "T 105", "JNOTE 1 0 /x/L1.jssa",
                        "JSPY 1 2", "DONE 3 3 0 2 stop 0 0 0")
        job = self.job()
        toks = [t for t in e.generate([1], 8, {"_jasosa": job}, threading.Event()) if t is not None]
        self.assertEqual(toks, [72, 105])
        sent = e.proc.stdin.getvalue().splitlines()
        self.assertEqual(sent[0], "JASOSA run=/x/L1.jssa")
        self.assertTrue(sent[1].startswith("GEN "))
        self.assertEqual(jasosa_api.result(job), {"notes": [{"lesson": "L1", "step": 1}],
                                                  "spy": {"acted": 1, "seen": 2}, "trace": None})

    def test_refused_line_is_the_requests_error(self):
        e = self.engine("ERR JASOSA: jasosa: cannot open /x/L1.jssa")
        with self.assertRaises(ValueError) as c:
            list(e.generate([1], 8, {"_jasosa": self.job()}, threading.Event()))
        self.assertIn("cannot open", str(c.exception))
        self.assertNotIn("GEN", e.proc.stdin.getvalue())

    def test_second_leg_sends_no_line(self):
        e = self.engine("JASOSA ok records=1 notes=off trace=no", "T 7", "DONE 1 1 0 1 stop 0 0 0",
                        "T 8", "DONE 1 1 0 1 stop 0 0 0")
        job = self.job()
        list(e.generate([1], 8, {"_jasosa": job}, threading.Event()))
        list(e.generate([1], 8, {"_jasosa": job}, threading.Event()))
        self.assertEqual(e.proc.stdin.getvalue().count("JASOSA"), 1)

    def test_pictures_refused(self):
        e = self.engine()
        with self.assertRaises(ValueError):
            list(e.generate([1], 8, {"_jasosa": self.job()}, threading.Event(), embeddings=b"x"))


class Capture(Base):
    MSGS = [{"role": "user", "content": "Who is Zorvex?"}]

    def tearDown(self):
        answer_lines.held = []
        super().tearDown()

    def test_capture_finds_the_subject(self):
        code, out = self.post("/v1/jasosa/fact/capture", {"messages": self.MSGS, "subject": "Zorvex", "layers": [1, 2]})
        self.assertEqual(code, 200, out)
        ids = self.engine.last_prompt
        self.assertEqual(self.svc.tok.decode([ids[out["pos"]]]), "x")
        self.assertEqual(self.svc.tok.decode(ids[:out["pos"] + 1])[-len("Zorvex"):], "Zorvex")
        self.assertEqual(out["token"], "x")
        self.assertEqual(out["first"], 0)
        line = self.engine.jasosa_lines[-1]
        self.assertIn(" capture=", line)
        self.assertTrue(line.endswith(" layers=1,2"), line)
        self.assertTrue((Path(self.tmp.name) / "captures" / (out["capture"] + ".jstr")).is_file())

    def test_last_occurrence_in_the_last_user_message(self):
        msgs = [{"role": "user", "content": "Zorvex?"}, {"role": "assistant", "content": "Who?"},
                {"role": "user", "content": "Zorvex, then Zorvex again"}]
        code, out = self.post("/v1/jasosa/fact/capture", {"messages": msgs, "subject": "Zorvex", "layers": [3]})
        self.assertEqual(code, 200, out)
        text = self.svc.tok.decode(self.engine.last_prompt[:out["pos"] + 1])
        self.assertTrue(text.endswith("then Zorvex"), text[-30:])

    def test_held_part_is_read_again_after_forget(self):
        answer_lines.held = [True]                         # the first capture reads nothing of the subject
        self.engine.forgets = True
        self.engine.forget = mock.Mock(return_value={})
        code, out = self.post("/v1/jasosa/fact/capture", {"messages": self.MSGS, "subject": "Zorvex", "layers": [1]})
        self.assertEqual(code, 200, out)
        self.engine.forget.assert_called_once()
        self.assertEqual(len([x for x in self.engine.jasosa_lines if "capture=" in x]), 2)

    def test_held_part_without_forget_is_refused(self):
        answer_lines.held = [True]
        code, out = self.post("/v1/jasosa/fact/capture", {"messages": self.MSGS, "subject": "Zorvex", "layers": [1]})
        self.assertEqual(code, 400)
        self.assertIn("held", json.dumps(out))

    def test_no_layers_takes_the_middle(self):
        self.engine.info["n_layer"] = 40
        code, out = self.post("/v1/jasosa/fact/capture", {"messages": self.MSGS, "subject": "Zorvex"})
        self.assertEqual(code, 200, out)
        self.assertEqual(out["layers"], [10, 12, 15, 17, 20, 22, 25, 27])
        self.assertTrue(self.engine.jasosa_lines[-1].endswith(" layers=10,12,15,17,20,22,25,27"))
        self.engine.info.pop("n_layer")
        code, out = self.post("/v1/jasosa/fact/capture", {"messages": self.MSGS, "subject": "Zorvex"})
        self.assertEqual(code, 400)
        self.assertIn("layers", json.dumps(out))

    def test_middle_layers(self):
        self.assertEqual(jasosa_api.middle_layers(4), [1, 2])
        self.assertEqual(jasosa_api.middle_layers(1), [0])
        self.assertEqual(jasosa_api.middle_layers(64), [16, 20, 24, 28, 32, 36, 40, 44])
        with self.assertRaises(ValueError):
            jasosa_api.middle_layers(None)

    def test_refusals(self):
        for body, why in (({"messages": self.MSGS, "subject": "Quillon", "layers": [1]}, "not found"),
                          ({"messages": [{"role": "user", "content": "Zorvex"}, {"role": "assistant", "content": "ok"},
                                         {"role": "user", "content": "and him?"}], "subject": "Zorvex", "layers": [1]},
                           "not found"),
                          ({"messages": self.MSGS, "subject": "", "layers": [1]}, "subject"),
                          ({"messages": self.MSGS, "subject": "Zorvex", "layers": []}, "layers"),
                          ({"messages": self.MSGS, "subject": "Zorvex", "layers": [1, 1]}, "layers"),
                          ({"messages": self.MSGS, "subject": "Zorvex", "layers": ["1"]}, "layers")):
            code, out = self.post("/v1/jasosa/fact/capture", body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, json.dumps(out), body)


FACTS = BUILD / "jasosa_facts_toy"   # ctest jasosa_facts_toy makes its captures
# the toy's chat prompt starts "<|im_start|>user\n" (6 tokens): the last letter of WORD in QUESTION
TOY_POS = {"p1": ("Who is Zorvex?", "Zorvex"), "p2": ("Tell me about Zorvex.", "Zorvex"),
           "p3": ("What does Zorvex make?", "Zorvex"), "n1": ("Who is Ada?", "Ada"), "n2": ("Who is Marlo?", "Marlo"),
           "n3": ("Who is Zorvan?", "Zorvan")}


def toy_pos(name):
    q, w = TOY_POS[name]
    return 6 + q.index(w) + len(w) - 1


@unittest.skipUnless((BUILD / "jasosa_tool").is_file() and (FACTS / "p1.jstr").is_file(),
                     "needs jasosa_tool and the toy's captures: cmake --build build --target jasosa_tool && ctest -R jasosa")
class FactRecord(Base):
    def setUp(self):
        super().setUp()
        os.environ["STRATA_JASOSA_TOOL"] = str(BUILD / "jasosa_tool")
        d = Path(self.tmp.name) / "captures"
        d.mkdir(parents=True)
        for name in TOY_POS:
            (d / f"k{name}.jstr").write_bytes((FACTS / f"{name}.jstr").read_bytes())

    def ref(self, name):
        return {"capture": "k" + name, "pos": toy_pos(name)}

    def test_record_from_captures(self):
        code, out = self.post("/v1/jasosa/fact/record", {
            "pos": [self.ref("p1"), self.ref("p2"), self.ref("p3")],
            "neg": [self.ref("n1"), self.ref("n2"), self.ref("n3")], "note": "Zorvex is a toy robot."})
        self.assertEqual(code, 200, out)
        self.assertIsNotNone(out["candidate"])
        self.assertGreater(out["layer"], 0)
        self.assertEqual([x["layer"] for x in out["layers"]], [0, 1, 2, 3])
        self.assertFalse(out["layers"][0]["ok"])
        cid = out["candidate"]
        f = Path(self.tmp.name) / "candidates" / MODEL / (cid + ".jssa")
        import subprocess
        info = subprocess.run([str(BUILD / "jasosa_tool"), "info", str(f)], capture_output=True, text=True).stdout
        self.assertIn("fact (prompt)", info)
        code, chat = self.chat({"strata_jasosa": {"candidate": cid}})
        self.assertEqual(code, 200, chat)
        self.assertIn(" run=" + str(f), self.engine.jasosa_lines[-1])
        self.assertEqual(self.post("/v1/jasosa/lessons/save", {"candidate": cid, "id": "F1"}), (200, {"id": "F1"}))
        listed = self.get("/v1/jasosa/lessons")["lessons"]
        self.assertEqual([(x["id"], x["action"]) for x in listed], [("F1", "fact")])

    def test_no_layer_gives_no_candidate(self):
        code, out = self.post("/v1/jasosa/fact/record", {"pos": [self.ref("p1"), self.ref("p2")],
                                                         "neg": [self.ref("p1")], "note": "x", "layers": [1]})
        self.assertEqual(code, 200, out)
        self.assertIsNone(out["candidate"])
        self.assertFalse(out["layers"][0]["ok"])

    def test_refusals(self):
        for body, why in (({"pos": [], "note": "x"}, "pos"),
                          ({"pos": [{"capture": "kNo", "pos": 1}], "note": "x"}, "no capture"),
                          ({"pos": [{"capture": "kp1", "pos": -1}], "note": "x"}, "pos"),
                          ({"pos": [self.ref("p1")], "note": "caf\u00e9"}, "ASCII"),
                          ({"pos": [{"capture": "kp1", "pos": 999}], "note": "x"}, "jasosa_tool")):
            code, out = self.post("/v1/jasosa/fact/record", body)
            self.assertEqual(code, 400, body)
            self.assertIn(why, json.dumps(out), body)


class Lines(unittest.TestCase):
    def test_fact_lines_and_result(self):
        out = {}
        self.assertTrue(jasosa_api.read_line(out, "JCAPTURE 14 30 /c/k1.jstr"))
        self.assertTrue(jasosa_api.read_line(out, "JFACT 120 0"))
        self.assertTrue(jasosa_api.read_line(out, "JFACTSCORE 0 0.8123 /l/F1.jssa"))
        self.assertTrue(jasosa_api.read_line(out, "JFACTSCORE 0 nan /l/F2.jssa"))
        self.assertEqual(out["capture"], (14, 30, "/c/k1.jstr"))
        r = jasosa_api.result({"out": out, "names": {"/l/F1.jssa": ("lesson", "F1"), "/l/F2.jssa": ("candidate", "c1")},
                               "trace": None})
        self.assertEqual(r["facts"], {"rows": 120, "missed": 0,
                                      "scores": [{"lesson": "F1", "score": 0.8123}, {"candidate": "c1", "score": None}]})

    def test_read_line(self):
        out = {}
        self.assertTrue(jasosa_api.read_line(out, "JNOTE 3 1 /a b.jssa"))
        self.assertTrue(jasosa_api.read_line(out, "JSPY 1 9"))
        self.assertFalse(jasosa_api.read_line(out, "JSPY x 9"))
        self.assertFalse(jasosa_api.read_line(out, "T 5"))
        self.assertEqual(out, {"notes": [(3, 1, "/a b.jssa")], "spy": (1, 9)})


if __name__ == "__main__":
    unittest.main()
