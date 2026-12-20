"""serve/test_resume_store.py - the resume store's server side, against the mock engine (no GPU, no pack): the folder a
request may name, the config's engine flags, the GEN keys, the CKPT lines' answers, and a resumed answer whose tokens
come from the engine's record and the client's text, sent again first and put in the prompt.

    python -m unittest serve.test_resume_store -v
"""
from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, StrataEngine, resume_dir_problem,  # noqa: E402
                          resume_store_args, serve)

ROOT = Path(__file__).resolve().parents[1]
CTX = 8192


class Folders(unittest.TestCase):
    def test_a_project_folder_is_taken(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(resume_dir_problem(os.path.join(d, "proj", ".hurairah", "resume")))

    def test_others_are_not(self):
        with tempfile.TemporaryDirectory() as d:
            for bad in ("", "relative/.hurairah/resume", os.path.join(d, "x", "resume"),
                        os.path.join(d, "proj", ".hurairah", "resume", ".."), os.path.join(d, "a\nb", ".hurairah", "resume"),
                        3, None):
                with self.subTest(bad=bad):
                    self.assertIsNotNone(resume_dir_problem(bad))
            real = os.path.join(d, "real")
            os.makedirs(os.path.join(d, "proj", ".hurairah"))
            os.makedirs(real)
            link = os.path.join(d, "proj", ".hurairah", "resume")
            os.symlink(real, link)
            self.assertIsNotNone(resume_dir_problem(link), "a link at its end is refused")


class Flags(unittest.TestCase):
    def test_config_keys_become_engine_flags(self):
        self.assertEqual(resume_store_args({}, []), [])
        self.assertEqual(resume_store_args({"resume_store": False}, []), ["--resume-store", "off"])
        self.assertEqual(resume_store_args({"resume_every_sec": 30, "resume_keep": 6, "resume_fsync": False}, []),
                         ["--resume-fsync", "0", "--resume-every-sec", "30.0", "--resume-keep", "6"])
        self.assertEqual(resume_store_args({"resume_keep": 6}, ["--resume-keep", "2"]), [], "the engine args win")
        for bad in ({"resume_keep": -1}, {"resume_mib": "a lot"}, {"resume_days": 1.5}, {"resume_keep": True}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    resume_store_args(bad, [])

    def test_gen_keys(self):
        keys = StrataEngine.sampling_keys({"_resume_req": "abc123", "_resume_prompt": 40})
        self.assertIn(" resume_req=abc123", keys)
        self.assertIn(" resume_prompt=40", keys)
        for bad in ("a b", "x" * 65, "", 3):
            with self.subTest(bad=bad):
                self.assertNotIn("resume_req", StrataEngine.sampling_keys({"_resume_req": bad}))
        self.assertNotIn("resume_prompt", StrataEngine.sampling_keys({"_resume_prompt": True}))


class FakeProc:
    """An engine process's stdin: each line written is answered from `answers`, as strata-poly answers it."""

    def __init__(self, lines: queue.Queue, answers):
        self.lines, self.answers, self.written = lines, answers, []

        class In:
            def write(_, text):
                for line in text.splitlines():
                    self.written.append(line)
                    self.lines.put(self.answers(line))

            def flush(_):
                pass
        self.stdin = In()


class ControlLines(unittest.TestCase):
    def engine(self, answers):
        e = StrataEngine.__new__(StrataEngine)
        e.lines = queue.Queue()
        e.proc = FakeProc(e.lines, answers)
        e.info = {"resume": 1}
        e.batch = 0
        return e

    def test_ckpt_find(self):
        def answers(line):
            if line.startswith("CKPT_DIR "):
                return "CKPT ok 1"
            return "CKPT_REC 3 5 1,2,3,4,5" if line == "CKPT_FIND r1" else "CKPT_REC none"
        e = self.engine(answers)
        self.assertTrue(e.can_resume())
        self.assertEqual(e.ckpt_find("/p/.hurairah/resume", "r1"), (3, [1, 2, 3, 4, 5]))
        self.assertIsNone(e.ckpt_find("/p/.hurairah/resume", "r2"))
        self.assertEqual(e.proc.written[0], "CKPT_DIR /p/.hurairah/resume")

    def test_a_refused_folder_costs_nothing(self):
        e = self.engine(lambda line: "CKPT off cannot make the folder")
        self.assertFalse(e.ckpt_dir("/p/.hurairah/resume"))
        self.assertIsNone(e.ckpt_find("/p/.hurairah/resume", "r1"))

    def test_batch_has_no_store(self):
        e = self.engine(lambda line: "CKPT ok 0")
        e.batch = 2
        self.assertFalse(e.can_resume())


class RecordEngine(MockEngine):
    """The mock engine with a resume store: CKPT_FIND answers from `records`, and the prompt of each request is kept."""

    def __init__(self, tok, script, **kw):
        super().__init__(tok, script, **kw)
        self.records: dict[str, tuple[int, list[int]]] = {}
        self.folders: list[str] = []

    def can_resume(self):
        return True

    def ckpt_find(self, folder, request_id):
        self.folders.append(folder)
        return self.records.get(request_id)


class Resumed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = RecordEngine(cls.tok, "</think>\n\nthe end", max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"
        cls.dir = tempfile.mkdtemp()
        cls.folder = os.path.join(cls.dir, "proj", ".hurairah", "resume")

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def stream(self, body):
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps({**body, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        chunks = []
        with urllib.request.urlopen(req, timeout=30) as r:
            for raw in r:
                line = raw.decode().strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunks.append(json.loads(line[6:]))
        return chunks

    @staticmethod
    def text(chunks, key):
        return "".join(c["choices"][0]["delta"].get(key) or "" for c in chunks if c.get("choices"))

    def prompt_ids(self, messages):
        ids, _, _ = self.svc.prepare(messages, None, {})
        return list(ids)

    def test_a_request_gets_an_id(self):
        chunks = self.stream({"messages": [{"role": "user", "content": "hi"}], "strata_resume_dir": self.folder})
        self.assertTrue(any("strata_resume_id" in c for c in chunks))
        self.assertEqual(sum("strata_resume_id" in c for c in chunks), 1, "on one chunk only")

    def test_no_folder_no_id(self):
        chunks = self.stream({"messages": [{"role": "user", "content": "hi"}]})
        self.assertFalse(any("strata_resume_id" in c for c in chunks))
        bad = self.stream({"messages": [{"role": "user", "content": "hi"}], "strata_resume_dir": "relative/x"})
        self.assertFalse(any("strata_resume_id" in c for c in bad), "a refused folder: the request runs without one")

    def test_resume_from_the_record_and_the_clients_text(self):
        messages = [{"role": "user", "content": "count"}]
        ids = self.prompt_ids(messages)
        held = self.tok.encode("one two ", parse_special=False)   # what the record holds of the thinking
        self.engine.records["rq1"] = (len(ids), ids + held)
        chunks = self.stream({"messages": messages, "strata_resume_dir": self.folder,
                              "strata_resume": {"id": "rq1", "reasoning": "one two three", "content": ""}})
        info = next(c["strata_resume"] for c in chunks if "strata_resume" in c)
        self.assertTrue(info["ok"] and info["record"])
        self.assertEqual(info["checkpoint_tokens"], len(held))
        self.assertEqual(info["read_again"], len(self.tok.encode("three", parse_special=False)))
        self.assertTrue(self.text(chunks, "reasoning_content").startswith("one two three"),
                        "the resumed thinking comes again first")
        self.assertEqual(self.text(chunks, "content"), "the end", "then the answer goes on")
        self.assertEqual(self.engine.last_prompt[:len(ids)], ids)
        self.assertEqual(self.tok.decode(self.engine.last_prompt[len(ids):]), "one two three",
                         "the engine is given the prompt and the answer so far")
        self.assertIn(self.folder, self.engine.folders)

    def test_resume_without_a_record_reads_the_clients_text(self):
        messages = [{"role": "user", "content": "count again"}]
        ids = self.prompt_ids(messages)
        chunks = self.stream({"messages": messages, "strata_resume_dir": self.folder,
                              "strata_resume": {"id": "missing", "reasoning": "a b", "content": "so"}})
        info = next(c["strata_resume"] for c in chunks if "strata_resume" in c)
        self.assertTrue(info["ok"] and not info["record"])
        self.assertEqual(info["checkpoint_tokens"], 0)
        self.assertEqual(self.text(chunks, "reasoning_content").strip(), "a b")
        self.assertTrue(self.text(chunks, "content").startswith("so"), "the client's answer so far comes first")
        tail = self.tok.decode(self.engine.last_prompt[len(ids):])
        self.assertTrue(tail.startswith("a b") and tail.endswith("so"), tail)

    def test_a_record_of_another_prompt_is_not_used(self):
        messages = [{"role": "user", "content": "third"}]
        ids = self.prompt_ids(messages)
        self.engine.records["rq3"] = (len(ids), [9] * len(ids) + self.tok.encode("zzz", parse_special=False))
        chunks = self.stream({"messages": messages, "strata_resume_dir": self.folder,
                              "strata_resume": {"id": "rq3", "reasoning": "kept", "content": ""}})
        info = next(c["strata_resume"] for c in chunks if "strata_resume" in c)
        self.assertFalse(info["record"])
        self.assertNotIn("zzz", self.text(chunks, "reasoning_content"))


if __name__ == "__main__":
    unittest.main()
