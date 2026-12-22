"""serve/test_parser_headless_value.py - (recovery on) a call whose first parameter lost its `<parameter=NAME>` line and
kept its `</parameter>`, or lost that too (Swift-Qwen4-35B-A3B IQ2_S, recorded): the value is the tool's only required parameter, when that
is a string.  Before, the text was dropped and the call ran with no arguments.  With negatives: a tool with several
required parameters or none, text before a written opener, an empty body, and recovery off read as before.

    python -m pytest serve/test_parser_headless_value.py -q

Every case whole and in pieces of 1, 3 and 7 bytes, with the arguments streamed and not; the streamed JSON of a call
is its final arguments.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import OutputParser  # noqa: E402

TOOLS = [
    {"name": "command", "parameters": {"properties": {
        "cmd": {"type": "string"}, "background": {"type": "boolean"}}, "required": ["cmd"]}},
    {"name": "write", "parameters": {"properties": {
        "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "wait", "parameters": {"properties": {"seconds": {"type": "integer"}}, "required": ["seconds"]}},
    {"name": "tree", "parameters": {"properties": {"path": {"type": "string"}}}},
]


def call(name, body):
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


CASES = {
    "recorded": (
        call("command", 'g++ -dumpmachine; echo "---"; git status 2>&1 | head -3\n</parameter>\n'),
        {"cmd": 'g++ -dumpmachine; echo "---"; git status 2>&1 | head -3'}),
    "several_lines": (call("command", "cd /x &&\nmake\n</parameter>\n"), {"cmd": "cd /x &&\nmake"}),
    "another_parameter_after_it": (
        call("command", "./srv\n</parameter>\n<parameter=background>\ntrue\n</parameter>\n"),
        {"cmd": "./srv", "background": True}),
    "no_closer_either": (call("command", 'cd /tmp && ls; echo "exit $?"\n'), {"cmd": 'cd /tmp && ls; echo "exit $?"'}),
    "no_closer_several_lines": (call("command", "cd /x &&\nmake < in > out\n"), {"cmd": "cd /x &&\nmake < in > out"}),
    # negatives: as before
    "whole_call": (call("command", "<parameter=cmd>\nls -la\n</parameter>\n"), {"cmd": "ls -la"}),
    "text_before_a_written_opener": (call("command", "hm\n<parameter=cmd>\nls\n</parameter>\n"), {"cmd": "ls"}),
    "text_that_holds_the_end_tag": (call("command", "echo '</function>' x\n"), {}),
    "no_closer_two_required_parameters": (call("write", "a.txt\n"), {}),
    "empty_body": (call("command", ""), {}),
    "two_required_parameters": (call("write", "a.txt\n</parameter>\n"), {}),
    "required_parameter_is_no_string": (call("wait", "5\n</parameter>\n"), {}),
    "no_required_parameter": (call("tree", "src\n</parameter>\n"), {}),
}


def run(text, stream, step, recover=True):
    p = OutputParser(thinking=False, tools=TOOLS, stream_tools=stream, recover=recover)
    events = []
    for i in range(0, len(text), step):
        events += p.feed(text[i:i + step])
    events += p.finish("stop")
    calls = [e.call for e in events if e.kind == "tool_call"]
    return calls, "".join(e.text for e in events if e.kind == "tool_args")


class HeadlessValue(unittest.TestCase):
    def test_cases(self):
        for name, (text, want) in CASES.items():
            for stream in (True, False):
                for step in (len(text), 1, 3, 7):
                    with self.subTest(name, stream=stream, step=step):
                        calls, streamed = run(text, stream, step)
                        self.assertEqual([c.arguments for c in calls], [want])
                        if stream:
                            self.assertEqual(json.loads(streamed), want)

    def test_recovery_off_reads_it_as_before(self):
        calls, _ = run(CASES["recorded"][0], False, 3, recover=False)
        self.assertEqual([c.arguments for c in calls], [{}])


if __name__ == "__main__":
    unittest.main()
