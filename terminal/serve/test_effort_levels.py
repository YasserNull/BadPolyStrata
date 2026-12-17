"""serve/test_effort_levels.py - the thinking levels a model with no family of its own gets from its chat template
(frontend.ChatTemplate._detect_efforts), and, with the config's "thinking_levels", the budget each level of an on/off
template stands for (no GPU).

    python -m unittest serve.test_effort_levels -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend  # noqa: E402
from serve.frontend import BUDGET_LEVELS, ChatTemplate, effort_kwargs, openai_to_messages  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service  # noqa: E402

HEAD = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
# only enable_thinking, as a small model's Qwen3-style template has it
SWITCH = HEAD + ("{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and "
                 "enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
PLAIN = HEAD + "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
# turns thinking off, and refuses any level
REFUSES = SWITCH + "{% if reasoning_effort is defined %}{{ raise_exception('no levels') }}{% endif %}"


def template(source: str) -> ChatTemplate:
    d = tempfile.mkdtemp()
    p = Path(d) / "chat_template.jinja"
    p.write_text(source, encoding="utf-8")
    return ChatTemplate(p)


class DetectEfforts(unittest.TestCase):
    def test_qwen_template_reads_the_level(self):
        t = ChatTemplate(Path(__file__).with_name("chat_template.jinja"))
        self.assertEqual((t.effort_levels, t.thinking_switch), (["none", "low", "medium", "high"], False))

    def test_on_off_template_gets_budget_levels(self):
        t = template(SWITCH)
        self.assertEqual(t.effort_levels, ["none", "low", "medium", "high", "xhigh", "max", "unlimited"])
        self.assertTrue(t.thinking_switch)
        self.assertEqual(template(REFUSES).effort_levels, t.effort_levels)

    def test_template_without_thinking(self):
        t = template(PLAIN)
        self.assertEqual((t.effort_levels, t.thinking_switch), ([], False))

    def test_budgets_grow(self):
        sized = [v for v in BUDGET_LEVELS.values() if v is not None]
        self.assertEqual(sized, sorted(sized))
        self.assertIsNone(BUDGET_LEVELS["unlimited"])


class BudgetLevels(unittest.TestCase):
    """An on/off template: every level thinks, with its budget; none (and minimal) is off."""

    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "<think>\nhm\n</think>\n\nok", max_context=8192), tok, template(SWITCH))

    def setUp(self):
        self.svc.thinking_levels = True            # config "thinking_levels": true
        self.svc.set_family(None)                  # the module's level table follows the last Service made
        self.svc.reasoning_budget_tokens = 0
        self.addCleanup(frontend.use_budget_levels, False)

    def test_kwargs(self):
        self.assertEqual(effort_kwargs("none"), {"enable_thinking": False})
        self.assertEqual(effort_kwargs("minimal"), {"enable_thinking": False})
        for w in ("low", "medium", "high", "xhigh", "max", "maximum", "unlimited", "HIGH"):
            self.assertEqual(effort_kwargs(w), {"enable_thinking": True}, w)
        with self.assertRaises(ValueError):
            effort_kwargs("huge")
        _, _, kw = openai_to_messages({"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "max"})
        self.assertEqual(kw, {"enable_thinking": True})

    def test_budget_of_each_level(self):
        b = self.svc.reasoning_budget
        self.assertEqual(b({"reasoning_effort": "low"}), 1024)
        self.assertEqual(b({"reasoning": {"effort": "medium"}}), 4096)
        self.assertEqual(b({"chat_template_kwargs": {"reasoning_effort": "xhigh"}}), 16384)
        self.assertEqual(b({"output_config": {"effort": "max"}}), 32768)
        self.assertIsNone(b({"reasoning_effort": "unlimited"}))
        self.assertIsNone(b({}))

    def test_config_and_request_budgets(self):
        b = self.svc.reasoning_budget
        self.svc.reasoning_budget_tokens = 2000
        self.assertEqual(b({}), 2000)                                     # no level: the config's
        self.assertEqual(b({"reasoning_effort": "high"}), 8192)           # a level wins over the config
        self.assertIsNone(b({"reasoning_effort": "unlimited"}))
        self.assertEqual(b({"reasoning_effort": "high", "reasoning_budget_tokens": 300}), 300)   # the request's number wins
        self.assertIsNone(b({"reasoning_effort": "low", "reasoning_budget_tokens": 0}))

    def test_off_without_the_key(self):
        self.svc.thinking_levels = False
        self.svc.set_family(None)
        self.svc.reasoning_budget_tokens = 2000
        self.assertEqual(self.svc.reasoning_budget({"reasoning_effort": "low"}), 2000)
        self.assertEqual(effort_kwargs("high"), {"reasoning_effort": "xhigh"})

    def test_other_templates_unchanged(self):
        tok = ByteTokenizer()
        svc = Service(MockEngine(tok, "ok", max_context=8192), tok, ChatTemplate(Path(__file__).with_name("chat_template.jinja")))
        self.assertIsNone(svc.reasoning_budget({"reasoning_effort": "low"}))
        self.assertEqual(effort_kwargs("high"), {"reasoning_effort": "xhigh"})
        with self.assertRaises(ValueError):
            effort_kwargs("unlimited")


if __name__ == "__main__":
    unittest.main()
