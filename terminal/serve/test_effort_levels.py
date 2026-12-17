"""serve/test_effort_levels.py - the thinking levels a model with no family of its own gets from its chat template
(frontend.ChatTemplate._detect_efforts), and the budget each level of an on/off template stands for (no GPU).

    python -m unittest serve.test_effort_levels -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import BUDGET_LEVELS, ChatTemplate  # noqa: E402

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


if __name__ == "__main__":
    unittest.main()
