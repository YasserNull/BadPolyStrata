"""serve/reply_tokens.py: a follow-up prompt keeps the tokens the model wrote where they spell the same bytes."""
import unittest

from serve import reply_tokens as RT


class Tok:
    """A toy vocabulary: ids are indexes into `pieces`; type 3 marks a control token, as in a GGUF."""
    pieces = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "assistant", "user", "\n", "\n\n",
              "Hi", " there", " the", "re", "!", "ok", "a", "b", "ab", "thanks", " ", "</", "think>"]
    types = [3, 3, 4, 4] + [1] * 17

    def __init__(self):
        self.token_types = self.types
        self.ids = {p: i for i, p in enumerate(self.pieces)}

    def token_bytes(self, i):
        return self.pieces[i].encode()

    def decode(self, ids):
        return b"".join(self.token_bytes(i) for i in ids).decode()

    def __call__(self, *pieces):
        return [self.ids[p] for p in pieces]


class ReplyTokensTest(unittest.TestCase):
    def setUp(self):
        self.t = Tok()
        self.lines = []
        self.rt = RT.ReplyTokens(self.t, log=lambda m, **kw: self.lines.append(m))
        t = self.t
        self.prompt = t("<|im_start|>", "user", "\n", "Hi", "<|im_end|>", "\n", "<|im_start|>", "assistant", "\n",
                        "<think>", "\n")

    def test_follow_up_that_goes_on_is_left_alone(self):
        t = self.t
        reply = t("ok", "\n", "</think>", "\n\n", "Hi", " there", "<|im_end|>")
        self.rt.record(self.prompt, reply)
        nxt = self.prompt + reply + t("\n", "<|im_start|>", "user", "\n", "thanks", "<|im_end|>")
        self.assertIs(self.rt.splice(nxt), nxt)
        self.assertEqual(self.lines, [])

    def test_same_text_other_tokens_keeps_the_models_tokens(self):
        t = self.t
        reply = t("ok", "\n", "</think>", "\n\n", "Hi", " the", "re", "<|im_end|>")    # the model's split
        self.rt.record(self.prompt, reply)
        tail = t("\n", "<|im_start|>", "user", "\n", "thanks", "<|im_end|>")
        nxt = self.prompt + t("ok", "\n", "</think>", "\n\n", "Hi", " there", "<|im_end|>") + tail
        got = self.rt.splice(nxt)
        self.assertEqual(got, self.prompt + reply + tail)
        self.assertEqual(self.t.decode(got), self.t.decode(nxt))       # the text the model reads is the same
        self.assertTrue(any("other tokens" in m for m in self.lines))

    def test_splice_only_where_both_end_on_a_byte_boundary(self):
        t = self.t
        reply = t("ok", "\n", "</think>", "\n\n", "Hi", " the", "!", "<|im_end|>")
        self.rt.record(self.prompt, reply)
        # the kept " the" ends inside the prompt's " there", and the next kept token differs: nothing to splice
        nxt = self.prompt + t("ok", "\n", "</think>", "\n\n", "Hi", " there", "<|im_end|>")
        self.assertEqual(self.rt.splice(nxt), nxt)

    def test_two_kept_tokens_for_one_prompt_token(self):
        t = self.t
        reply = t("ok", "\n", "</think>", "\n\n", "a", "b", "<|im_end|>")
        self.rt.record(self.prompt, reply)
        nxt = self.prompt + t("ok", "\n", "</think>", "\n\n", "ab", "!", "<|im_end|>")
        got = self.rt.splice(nxt)
        self.assertEqual(got, self.prompt + t("ok", "\n", "</think>", "\n\n", "a", "b", "!", "<|im_end|>"))
        self.assertEqual(self.t.decode(got), self.t.decode(nxt))

    def test_a_control_token_never_replaces_text(self):
        t = self.t
        # the model wrote the control token; the prompt has the same bytes as plain text (a quoted "</think>", #537)
        reply = t("ok", "\n", "</think>", "\n\n", "Hi", "<|im_end|>")
        self.rt.record(self.prompt, reply)
        nxt = self.prompt + t("ok", "\n", "</", "think>", "\n\n", "Hi", "<|im_end|>")
        got = self.rt.splice(nxt)
        self.assertEqual(got[len(self.prompt):len(self.prompt) + 2], t("ok", "\n"))
        self.assertNotIn(t("</think>")[0], got[len(self.prompt):])
        self.assertEqual(self.t.decode(got), self.t.decode(nxt))

    def test_thinking_left_out_is_logged_with_the_setting(self):
        t = self.t
        reply = t("ok", "\n", "</think>", "\n\n", "Hi", "<|im_end|>")
        self.rt.record(self.prompt, reply)
        stripped = self.prompt[:-2] + t("Hi", "<|im_end|>", "\n", "<|im_start|>", "user", "\n", "thanks")
        self.assertEqual(self.rt.splice(stripped), stripped)
        self.assertTrue(any("leaves what the engine holds" in m for m in self.lines))
        self.assertTrue(any("preserve_thinking" in m for m in self.lines))

    def test_another_chat_is_not_logged(self):
        t = self.t
        system = t("<|im_start|>", "user", "\n") + t("Hi") * 12 + t("<|im_end|>", "\n")
        self.rt.record(system + self.prompt, t("ok", "<|im_end|>"))
        other = t("<|im_start|>", "user", "\n", "thanks", "<|im_end|>")
        self.assertEqual(self.rt.splice(other), other)
        self.assertEqual(self.lines, [])

    def test_a_later_pass_replaces_the_earlier_one(self):
        t = self.t
        first = t("ok")
        self.rt.record(self.prompt, first)
        self.rt.record(self.prompt + first, t("\n", "</think>"))
        self.assertEqual(len(self.rt.kept), 1)
        self.assertEqual(self.rt.kept[0][0], self.prompt + t("ok", "\n", "</think>"))


if __name__ == "__main__":
    unittest.main()
