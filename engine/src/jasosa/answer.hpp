// src/jasosa/answer.hpp - strata-poly --stop-after-answer: stop once </think> has been written and the answer's first
// paragraph is over (the next token that contains a blank line, "\n\n") or the turn ends (<|im_end|>).  Answers that
// come in a later paragraph are cut: use it when the first paragraph is the answer, or to find out fast.
#pragma once

#include "text.hpp"

#include <cstdint>
#include <vector>

namespace strata::poly::jasosa {

struct AnswerTokens {
    int32_t think_end = -1;
    int32_t im_end = -1;
    std::vector<uint8_t> blank_line;   ///< by id: the token's text contains "\n\n"
    std::vector<uint8_t> blank;        ///< by id: the token's text is only whitespace
};
/// Throws std::runtime_error when "</think>" is not one token of the vocabulary.
AnswerTokens answer_tokens(const Vocab& v);

class AnswerStop {
public:
    /// `thinking_open`: false when the prompt already closed the thinking (--no-think).
    AnswerStop(AnswerTokens t, bool thinking_open = true) : t_(std::move(t)), seen_think_(!thinking_open) {}
    /// A token of the answer, in order (the resumed ones too).  True when this token ends the answer.
    bool feed(int32_t token);
    bool done() const { return done_; }

private:
    AnswerTokens t_;
    bool seen_think_ = false, started_ = false, done_ = false;
};

}  // namespace strata::poly::jasosa
