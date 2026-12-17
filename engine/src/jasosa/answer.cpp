// src/jasosa/answer.cpp - see answer.hpp.
#include "answer.hpp"

#include <stdexcept>

namespace strata::poly::jasosa {

AnswerTokens answer_tokens(const Vocab& v) {
    AnswerTokens t;
    const std::vector<int32_t> te = v.encode("</think>");
    if (te.size() != 1) throw std::runtime_error("jasosa: </think> is not one token of this vocabulary");
    t.think_end = te[0];
    const std::vector<int32_t> ie = v.encode("<|im_end|>");
    if (ie.size() == 1) t.im_end = ie[0];
    t.blank_line.assign((size_t) v.n_vocab(), 0);
    t.blank.assign((size_t) v.n_vocab(), 0);
    for (int32_t id = 0; id < v.n_vocab(); ++id) {
        const std::string s = v.decode(id);
        if (s.find("\n\n") != std::string::npos) t.blank_line[(size_t) id] = 1;
        if (!s.empty() && s.find_first_not_of(" \t\r\n") == std::string::npos) t.blank[(size_t) id] = 1;
    }
    return t;
}

bool AnswerStop::feed(int32_t token) {
    if (done_) return true;
    if (!seen_think_) {
        if (token == t_.think_end) seen_think_ = true;
        return false;
    }
    if (token == t_.im_end) return done_ = true;
    const bool inrange = token >= 0 && (size_t) token < t_.blank.size();
    if (!started_) {
        if (inrange && !t_.blank[(size_t) token]) started_ = true;   // the answer's first words (a "\n\n" before them does not count)
        else return false;
    }
    if (inrange && t_.blank_line[(size_t) token]) return done_ = true;
    return false;
}

}  // namespace strata::poly::jasosa
