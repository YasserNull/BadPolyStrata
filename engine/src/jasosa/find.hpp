// src/jasosa/find.hpp - the pure parts of `jasosa_tool find`: which steps of a trace to try, and the answer in a text.
#pragma once

#include "trace.hpp"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

struct FindCandidate {
    size_t step = 0;
    int32_t picked = -1;
    int32_t alt = -1;    ///< the likeliest kept token that is not the picked one
    float gap = 0.f;     ///< the picked token's logit minus the alternative's
};

/// The steps worth trying: before the first pick of `think_end` (the thinking; -1: all steps), with a kept
/// alternative and a gap of at most `max_gap` (only steps from `from` up to, not including, `to`), the smallest gaps first (ties by step), at most `max_steps`.
/// A step is left out when `skip` (if set) is true for its picked token or for the alternative that would be tried.
std::vector<FindCandidate> find_candidates(const Trace& t, float max_gap, int32_t think_end, size_t max_steps,
                                           size_t from = 0, size_t to = (size_t) -1,
                                           const std::function<bool(int32_t)>& skip = {});

/// True when `text` has no letter or digit: it is empty, white space, punctuation or symbols only.  A byte of 0x80 or
/// more (a UTF-8 letter, or a symbol in another script) counts as a letter, so only ASCII is ever called plain.
bool plain_token(const std::string& text);

/// What follows the first "</think>" of `text` with the white space at both ends cut; "" when there is none.
std::string answer_of(const std::string& text);

/// `s` in single quotes for /bin/sh.
std::string shell_quote(const std::string& s);

}  // namespace strata::poly::jasosa
