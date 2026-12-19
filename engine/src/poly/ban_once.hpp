// src/poly/ban_once.hpp - GEN key ban_once=ID: the token ID is never the first token of this reply, and only that
// pick is changed (later picks, the drafts and the card's greedy picks are as they were).  The server's repeat
// guard (terminal/serve/repeat_guard.py) sends it when it goes back to the start of a repeat: under greedy picks the
// same context gives the same token, so the token that began the repeat is the one that must change.
#pragma once

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::poly {

/// "ID" (0..INT32_MAX) into `out`; false, with `out` -1, for anything else.
inline bool parse_ban_once(const char* s, int32_t& out) {
    out = -1;
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    const long long id = std::strtoll(s, &end, 10);
    if (end == s || *end != '\0' || id < 0 || id > INT32_MAX) return false;
    out = (int32_t) id;
    return true;
}

/// The logits the first token is picked from: `logits` as they are when `ban` is -1 or outside the vocabulary, or
/// else a copy in `buf` with `ban` at -infinity.  A vocabulary where `ban` is the only token stays as it is.
inline const float* ban_once_logits(const float* logits, int n_vocab, int32_t ban, std::vector<float>& buf) {
    if (ban < 0 || ban >= n_vocab || n_vocab < 2) return logits;
    buf.resize((size_t) n_vocab);
    std::memcpy(buf.data(), logits, (size_t) n_vocab * sizeof(float));
    buf[(size_t) ban] = -std::numeric_limits<float>::infinity();
    return buf.data();
}

}  // namespace strata::poly
