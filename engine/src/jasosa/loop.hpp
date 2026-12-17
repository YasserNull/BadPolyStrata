// src/jasosa/loop.hpp - the loop guard: when the model repeats the same span of tokens again and again in its
// thinking, it helps it out at the next sentence end.  Off unless STRATA_JASOSA_LOOP=N:COPIES is set.
//
//   STRATA_JASOSA_LOOP=24:4   the last 24 tokens equal 4 earlier, non-overlapping copies (this one included) -> armed
//
// Armed, it never lowers anything by default.  It acts as follows:
//   - at a sentence end (the token just picked contains a newline or ends in "."), when </think> is among the 8
//     likeliest tokens: it is raised to `margin` above the top token (at most `max_raises` times);
//   - at any step, while the thinking is open: <|im_end|> is lowered below </think> when it outranks it, so the model
//     cannot end its turn inside the thinking;
//   - fallback only: when no sentence end with </think> in the top 8 has come within 2 loop periods of arming (a
//     period is the distance to the matched earlier copy), the token that continued the earlier copy of the same
//     context is lowered by `lower_by`, once, at a sentence end, and it waits 2 periods again (at most `max_lowers`).
// It is off for good once </think> has been picked.  It reads and changes the logits only.
#pragma once

#include "text.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly::jasosa {

struct LoopConfig {
    int n = 24;               ///< length of the span, in tokens
    int copies = 4;           ///< copies of it (non-overlapping, the latest included) that arm the guard
    int max_raises = 3;       ///< most times </think> is raised in one generation (a safety stop)
    int max_lowers = 3;       ///< most times the fallback lowers a token in one generation
    float lower_by = 10.f;    ///< the fallback: how far the token that continues the earlier copy is lowered
    float margin = 1.f;       ///< </think> is raised to this much above the top token
    int top = 8;              ///< </think> counts as reachable when it is among this many likeliest tokens
};

/// "N:COPIES" (N >= 2, COPIES >= 2).  nullopt for null or an empty string; throws std::invalid_argument otherwise.
std::optional<LoopConfig> parse_loop(const char* s);

/// What the guard needs to know about the vocabulary.
struct LoopTokens {
    int32_t think_end = -1;           ///< the id of </think>
    int32_t im_end = -1;              ///< the id of <|im_end|> (-1: not blocked)
    std::vector<uint8_t> boundary;    ///< by id: 1 when the token contains a newline or its text ends in "."
};
/// From a vocabulary.  Throws std::runtime_error when "</think>" is not one token of it.
LoopTokens loop_tokens(const Vocab& v);

class LoopGuard {
public:
    using Log = std::function<void(const std::string&)>;
    LoopGuard(LoopConfig cfg, LoopTokens tokens, Log log = nullptr);

    /// The token picked at `pos`.
    void on_picked(int64_t pos, int32_t token);
    /// The logits the next token is picked from (at `pos`), changed when the guard acts.
    void on_logits(int64_t pos, float* logits, int n_vocab);
    /// The tokens a resumed run took from an earlier one (no compute, only the list): as if they were picked at
    /// positions first_pos, first_pos + 1, ...  The guard may arm during it, and says so.
    void seed(const std::vector<int32_t>& ids, int64_t first_pos);
    /// Forget the tokens from `pos` on (a request that goes back).
    void on_rewind(int64_t pos);

    bool armed() const { return armed_; }
    bool off() const { return off_; }
    int raises() const { return raises_; }
    int lowers() const { return lowers_; }
    int blocks() const { return blocks_; }   ///< times <|im_end|> was the likeliest token and was put below </think>

private:
    struct Gram {
        int count = 0;
        int first = 0;   ///< start of its first copy
        int last = 0;    ///< start of its latest copy
    };
    void push(int32_t token);
    void log(const std::string& s) const;
    std::string name(int32_t id) const;

    LoopConfig cfg_;
    LoopTokens tok_;
    Log log_;
    std::vector<int32_t> toks_;
    std::vector<int64_t> pos_;
    std::vector<uint64_t> hash_;       ///< prefix hashes: hash_[i] covers toks_[0..i)
    uint64_t pow_n_ = 1;
    std::unordered_map<uint64_t, Gram> grams_;
    bool armed_ = false, off_ = false;
    int raises_ = 0, lowers_ = 0, blocks_ = 0;
    int period_ = 0;               ///< the loop period found when it armed
    int next_fallback_ = 0;        ///< the length of the history from which the fallback may lower a token
};

}  // namespace strata::poly::jasosa
