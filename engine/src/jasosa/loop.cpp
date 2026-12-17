// src/jasosa/loop.cpp - see loop.hpp.
#include "loop.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::poly::jasosa {

namespace {
constexpr uint64_t kBase = 1000003ull;
}

std::optional<LoopConfig> parse_loop(const char* s) {
    if (!s || !*s) return std::nullopt;
    const std::string str(s);
    const size_t colon = str.find(':');
    const auto bad = [&]() { return std::invalid_argument("jasosa: STRATA_JASOSA_LOOP is N:COPIES (for example 24:4), not '" + str + "'"); };
    if (colon == std::string::npos) throw bad();
    char* e1 = nullptr;
    char* e2 = nullptr;
    const std::string a = str.substr(0, colon), b = str.substr(colon + 1);
    const long n = std::strtol(a.c_str(), &e1, 10);
    const long c = std::strtol(b.c_str(), &e2, 10);
    if (a.empty() || b.empty() || *e1 != '\0' || *e2 != '\0' || n < 2 || n > 4096 || c < 2 || c > 1000) throw bad();
    LoopConfig cfg;
    cfg.n = (int) n;
    cfg.copies = (int) c;
    return cfg;
}

LoopTokens loop_tokens(const Vocab& v) {
    LoopTokens t;
    const std::vector<int32_t> ids = v.encode("</think>");
    if (ids.size() != 1) throw std::runtime_error("jasosa: </think> is not one token of this vocabulary");
    t.think_end = ids[0];
    const std::vector<int32_t> ie = v.encode("<|im_end|>");
    if (ie.size() == 1) t.im_end = ie[0];
    t.boundary.assign((size_t) v.n_vocab(), 0);
    for (int32_t id = 0; id < v.n_vocab(); ++id) {
        const std::string s = v.decode(id);
        if (s.empty() || id == t.think_end) continue;
        if (s.find('\n') != std::string::npos || s.back() == '.') t.boundary[(size_t) id] = 1;
    }
    return t;
}

LoopGuard::LoopGuard(LoopConfig cfg, LoopTokens tokens, Log log) : cfg_(cfg), tok_(std::move(tokens)), log_(std::move(log)) {
    if (cfg_.n < 2 || cfg_.copies < 2 || cfg_.max_raises < 0 || cfg_.max_lowers < 0 || cfg_.top < 1)
        throw std::invalid_argument("jasosa: a loop guard with n < 2, copies < 2, a negative cap or top < 1");
    for (int i = 0; i < cfg_.n; ++i) pow_n_ *= kBase;
    hash_.push_back(0);
}

void LoopGuard::log(const std::string& s) const {
    if (log_) log_(s);
}

std::string LoopGuard::name(int32_t id) const { return "id " + std::to_string(id); }

void LoopGuard::push(int32_t token) {
    toks_.push_back(token);
    hash_.push_back(hash_.back() * kBase + (uint64_t) (uint32_t) token + 1);
    const int len = (int) toks_.size();
    if (len < cfg_.n) return;
    const int start = len - cfg_.n;
    const uint64_t h = hash_[(size_t) len] - hash_[(size_t) start] * pow_n_;
    Gram& g = grams_[h];
    if (g.count > 0 && start < g.last + cfg_.n) return;   // overlaps the copy counted before
    const int prev = g.last;
    if (g.count == 0) g.first = start;
    g.last = start;
    ++g.count;
    if (g.count >= cfg_.copies && !armed_ && !off_) {
        armed_ = true;
        period_ = std::max(1, start - prev);
        next_fallback_ = len + 2 * period_;
        log("loop: the " + std::to_string(cfg_.n) + " tokens ending at step " + std::to_string(len - 1) + " (from step " +
            std::to_string(start) + ") are copy " + std::to_string(g.count) + " of a span first seen at step " +
            std::to_string(g.first) + " (the copy before starts at step " + std::to_string(prev) +
            "); armed (period " + std::to_string(period_) + " tokens): </think> is raised at a sentence end where it is in the top " +
            std::to_string(cfg_.top) + ", <|im_end|> is kept below it, the fallback may lower a token from step " +
            std::to_string(next_fallback_));
    }
}

void LoopGuard::on_picked(int64_t pos, int32_t token) {
    if (off_) return;
    pos_.push_back(pos);
    if (token == tok_.think_end) {
        toks_.push_back(token);
        hash_.push_back(hash_.back() * kBase + (uint64_t) (uint32_t) token + 1);
        off_ = true;
        armed_ = false;
        log("loop: </think> picked at step " + std::to_string(toks_.size() - 1) + "; the guard is off");
        return;
    }
    push(token);
}

void LoopGuard::seed(const std::vector<int32_t>& ids, int64_t first_pos) {
    for (size_t i = 0; i < ids.size(); ++i) on_picked(first_pos + (int64_t) i, ids[i]);
}

void LoopGuard::on_rewind(int64_t pos) {
    size_t keep = 0;
    while (keep < pos_.size() && pos_[keep] < pos) ++keep;
    if (keep == pos_.size()) return;
    const std::vector<int32_t> toks(toks_.begin(), toks_.begin() + (long) keep);
    const std::vector<int64_t> ps(pos_.begin(), pos_.begin() + (long) keep);
    toks_.clear();
    pos_.clear();
    hash_.assign(1, 0);
    grams_.clear();
    armed_ = off_ = false;
    raises_ = lowers_ = blocks_ = 0;
    for (size_t i = 0; i < toks.size(); ++i) on_picked(ps[i], toks[i]);
}

void LoopGuard::on_logits(int64_t, float* logits, int n_vocab) {
    if (!armed_ || off_ || toks_.empty() || tok_.think_end < 0 || tok_.think_end >= n_vocab) return;
    const int step = (int) toks_.size();   // the step this pick is
    const int think_id = tok_.think_end;
    // <|im_end|> must not end the turn inside the thinking: keep it below </think> whenever it outranks it
    if (tok_.im_end >= 0 && tok_.im_end < n_vocab && logits[tok_.im_end] >= logits[think_id]) {
        const float top = *std::max_element(logits, logits + n_vocab);
        const float was = logits[tok_.im_end];
        logits[tok_.im_end] = logits[think_id] - cfg_.margin;
        if (was >= top) {   // it would have been picked: say so
            ++blocks_;
            log("loop: step " + std::to_string(step) + ": <|im_end|> was the likeliest token (" + std::to_string(was) +
                "); put " + std::to_string(logits[tok_.im_end]) + ", " + std::to_string(cfg_.margin) + " below </think>");
        }
    }
    const int32_t last = toks_.back();
    if (last < 0 || (size_t) last >= tok_.boundary.size() || !tok_.boundary[(size_t) last]) return;
    const float top1 = *std::max_element(logits, logits + n_vocab);
    const float think = logits[think_id];
    std::vector<float> copy(logits, logits + n_vocab);
    const int k = std::min(cfg_.top, n_vocab);
    std::nth_element(copy.begin(), copy.begin() + (k - 1), copy.end(), [](float a, float b) { return a > b; });
    const float kth = copy[(size_t) (k - 1)];
    if (think >= kth) {
        if (think >= top1 || raises_ >= cfg_.max_raises) return;   // it is the likeliest already, or the safety stop
        logits[think_id] = top1 + cfg_.margin;
        ++raises_;
        log("loop: step " + std::to_string(step) + ": raised </think> from " + std::to_string(think) + " to " +
            std::to_string(top1 + cfg_.margin) + " (" + std::to_string(top1 - think) + " behind the top token); raise " +
            std::to_string(raises_) + " of " + std::to_string(cfg_.max_raises));
        return;
    }
    // </think> is out of reach here.  Only the fallback may lower a token, and only after 2 periods without a chance.
    if (step < next_fallback_ || lowers_ >= cfg_.max_lowers) return;
    const int len = (int) toks_.size();
    int best_len = 0, best_at = -1;
    for (int j = len - 2; j >= 0 && len - 1 - j < 100000; --j) {   // j: where an earlier copy of the last token sits
        if (toks_[(size_t) j] != last) continue;
        int m = 1;
        while (j - m >= 0 && toks_[(size_t) (j - m)] == toks_[(size_t) (len - 1 - m)] && m < cfg_.n) ++m;
        if (m > best_len) {
            best_len = m;
            best_at = j;
        }
        if (best_len >= cfg_.n) break;
    }
    if (best_at < 0 || best_len < std::min(8, cfg_.n)) return;   // no earlier copy of this context to follow
    const int32_t cont = toks_[(size_t) best_at + 1];
    if (cont < 0 || cont >= n_vocab || cont == think_id) return;
    const float before = logits[cont];
    logits[cont] -= cfg_.lower_by;
    ++lowers_;
    next_fallback_ = len + 2 * period_;
    log("loop: step " + std::to_string(step) + ": fallback, no sentence end with </think> in the top " +
        std::to_string(cfg_.top) + " within 2 periods (" + std::to_string(2 * period_) + " tokens); </think> is " +
        std::to_string(top1 - think) + " behind the top; lowered " + name(cont) + " from " + std::to_string(before) +
        " to " + std::to_string(logits[cont]) + " (it continued the copy ending at step " + std::to_string(best_at) + ", " +
        std::to_string(best_len) + " tokens of the same context); lower " + std::to_string(lowers_) + " of " +
        std::to_string(cfg_.max_lowers) + "; the next one is not before step " + std::to_string(next_fallback_));
}

}  // namespace strata::poly::jasosa
