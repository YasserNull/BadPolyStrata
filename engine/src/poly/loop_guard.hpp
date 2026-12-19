// src/poly/loop_guard.hpp - Repetition Protection (the loop guard, حماية التكرار) for strata-poly.
//
// When the answer falls into a loop, the guard finds it, the decode goes back to a point before the loop began, the
// token that started the loop is barred there (only after that same context, never across the answer), and the next
// few tokens are picked a little more freely before the request's own sampling comes back.
//
//   1. Finding a loop.  For every period p from 1 to max_period, run[p] counts how many tokens in a row equal the
//      token p before them, so the last run[p] + p tokens repeat with period p (A-B-A-B is period 2).  A loop is the
//      smallest period whose repeating tail is at least min_span tokens and holds min_repeats copies.  Inside a fenced
//      code block or a Markdown table line the bar is code_min_span / code_min_repeats, and a cycle made only of
//      whitespace never counts.  Optionally (semantic), the means of the model's output rows over blocks of tokens are
//      compared: blocks that point the same way as blocks a fixed number of blocks before, several times in a row, are
//      a loop said in other words.
//   2. Going back.  The anchor is the start of the loop's second copy (the first copy stays).  Where the model was
//      nearly sure there (the top two logits more than anchor_gap apart), the anchor moves back, at most anchor_back
//      tokens, to the nearest token where it had a real choice.  The caller brings the engine and the conversation
//      back to the anchor (a snapshot of the state taken every snapshot_every tokens, then the tokens up to the
//      anchor read again) and calls rewound().
//   3. The black dot.  (hash of the context tokens before the anchor, the token picked there) -> barred.  It holds
//      only after that same context, wherever it comes again, and expires ttl tokens past its anchor.  A loop that
//      comes back near the same place raises the level: the anchor goes further back and the loop's first tokens are
//      barred as a chain, each after its own context.
//   4. Picking again.  For `perturb` tokens from the anchor the temperature is raised by temp_boost (falling to the
//      request's own by the last of them), and top_p / top_k are widened.
//
// Budget: at most max_rewinds rewinds and max_rewound tokens rewound in one request.  After that the guard only bars
// the token that continues the loop where it is (no going back); when the loop still holds after max_penalties of
// those, the answer ends (finish "loop").
//
// Streaming: the caller holds the last `holdback` tokens back (Holdback below), so the tokens a rewind takes away
// were never sent.  A rewind cannot go before the first token still held.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace strata::poly::loop_guard {

struct Config {
    bool on = true;              ///< on by default; "loop_guard=0" per request or --loop-guard off turns it off
    int max_period = 128;        ///< the longest loop period looked for, in tokens
    int min_span = 32;           ///< the repeating tail must be at least this long ...
    int min_repeats = 3;         ///< ... and hold this many copies of the period
    int code_min_span = 160;     ///< the same inside a fenced code block or a table line
    int code_min_repeats = 8;
    int max_rewinds = 4;         ///< rewinds in one request
    int max_rewound = 2048;      ///< tokens taken back in one request
    int max_penalties = 6;       ///< after the budget: barring the next token where the loop is, at most this often
    int anchor_back = 32;        ///< how far the anchor may move back looking for a real choice
    float anchor_gap = 5.f;      ///< top-1 minus top-2 logit above this: the model was nearly sure (no real choice)
    int ttl = 256;               ///< a black dot expires this many tokens past its anchor
    int context = 24;            ///< tokens of context a black dot is keyed on
    int perturb = 12;            ///< tokens picked more freely after a rewind
    float temp_boost = 0.6f;     ///< added to the temperature at the anchor, falling to 0 over `perturb` tokens
    float top_p_floor = 0.95f;   ///< top_p is at least this while perturbing
    int top_k_floor = 40;        ///< top_k is at least this while perturbing (0 stays 0: no limit)
    int holdback = 32;           ///< tokens held back from the stream so a rewind can take them away
    int snapshot_every = 64;     ///< the caller's state snapshots during the answer (0: none, the prompt's checkpoint)
    int snapshots = 3;           ///< snapshots kept
    bool semantic = false;       ///< also the output-row loop finder (needs the rows on the host: slower)
    int sem_block = 32;          ///< tokens per block
    int sem_blocks = 16;         ///< blocks kept
    float sem_cos = 0.97f;       ///< blocks this alike (cosine, the request's mean row taken away) match
    int sem_hits = 3;            ///< matching blocks in a row at the same lag that make a loop
};

/// "on", "off", "1", "0", or "key=value;key=value" (keys as in Config, the bools as 0/1), on top of `c`.  False on a
/// bad key or value (c is then left as it was).
inline bool parse(const std::string& s, Config& c) {
    if (s.empty()) return true;
    if (s == "on" || s == "1") { c.on = true; return true; }
    if (s == "off" || s == "0") { c.on = false; return true; }
    Config n = c;
    n.on = true;
    size_t i = 0;
    while (i < s.size()) {
        size_t e = s.find_first_of(";,", i);
        if (e == std::string::npos) e = s.size();
        const std::string kv = s.substr(i, e - i);
        i = e + 1;
        if (kv.empty()) continue;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) return false;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        char* end = nullptr;
        const double x = std::strtod(v.c_str(), &end);
        if (v.empty() || *end != '\0' || !std::isfinite(x)) return false;
        const auto in = [&](double lo, double hi) { return x >= lo && x <= hi; };
        if (k == "on") { if (!in(0, 1)) return false; n.on = x != 0; }
        else if (k == "max_period") { if (!in(1, 4096)) return false; n.max_period = (int) x; }
        else if (k == "min_span") { if (!in(2, 1 << 20)) return false; n.min_span = (int) x; }
        else if (k == "min_repeats") { if (!in(2, 1000)) return false; n.min_repeats = (int) x; }
        else if (k == "code_min_span") { if (!in(2, 1 << 20)) return false; n.code_min_span = (int) x; }
        else if (k == "code_min_repeats") { if (!in(2, 1000)) return false; n.code_min_repeats = (int) x; }
        else if (k == "max_rewinds") { if (!in(0, 1000)) return false; n.max_rewinds = (int) x; }
        else if (k == "max_rewound") { if (!in(0, 1 << 24)) return false; n.max_rewound = (int) x; }
        else if (k == "max_penalties") { if (!in(0, 1000)) return false; n.max_penalties = (int) x; }
        else if (k == "anchor_back") { if (!in(0, 4096)) return false; n.anchor_back = (int) x; }
        else if (k == "anchor_gap") { if (!in(0, 1000)) return false; n.anchor_gap = (float) x; }
        else if (k == "ttl") { if (!in(1, 1 << 24)) return false; n.ttl = (int) x; }
        else if (k == "context") { if (!in(1, 1024)) return false; n.context = (int) x; }
        else if (k == "perturb") { if (!in(0, 4096)) return false; n.perturb = (int) x; }
        else if (k == "temp_boost") { if (!in(0, 10)) return false; n.temp_boost = (float) x; }
        else if (k == "top_p_floor") { if (!in(0, 1)) return false; n.top_p_floor = (float) x; }
        else if (k == "top_k_floor") { if (!in(0, 1 << 20)) return false; n.top_k_floor = (int) x; }
        else if (k == "holdback") { if (!in(0, 4096)) return false; n.holdback = (int) x; }
        else if (k == "snapshot_every") { if (!in(0, 1 << 20)) return false; n.snapshot_every = (int) x; }
        else if (k == "snapshots") { if (!in(0, 64)) return false; n.snapshots = (int) x; }
        else if (k == "semantic") { if (!in(0, 1)) return false; n.semantic = x != 0; }
        else if (k == "sem_block") { if (!in(4, 4096)) return false; n.sem_block = (int) x; }
        else if (k == "sem_blocks") { if (!in(3, 256)) return false; n.sem_blocks = (int) x; }
        else if (k == "sem_cos") { if (!in(0, 1)) return false; n.sem_cos = (float) x; }
        else if (k == "sem_hits") { if (!in(1, 64)) return false; n.sem_hits = (int) x; }
        else return false;
    }
    c = n;
    return true;
}

/// What a token's text says, for the structure exemptions.
enum Cls : uint8_t {
    kSpace = 1,     ///< only whitespace
    kNewline = 2,   ///< has a newline
    kFence = 4,     ///< has ``` (opens or closes a fenced block)
    kPipe = 8,      ///< has '|' (a Markdown table cell)
    kToolOpen = 16,    ///< has <tool_call> (a tool call opens: the guard leaves its arguments alone)
    kToolClose = 32,   ///< has </tool_call>
};

/// The classes of every token, from its text.  `text(id)` gives the token's bytes ("" for none).
inline std::vector<uint8_t> classify(int n_vocab, const std::function<std::string(int32_t)>& text) {
    std::vector<uint8_t> c((size_t) std::max(n_vocab, 0), 0);
    for (int32_t id = 0; id < n_vocab; ++id) {
        const std::string s = text(id);
        if (s.empty()) continue;
        uint8_t k = 0;
        bool all_space = true;
        for (char ch : s)
            if (!(ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r')) all_space = false;
        if (all_space) k |= kSpace;
        if (s.find('\n') != std::string::npos) k |= kNewline;
        if (s.find("```") != std::string::npos) k |= kFence;
        if (s.find('|') != std::string::npos) k |= kPipe;
        if (s.find("</tool_call>") != std::string::npos) k |= kToolClose;
        else if (s.find("<tool_call>") != std::string::npos) k |= kToolOpen;
        c[(size_t) id] = k;
    }
    return c;
}

/// The top-1 minus top-2 logit of a row: how sure the model was.  O(n_vocab), no exp.
inline float top_gap(const float* logits, int n_vocab) {
    float a = -std::numeric_limits<float>::infinity(), b = a;
    for (int i = 0; i < n_vocab; ++i) {
        const float x = logits[i];
        if (x > a) { b = a; a = x; }
        else if (x > b) b = x;
    }
    return std::isfinite(b) ? a - b : std::numeric_limits<float>::infinity();
}

/// What the guard asks the caller to do after a token.
struct Action {
    enum Kind { kNone, kRewind, kPenalize, kStop } kind = kNone;
    int64_t anchor = -1;   ///< kRewind: the position to go back to (the token there is picked again)
    int period = 0;
    int span = 0;
    bool semantic = false;
};

struct Counts {
    int loops = 0, rewinds = 0, rewound = 0, penalties = 0, semantic = 0, barred = 0;
};

class Guard {
public:
    Guard(Config cfg, std::vector<uint8_t> cls = {}) : cfg_(cfg), cls_(std::move(cls)) {}

    const Config& config() const { return cfg_; }
    const Counts& counts() const { return n_; }
    bool on() const { return cfg_.on; }

    /// A new request: `history` holds the conversation so far (the prompt included); the answer starts after it.
    void begin(const std::vector<int32_t>& history) {
        n_ = Counts{};
        dots_.clear();
        level_ = 0;
        last_anchor_ = -1;
        cooldown_ = 0;
        perturb_from_ = -1;
        stopped_ = false;
        start_ = (int64_t) history.size();
        last_snap_ = -1;
        gap_.clear();
        rebuild(history);
    }

    /// The token picked at position `pos` (== history.size() before it is added), with the top-1 minus top-2 logit
    /// of the row it came from (NaN: not known).  `history` holds the tokens before `pos`.
    Action on_token(int64_t pos, int32_t tok, float gap, int64_t min_anchor) {
        if (!cfg_.on || stopped_) return {};
        push(pos, tok, gap);
        expire(pos);
        // a tool call's arguments are the model's own words for a program (a file, a command): a rewind or a
        // freer pick there breaks the call, so inside one the guard only watches
        if (!tool_.empty() && tool_.back()) {
            sem_found_ = Action{};
            return {};
        }
        if (cooldown_ > 0) {
            --cooldown_;
            return {};
        }
        Action a = exact();
        if (a.kind == Action::kNone && cfg_.semantic) a = sem_found_;
        sem_found_ = Action{};
        if (a.kind == Action::kNone) return a;
        ++n_.loops;
        if (a.semantic) ++n_.semantic;
        return decide(a, min_anchor);
    }

    /// The model's output row for the token at `pos` (only with Config::semantic).
    void on_row(int64_t pos, const float* row, int n) {
        if (!cfg_.on || !cfg_.semantic || !row || n <= 0) return;
        sem_row(pos, row, n);
    }

    /// The logits the token at `pos` is picked from, after `history` (pos == history.size()): the black dots that
    /// hold here are set to -inf.
    void shape(int64_t pos, const std::vector<int32_t>& history, float* logits, int n_vocab) {
        if (!cfg_.on || dots_.empty()) return;
        const uint64_t h = key(history, (size_t) pos);
        for (const Dot& d : dots_)
            if (d.key == h && d.token >= 0 && d.token < n_vocab) logits[d.token] = -std::numeric_limits<float>::infinity();
    }
    /// Whether a black dot holds at `pos` (the caller must then pick from the host logits through shape()).
    bool barred_at(int64_t pos, const std::vector<int32_t>& history) const {
        if (!cfg_.on || dots_.empty()) return false;
        const uint64_t h = key(history, (size_t) pos);
        for (const Dot& d : dots_)
            if (d.key == h) return true;
        return false;
    }
    /// The positions just after a rewind, where the caller should pick token by token from the host logits (no
    /// guesses, no card picks), through shape() and sampling().  Elsewhere a black dot holds where the caller picks
    /// from the host logits; where the card picks, a loop that comes back is found again.
    bool careful(int64_t pos) const {
        return cfg_.on && perturb_from_ >= 0 && pos >= perturb_from_ && pos < perturb_from_ + std::max(cfg_.perturb, 1);
    }

    /// The sampling at `pos`: the request's own, or freer just after a rewind.
    template<class S>
    S sampling(int64_t pos, const S& user) const {
        if (!cfg_.on || perturb_from_ < 0 || cfg_.perturb <= 0) return user;
        const int64_t k = pos - perturb_from_;
        if (k < 0 || k >= cfg_.perturb) return user;
        S s = user;
        const float f = 1.f - (float) k / (float) cfg_.perturb;
        s.temperature = std::max(user.temperature, 0.f) + cfg_.temp_boost * f;
        s.top_p = std::max(user.top_p, cfg_.top_p_floor);
        if (s.top_k > 0 && cfg_.top_k_floor > 0) s.top_k = std::max(s.top_k, cfg_.top_k_floor);
        return s;
    }

    /// The caller went back: `history` now ends just before `anchor` (history.size() == anchor).  The black dot
    /// at the anchor (and the chain, at a higher level) is set, the loop finder is rebuilt from `history`, and the
    /// freer picks start.  `old` is the history as it was before going back (it holds the barred tokens).
    void rewound(const std::vector<int32_t>& old, const std::vector<int32_t>& history, int64_t anchor, int period) {
        const int64_t a = anchor;
        if (a < (int64_t) old.size()) bar(old, a, a + cfg_.ttl);
        // a higher level: the loop's first tokens after the anchor are barred too, each after its own context
        for (int j = 1; j <= level_ && a + j < (int64_t) old.size() && j < std::max(period, 1); ++j) bar(old, a + j, a + cfg_.ttl);
        n_.rewound += (int) ((int64_t) old.size() - a);
        ++n_.rewinds;
        perturb_from_ = a;
        last_anchor_ = a;
        rebuild(history);
    }

    /// No going back (the budget is spent, or no token is held): bar the token that would continue the loop at
    /// `pos` (the copy's next token after the same context).
    void penalized(const std::vector<int32_t>& history, int64_t pos, int period) {
        if (period <= 0 || pos - period < 0 || pos - period >= (int64_t) history.size()) return;
        Dot d;
        d.key = key(history, (size_t) pos);
        d.token = history[(size_t) (pos - period)];
        d.pos = pos;
        d.until = pos + cfg_.ttl;
        dots_.push_back(d);
        ++n_.barred;
        ++n_.penalties;
        cooldown_ = std::max(period, 1);
    }

    /// The request is over: everything goes.
    void end() {
        dots_.clear();
        perturb_from_ = -1;
    }

    // ---- for the caller's snapshots ----
    bool snapshot_due(int64_t pos) const {
        return cfg_.on && cfg_.snapshot_every > 0 && cfg_.snapshots > 0 && pos > start_ &&
               (last_snap_ < 0 || pos - last_snap_ >= cfg_.snapshot_every);
    }
    void snapshot_taken(int64_t pos) { last_snap_ = pos; }
    void snapshots_dropped_after(int64_t pos) { if (last_snap_ > pos) last_snap_ = -1; }
    int64_t start() const { return start_; }

private:
    struct Dot {
        uint64_t key = 0;
        int32_t token = -1;
        int64_t pos = 0, until = 0;
    };

    // the hash of the `context` tokens before index `at` of `h`
    uint64_t key(const std::vector<int32_t>& h, size_t at) const {
        uint64_t x = 1469598103934665603ull;
        const size_t from = at > (size_t) cfg_.context ? at - (size_t) cfg_.context : 0;
        for (size_t i = from; i < at && i < h.size(); ++i) {
            x ^= (uint64_t) (uint32_t) h[i] + 0x9e3779b97f4a7c15ull;
            x *= 1099511628211ull;
        }
        return x ^ (uint64_t) (at - from);
    }

    void bar(const std::vector<int32_t>& h, int64_t at, int64_t until) {
        if (at < 0 || at >= (int64_t) h.size()) return;
        Dot d;
        d.key = key(h, (size_t) at);
        d.token = h[(size_t) at];
        d.pos = at;
        d.until = until;
        for (const Dot& o : dots_)
            if (o.key == d.key && o.token == d.token) return;
        dots_.push_back(d);
        ++n_.barred;
    }

    void expire(int64_t pos) {
        dots_.erase(std::remove_if(dots_.begin(), dots_.end(), [&](const Dot& d) { return pos > d.until; }), dots_.end());
        if (perturb_from_ >= 0 && pos >= perturb_from_ + cfg_.perturb) perturb_from_ = -1;
    }

    uint8_t cls(int32_t t) const { return t >= 0 && (size_t) t < cls_.size() ? cls_[(size_t) t] : 0; }

    // the answer's tokens and what is kept per token
    void push(int64_t pos, int32_t tok, float gap) {
        const size_t i = (size_t) (pos - start_);
        if (pos < start_) return;
        toks_.resize(i);
        gap_.resize(i);
        fence_.resize(i);
        line_pipe_.resize(i);
        tool_.resize(i);
        toks_.push_back(tok);
        gap_.push_back(gap);
        const uint8_t c = cls(tok);
        const bool in_fence = (i > 0 && fence_[i - 1]) ^ ((c & kFence) != 0);
        fence_.push_back(in_fence ? 1 : 0);
        // a table line: a '|' since the last newline (or on the token itself)
        const bool prev_pipe = i > 0 && line_pipe_[i - 1] && !(cls(toks_[i - 1]) & kNewline);
        line_pipe_.push_back((prev_pipe || (c & kPipe)) ? 1 : 0);
        // inside a tool call: from <tool_call> to </tool_call>, both included
        const bool was_tool = i > 0 && tool_[i - 1] && !(cls(toks_[i - 1]) & kToolClose);
        tool_.push_back((was_tool || (c & (kToolOpen | kToolClose))) ? 1 : 0);
        // the runs, one per period
        const int P = cfg_.max_period;
        if ((int) run_.size() != P + 1) run_.assign((size_t) P + 1, 0);
        for (int p = 1; p <= P; ++p) run_[(size_t) p] = (i >= (size_t) p && toks_[i - (size_t) p] == tok) ? run_[(size_t) p] + 1 : 0;
    }

    void rebuild(const std::vector<int32_t>& history) {
        const std::vector<float> keep_gap = gap_;   // the gaps of the tokens that stay are still known
        toks_.clear();
        gap_.clear();
        fence_.clear();
        line_pipe_.clear();
        tool_.clear();
        run_.assign((size_t) cfg_.max_period + 1, 0);
        sem_.clear();
        sem_sum_.clear();
        sem_mean_.clear();
        sem_rows_ = 0;
        sem_found_ = Action{};
        for (int64_t p = start_; p < (int64_t) history.size(); ++p) {
            const size_t i = (size_t) (p - start_);
            push(p, history[(size_t) p], i < keep_gap.size() ? keep_gap[i] : std::nanf(""));
        }
        if (last_snap_ > (int64_t) history.size()) last_snap_ = -1;
    }

    Action exact() const {
        const size_t len = toks_.size();
        if (len < 2) return {};
        const bool structured = fence_.back() || line_pipe_.back();
        const int need_span = structured ? cfg_.code_min_span : cfg_.min_span;
        const int need_rep = structured ? cfg_.code_min_repeats : cfg_.min_repeats;
        for (int p = 1; p <= cfg_.max_period && (size_t) p < len; ++p) {
            const int run = run_[(size_t) p];
            if (run <= 0) continue;
            const int span = run + p;
            // a period of one token is a run of the same token: twice the span (a rule of dashes is not a loop)
            const int want = p == 1 ? 2 * need_span : need_span;
            if (span < want || span < need_rep * p) continue;
            // a multiple of a shorter period that covers the same tail is that period's loop, judged as it
            bool multiple = false;
            for (int d = 1; d < p && !multiple; ++d)
                if (p % d == 0 && run_[(size_t) d] + d >= span) multiple = true;
            if (multiple) continue;
            // a cycle of whitespace only is never a loop
            bool all_space = true;
            for (int k = 0; k < p && all_space; ++k)
                if (!(cls(toks_[len - 1 - (size_t) k]) & kSpace)) all_space = false;
            if (all_space) continue;
            Action a;
            a.kind = Action::kRewind;
            a.period = p;
            a.span = span;
            // the second copy starts here (the first stays)
            a.anchor = start_ + (int64_t) len - span + p;
            return a;
        }
        return {};
    }

    // the anchor: from the loop's second copy back to the nearest token where the model had a choice
    int64_t anchor(int64_t from, int64_t min_anchor, int back) const {
        const int64_t floor_at = std::max({start_, min_anchor, from - (int64_t) back});
        if (from < floor_at) return -1;
        for (int64_t q = from; q >= floor_at; --q) {
            const float g = gap_[(size_t) (q - start_)];
            if (std::isnan(g) || g <= cfg_.anchor_gap) return q;
        }
        return from;   // sure everywhere: the black dot at the loop's start still forces another token
    }

    Action decide(Action a, int64_t min_anchor) {
        const int64_t cur = start_ + (int64_t) toks_.size() - 1;
        // a loop that comes back near the last anchor raises the level
        if (last_anchor_ >= 0 && a.anchor <= last_anchor_ + 2 * std::max(a.period, 1) + cfg_.anchor_back) ++level_;
        else level_ = 0;
        const bool budget = n_.rewinds < cfg_.max_rewinds && n_.rewound < cfg_.max_rewound;
        if (budget) {
            int64_t from = a.anchor;
            if (from < min_anchor) from = std::min(cur, min_anchor);   // the tokens before it were sent: go back no further
            const int64_t q = anchor(from, min_anchor, cfg_.anchor_back * (level_ + 1));
            if (q >= 0 && q <= cur && n_.rewound + (cur + 1 - q) <= cfg_.max_rewound) {
                a.anchor = q;
                return a;
            }
        }
        if (n_.penalties < cfg_.max_penalties) {
            a.kind = Action::kPenalize;
            a.anchor = cur + 1;
            return a;
        }
        stopped_ = true;
        a.kind = Action::kStop;
        return a;
    }

    // ---- the output-row loop finder ----
    void sem_row(int64_t pos, const float* row, int n) {
        if (pos < start_) return;
        if ((int) sem_sum_.size() != n) {
            sem_sum_.assign((size_t) n, 0.f);
            sem_mean_.assign((size_t) n, 0.f);
            sem_rows_ = 0;
            sem_.clear();
            cur_block_.assign((size_t) n, 0.f);
            cur_n_ = 0;
        }
        double norm = 0;
        for (int i = 0; i < n; ++i) norm += (double) row[i] * row[i];
        const float inv = norm > 0 ? (float) (1.0 / std::sqrt(norm)) : 0.f;
        ++sem_rows_;
        for (int i = 0; i < n; ++i) {
            const float x = row[i] * inv;
            sem_mean_[(size_t) i] += (x - sem_mean_[(size_t) i]) / (float) sem_rows_;
            cur_block_[(size_t) i] += x;
        }
        if (cur_n_ == 0) cur_from_ = pos;
        if (++cur_n_ < cfg_.sem_block) return;
        // a block is done: its mean, the request's mean row taken away
        Block b;
        b.from = cur_from_;
        b.v.resize((size_t) n);
        const size_t i_tok = (size_t) (pos - start_);
        b.structured = i_tok < fence_.size() && (fence_[i_tok] || line_pipe_[i_tok] || tool_[i_tok]);
        for (int i = 0; i < n; ++i) b.v[(size_t) i] = cur_block_[(size_t) i] / (float) cur_n_ - sem_mean_[(size_t) i];
        std::fill(cur_block_.begin(), cur_block_.end(), 0.f);
        cur_n_ = 0;
        sem_.push_back(std::move(b));
        if ((int) sem_.size() > cfg_.sem_blocks) sem_.pop_front();
        const int k = (int) sem_.size() - 1;
        if (sem_[(size_t) k].structured) return;
        for (int lag = 1; lag <= k; ++lag) {
            int hits = 0;
            for (int j = k; j - lag >= 0 && hits < cfg_.sem_hits; --j) {
                if (cos(sem_[(size_t) j].v, sem_[(size_t) (j - lag)].v) < cfg_.sem_cos) break;
                ++hits;
            }
            if (hits >= cfg_.sem_hits) {
                Action a;
                a.kind = Action::kRewind;
                a.semantic = true;
                a.period = lag * cfg_.sem_block;
                a.span = (hits + lag) * cfg_.sem_block;
                a.anchor = sem_[(size_t) (k - hits + 1)].from;
                sem_found_ = a;
                return;
            }
        }
    }
    static float cos(const std::vector<float>& a, const std::vector<float>& b) {
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            ab += (double) a[i] * b[i];
            aa += (double) a[i] * a[i];
            bb += (double) b[i] * b[i];
        }
        return aa > 0 && bb > 0 ? (float) (ab / std::sqrt(aa * bb)) : 0.f;
    }

    struct Block {
        int64_t from = 0;
        bool structured = false;
        std::vector<float> v;
    };

    Config cfg_;
    std::vector<uint8_t> cls_;
    Counts n_;
    int64_t start_ = 0;
    std::vector<int32_t> toks_;
    std::vector<float> gap_;
    std::vector<uint8_t> fence_, line_pipe_, tool_;
    std::vector<int> run_;
    std::vector<Dot> dots_;
    int level_ = 0;
    int64_t last_anchor_ = -1;
    int cooldown_ = 0;
    int64_t perturb_from_ = -1;
    int64_t last_snap_ = -1;
    bool stopped_ = false;
    // semantic
    std::deque<Block> sem_;
    std::vector<float> sem_sum_, sem_mean_, cur_block_;
    int64_t sem_rows_ = 0, cur_from_ = 0;
    int cur_n_ = 0;
    Action sem_found_;
};

/// The stream's hold: tokens wait here until `size` newer ones came, so a rewind can take them away unsent.
class Holdback {
public:
    explicit Holdback(int size = 0) : size_(std::max(size, 0)) {}
    void resize(int size) { size_ = std::max(size, 0); }
    int size() const { return size_; }
    size_t held() const { return q_.size(); }
    /// A new token; `emit` gets the ones that leave the hold.
    template<class Emit>
    void push(int32_t t, Emit&& emit) {
        q_.push_back(t);
        while ((int) q_.size() > size_) {
            const int32_t x = q_.front();
            q_.pop_front();
            emit(x);
        }
    }
    /// The last n tokens are taken away (n <= held()).
    void drop(size_t n) {
        n = std::min(n, q_.size());
        q_.erase(q_.end() - (long) n, q_.end());
    }
    template<class Emit>
    void flush(Emit&& emit) {
        while (!q_.empty()) {
            const int32_t x = q_.front();
            q_.pop_front();
            emit(x);
        }
    }

private:
    int size_;
    std::deque<int32_t> q_;
};

/// The stdout line that tells the server what the guard did (terminal/serve/repeat_guard.py reads it), written before
/// the request's DONE line:
///   LOOP <at> <rewind|bar|end> <period> <span> <tokens_back> <semantic 0|1> <ids of one copy, comma separated, or ->
/// `at` counts tokens of the answer (0 is its first), `ids` are at most `cap` tokens of one copy of the loop.
inline std::string report_line(const Action& a, int64_t at, int64_t back, const int32_t* ids, size_t count,
                               size_t cap = 256) {
    const char* kind = a.kind == Action::kRewind ? "rewind" : a.kind == Action::kPenalize ? "bar" : "end";
    std::string s = "LOOP " + std::to_string(at < 0 ? 0 : at) + " " + kind + " " + std::to_string(a.period) + " " +
                    std::to_string(a.span) + " " + std::to_string(back < 0 ? 0 : back) + " " + (a.semantic ? "1" : "0") +
                    " ";
    const size_t m = ids ? std::min(count, cap) : 0;
    if (m == 0) s += "-";
    for (size_t i = 0; i < m; ++i) {
        if (i) s += ",";
        s += std::to_string(ids[i]);
    }
    s += "\n";
    return s;
}

}  // namespace strata::poly::loop_guard
