// src/poly/loop_guard_test.cpp - the loop guard (loop_guard.hpp) without a model: exact and alternating loops, code,
// tables and whitespace that are not loops, an anchor where the model was sure, the black dot's scope and expiry,
// the budget running out, the stream's hold, the settings line, the output-row finder, and a toy model that loops
// until the guard takes it out.
//
//   g++ -std=c++20 src/poly/loop_guard_test.cpp -o loop_guard_test && ./loop_guard_test
#include "loop_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace lg = strata::poly::loop_guard;

namespace {

int checks = 0;
void check(bool ok, const char* what, long long got = 0) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (%lld)\n", what, got);
        std::exit(1);
    }
}

// a toy vocabulary: words 0..99, then marks
constexpr int32_t kFence = 100, kPipe = 101, kNl = 102, kSp = 103, kBrace = 104, kToolOpen = 105, kToolClose = 106, kV = 110;
std::vector<uint8_t> classes() {
    return lg::classify(kV, [](int32_t id) -> std::string {
        if (id == kFence) return "```";
        if (id == kPipe) return " |";
        if (id == kNl) return "\n";
        if (id == kSp) return "  ";
        if (id == kBrace) return "}";
        if (id == kToolOpen) return "<tool_call>";
        if (id == kToolClose) return "</tool_call>";
        return "w" + std::to_string(id);
    });
}

// feeds `toks` after `prompt`; returns the first action that is not kNone and where it came (-1: none)
struct Fed {
    lg::Action a;
    int64_t at = -1;
};
Fed feed(lg::Guard& g, std::vector<int32_t>& h, const std::vector<int32_t>& toks, float gap = 0.f, int64_t min_anchor = 0) {
    for (int32_t t : toks) {
        const int64_t pos = (int64_t) h.size();
        const lg::Action a = g.on_token(pos, t, gap, min_anchor);
        h.push_back(t);
        if (a.kind != lg::Action::kNone) return {a, pos};
    }
    return {};
}

std::vector<int32_t> repeat(const std::vector<int32_t>& unit, int times) {
    std::vector<int32_t> v;
    for (int i = 0; i < times; ++i) v.insert(v.end(), unit.begin(), unit.end());
    return v;
}

void exact_loop() {
    lg::Config c;
    c.min_span = 21;
    c.min_repeats = 3;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1, 2, 3};   // the prompt
    g.begin(h);
    std::vector<int32_t> intro = {50, 51, 52, 53};
    const std::vector<int32_t> unit = {7, 8, 9, 10, 11, 12, 13};   // period 7
    std::vector<int32_t> toks = intro;
    const std::vector<int32_t> r = repeat(unit, 5);
    toks.insert(toks.end(), r.begin(), r.end());
    const Fed f = feed(g, h, toks);
    check(f.a.kind == lg::Action::kRewind, "an exact loop asks for a rewind", f.a.kind);
    check(f.a.period == 7, "its period is 7", f.a.period);
    // 3 copies (21 tokens) of the period: the 21st token of the loop part fires
    check(f.at == 3 + 4 + 21 - 1, "it fires at the third copy's last token", f.at);
    check(f.a.anchor == 3 + 4 + 7, "the anchor is the second copy's start", f.a.anchor);
}

void alternating_loop() {
    lg::Config c;
    c.min_span = 12;
    c.min_repeats = 3;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    const Fed f = feed(g, h, repeat({20, 21}, 20));
    check(f.a.kind == lg::Action::kRewind, "A-B-A-B asks for a rewind", f.a.kind);
    check(f.a.period == 2, "its period is 2 (not 4 or 6)", f.a.period);
    check(f.a.span == 12, "it fires once the span is 12", f.a.span);
}

void varied_text_is_not_a_loop() {
    lg::Guard g(lg::Config{}, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    std::vector<int32_t> toks;
    unsigned x = 12345;
    for (int i = 0; i < 4000; ++i) {
        x = x * 1103515245u + 12345u;
        toks.push_back((int32_t) ((x >> 16) % 100));
    }
    check(feed(g, h, toks).at < 0, "4000 varied tokens: no loop");
}

void code_and_tables_are_not_loops() {
    lg::Config c;   // defaults: 32 x 3 outside, 160 x 8 inside code
    {
        lg::Guard g(c, classes());
        std::vector<int32_t> h = {1};
        g.begin(h);
        std::vector<int32_t> toks = {kFence, kNl};
        // 20 lines of "w5 w6 w7 } \n" (period 5, 100 tokens): boilerplate inside a fenced block
        const std::vector<int32_t> r = repeat({5, 6, 7, kBrace, kNl}, 20);
        toks.insert(toks.end(), r.begin(), r.end());
        check(feed(g, h, toks).at < 0, "repeated lines inside ``` are not a loop");
        // the same outside the block is one
        lg::Guard g2(c, classes());
        std::vector<int32_t> h2 = {1};
        g2.begin(h2);
        check(feed(g2, h2, repeat({5, 6, 7, kBrace, kNl}, 20)).at >= 0, "the same lines outside ``` are a loop");
    }
    {
        lg::Guard g(c, classes());
        std::vector<int32_t> h = {1};
        g.begin(h);
        // a table row "| --- | --- | ..." on one line: period 2, 60 tokens
        check(feed(g, h, repeat({kPipe, 40}, 30)).at < 0, "a table separator line is not a loop");
    }
    {
        lg::Guard g(c, classes());
        std::vector<int32_t> h = {1};
        g.begin(h);
        check(feed(g, h, repeat({kSp, kNl}, 200)).at < 0, "whitespace only is not a loop");
    }
    {
        lg::Guard g(c, classes());
        std::vector<int32_t> h = {1};
        g.begin(h);
        // a rule of 40 dashes (period 1) is below twice min_span
        check(feed(g, h, repeat({60}, 40)).at < 0, "a run of 40 of one token is not a loop");
        check(feed(g, h, repeat({60}, 40)).at >= 0, "a run of 80 of one token is");
    }
}

void tool_calls_are_left_alone() {
    lg::Config c;
    c.min_span = 12;
    c.min_repeats = 3;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    // a file written through a tool call: the same lines many times
    std::vector<int32_t> toks = {kToolOpen};
    const std::vector<int32_t> r = repeat({5, 6, 7, kNl}, 40);
    toks.insert(toks.end(), r.begin(), r.end());
    toks.push_back(kToolClose);
    check(feed(g, h, toks).at < 0, "a loop inside a tool call is left alone");
    // after the call the guard watches again
    check(feed(g, h, repeat({20, 21}, 20)).at >= 0, "after </tool_call> a loop is found again");
}

void anchor_walks_back_where_the_model_was_sure() {
    lg::Config c;
    c.min_span = 12;
    c.min_repeats = 3;
    c.anchor_gap = 5.f;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    // intro of 10 tokens: a real choice at position 1 + 6 (gap 1), sure everywhere after it
    for (int i = 0; i < 10; ++i) {
        const float gap = i == 6 ? 1.f : 20.f;
        g.on_token((int64_t) h.size(), 30 + i, gap, 0);
        h.push_back(30 + i);
    }
    const Fed f = feed(g, h, repeat({70, 71, 72, 73}, 5), 20.f);
    check(f.a.kind == lg::Action::kRewind, "a sure loop asks for a rewind", f.a.kind);
    // the second copy starts at 1 + 10 + 4 = 15; sure back to position 7 (= 1 + 6), within anchor_back 32
    check(f.a.anchor == 7, "the anchor moves back to the last real choice", f.a.anchor);
}

void min_anchor_keeps_sent_tokens() {
    lg::Config c;
    c.min_span = 12;
    c.min_repeats = 3;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    const Fed f = feed(g, h, repeat({80, 81, 82, 83}, 5), 0.f, /*min_anchor=*/10);
    check(f.a.kind == lg::Action::kRewind, "rewind", f.a.kind);
    check(f.a.anchor >= 10, "the anchor is never before the first token still held", f.a.anchor);
    const Fed f2 = [&] {
        lg::Guard g2(c, classes());
        std::vector<int32_t> h2 = {1};
        g2.begin(h2);
        return feed(g2, h2, repeat({80, 81, 82, 83}, 5), 0.f, /*min_anchor=*/1000);
    }();
    check(f2.a.kind == lg::Action::kPenalize, "nothing held: the guard can only bar the next token", f2.a.kind);
}

void black_dot_scope_and_expiry() {
    lg::Config c;
    c.context = 3;
    c.ttl = 10;
    lg::Guard g(c, classes());
    std::vector<int32_t> old = {1, 2, 3, 4, 5, 6};
    std::vector<int32_t> h = {1, 2, 3, 4};
    g.begin({1});
    g.rewound(old, h, 4, 2);   // bars token 5 after the context 2 3 4
    std::vector<float> lo(kV, 0.f);
    g.shape(4, h, lo.data(), kV);
    check(std::isinf(lo[5]) && lo[5] < 0, "the barred token is -inf after its context");
    check(lo[6] == 0.f && lo[4] == 0.f, "no other token is touched");
    // another context at the same place: not barred
    std::vector<int32_t> other = {1, 9, 3, 4};
    std::vector<float> lo2(kV, 0.f);
    g.shape(4, other, lo2.data(), kV);
    check(lo2[5] == 0.f, "after another context the token is free");
    // the same context later in the answer: barred again
    std::vector<int32_t> later = {1, 2, 3, 4, 7, 7, 2, 3, 4};
    std::vector<float> lo3(kV, 0.f);
    g.shape((int64_t) later.size(), later, lo3.data(), kV);
    check(std::isinf(lo3[5]), "the same context further on is barred too");
    // expiry: ttl 10 past the anchor 4
    g.on_token(15, 7, 0.f, 0);
    std::vector<float> lo4(kV, 0.f);
    g.shape(4, h, lo4.data(), kV);
    check(lo4[5] == 0.f, "the black dot expires ttl tokens past its anchor");
    g.end();
}

void perturbation_decays() {
    struct S {
        float temperature = 0.f, top_p = 1.f;
        int top_k = 1;
    } user;
    lg::Config c;
    c.perturb = 4;
    c.temp_boost = 0.8f;
    lg::Guard g(c, classes());
    g.begin({1});
    std::vector<int32_t> old = {1, 5, 6, 7};
    g.rewound(old, {1, 5}, 2, 1);
    const S s0 = g.sampling(2, user), s3 = g.sampling(5, user), s4 = g.sampling(6, user);
    check(std::fabs(s0.temperature - 0.8f) < 1e-6f, "the anchor's temperature is raised (greedy too)");
    check(s0.top_k == 40 && s0.top_p >= 0.95f, "top_k and top_p are widened");
    check(s3.temperature > 0.f && s3.temperature < s0.temperature, "it falls");
    check(s4.temperature == 0.f && s4.top_k == 1, "after `perturb` tokens the request's own sampling is back");
}

void budget_runs_out() {
    lg::Config c;
    c.min_span = 8;
    c.min_repeats = 2;
    c.max_rewinds = 2;
    c.max_penalties = 2;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    int rewinds = 0, penalties = 0, stops = 0;
    // a stubborn model: whatever the guard does, it writes 90 91 92 93 again
    for (int round = 0; round < 50 && stops == 0; ++round) {
        const Fed f = feed(g, h, repeat({90, 91, 92, 93}, 4));
        if (f.a.kind == lg::Action::kRewind) {
            ++rewinds;
            const std::vector<int32_t> old = h;
            h.resize((size_t) f.a.anchor);
            g.rewound(old, h, f.a.anchor, f.a.period);
        } else if (f.a.kind == lg::Action::kPenalize) {
            ++penalties;
            g.penalized(h, (int64_t) h.size(), f.a.period);
        } else if (f.a.kind == lg::Action::kStop) {
            ++stops;
        }
    }
    check(rewinds == 2, "max_rewinds rewinds", rewinds);
    check(penalties == 2, "then max_penalties penalties", penalties);
    check(stops == 1, "then the answer ends", stops);
    check(g.counts().rewinds == 2 && g.counts().penalties == 2, "the counts say so");
    check(g.on_token((int64_t) h.size(), 90, 0.f, 0).kind == lg::Action::kNone, "a stopped guard says nothing more");
}

// a toy model: after a context it prefers one token, and a second one when the first is barred.  It falls into a
// loop of 4 tokens; the guard must take it out with the driver doing what generate() does.
void toy_model_gets_out() {
    lg::Config c;
    c.min_span = 12;
    c.min_repeats = 3;
    c.holdback = 32;
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1, 2};
    g.begin(h);
    lg::Holdback hold(c.holdback);
    std::vector<int32_t> sent;
    const auto model = [&](const std::vector<int32_t>& hist) {
        std::vector<float> lo(kV, -10.f);
        const int32_t last = hist.back();
        // the loop: 40 -> 41 -> 42 -> 43 -> 40 ...; 43's second choice leaves it (44), and 44.. counts up to 60
        if (last >= 40 && last <= 43) {
            lo[(size_t) (last == 43 ? 40 : last + 1)] = 5.f;
            lo[(size_t) (last == 43 ? 44 : 44)] = 4.f;
        } else if (last >= 44 && last < 60) {
            lo[(size_t) (last + 1)] = 5.f;
        } else if (last == 60) {
            lo[0] = 5.f;   // the end
        } else {
            lo[40] = 5.f;
        }
        g.shape((int64_t) hist.size(), hist, lo.data(), kV);
        int best = 0;
        for (int i = 1; i < kV; ++i)
            if (lo[(size_t) i] > lo[(size_t) best]) best = i;
        return std::pair<int32_t, float>(best, lg::top_gap(lo.data(), kV));
    };
    int steps = 0;
    for (; steps < 1000; ++steps) {
        const auto [t, gap] = model(h);
        const int64_t pos = (int64_t) h.size();
        const int64_t min_anchor = pos - (int64_t) hold.held();
        const lg::Action a = g.on_token(pos, t, gap, min_anchor);
        h.push_back(t);
        hold.push(t, [&](int32_t x) { sent.push_back(x); });
        if (a.kind == lg::Action::kRewind) {
            const std::vector<int32_t> old = h;
            hold.drop(h.size() - (size_t) a.anchor);
            h.resize((size_t) a.anchor);
            g.rewound(old, h, a.anchor, a.period);
            continue;
        }
        if (t == 0) break;
    }
    hold.flush([&](int32_t x) { sent.push_back(x); });
    check(h.back() == 0, "the toy model reaches its end", steps);
    check(g.counts().rewinds >= 1, "through a rewind", g.counts().rewinds);
    check(sent == std::vector<int32_t>(h.begin() + 2, h.end()), "the stream got exactly the answer kept");
    int copies = 0;
    for (size_t i = 0; i + 3 < sent.size(); ++i)
        if (sent[i] == 40 && sent[i + 1] == 41 && sent[i + 2] == 42 && sent[i + 3] == 43) ++copies;
    check(copies <= 2, "no third copy of the loop was sent", copies);
}

void holdback() {
    lg::Holdback h(3);
    std::vector<int32_t> out;
    const auto emit = [&](int32_t x) { out.push_back(x); };
    for (int i = 0; i < 5; ++i) h.push(i, emit);
    check(out == std::vector<int32_t>({0, 1}), "a hold of 3 sends a token 3 tokens late");
    h.drop(2);
    h.flush(emit);
    check(out == std::vector<int32_t>({0, 1, 2}), "dropped tokens are never sent");
    lg::Holdback none(0);
    std::vector<int32_t> o2;
    none.push(7, [&](int32_t x) { o2.push_back(x); });
    check(o2.size() == 1, "a hold of 0 sends at once");
}

void settings() {
    lg::Config c;
    check(lg::parse("off", c) && !c.on, "off");
    check(lg::parse("on", c) && c.on, "on");
    check(lg::parse("min_span=48;holdback=16,semantic=1", c) && c.min_span == 48 && c.holdback == 16 && c.semantic,
          "key=value pairs");
    lg::Config d = c;
    check(!lg::parse("min_span=x", d) && d.min_span == 48, "a bad value leaves the settings as they were");
    check(!lg::parse("nope=1", d), "an unknown key fails");
    check(!lg::parse("min_span=1", d), "a value out of range fails");
}

void semantic_rows() {
    lg::Config c;
    c.semantic = true;
    c.sem_block = 4;
    c.sem_hits = 3;
    c.sem_cos = 0.95f;
    c.min_span = 1000;   // the exact finder stays out of it
    lg::Guard g(c, classes());
    std::vector<int32_t> h = {1};
    g.begin(h);
    const int n = 16;
    // directions A B A B ... per block of 4 tokens, the tokens themselves all different
    std::vector<float> row((size_t) n);
    lg::Action got;
    int64_t at = -1;
    for (int i = 0; i < 200 && got.kind == lg::Action::kNone; ++i) {
        const int block = i / 4;
        std::fill(row.begin(), row.end(), 0.1f);
        row[(size_t) (block % 2 == 0 ? 3 : 9)] = 1.f;
        row[(size_t) ((i * 7) % n)] += 0.05f;   // a little noise
        const int64_t pos = (int64_t) h.size();
        g.on_row(pos, row.data(), n);
        got = g.on_token(pos, (int32_t) (i % 97), 0.f, 0);
        h.push_back((int32_t) (i % 97));
        if (got.kind != lg::Action::kNone) at = pos;
    }
    check(got.kind == lg::Action::kRewind && got.semantic, "blocks that point the same way are a loop", at);
    check(got.period == 8, "its period is 2 blocks", got.period);
}

void report_lines() {
    lg::Action a;
    a.kind = lg::Action::kRewind;
    a.period = 3;
    a.span = 12;
    const int32_t ids[] = {5, 6, 7};
    check(lg::report_line(a, 40, 9, ids, 3) == "LOOP 40 rewind 3 12 9 0 5,6,7\n", "a rewind's line");
    a.kind = lg::Action::kPenalize;
    a.semantic = true;
    check(lg::report_line(a, 41, 0, ids, 3, 2) == "LOOP 41 bar 3 12 0 1 5,6\n", "a bar's line, ids cut at the cap");
    a.kind = lg::Action::kStop;
    check(lg::report_line(a, -1, -1, nullptr, 0) == "LOOP 0 end 3 12 0 1 -\n", "the end's line, no ids");
}

}  // namespace

int main() {
    exact_loop();
    alternating_loop();
    varied_text_is_not_a_loop();
    code_and_tables_are_not_loops();
    tool_calls_are_left_alone();
    anchor_walks_back_where_the_model_was_sure();
    min_anchor_keeps_sent_tokens();
    black_dot_scope_and_expiry();
    perturbation_decays();
    budget_runs_out();
    toy_model_gets_out();
    holdback();
    settings();
    semantic_rows();
    report_lines();
    std::printf("loop_guard_test: %d checks passed\n", checks);
    return 0;
}
