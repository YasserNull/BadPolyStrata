// poly_timing.hpp - STRATA_POLY_TIMING=N: where a token's milliseconds go, host side.
//
// Every N decode tokens (default 64 when the value is 1) and at each prompt batch, one line on stderr:
//   TIMING decode 64 tok  16.21 ms/tok | swaps 0.31 | embed 0.05 | head 1.10 | route_wait 6.20 | cpu_exp 2.40 | ...
// The buckets are wall time on the engine's main thread. A bucket that waits on the card (route_wait, out_wait)
// holds the card's work up to that point that the host could not hide behind its own.
// Live: ENV STRATA_POLY_TIMING=N / ENV -STRATA_POLY_TIMING between requests.
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include "live_env.hpp"

namespace poly_tm {

enum Bucket {
    kSwaps,       // run(): settle_swaps()/follow(), lock_settle(), mind_card_vram(), take_prompt()
    kEmbed,       // run(): token embedding rows and their copy, carry_in(), begin_step()
    kHead,        // up(): a layer's launches up to the router (attention / GDN / shared expert)
    kRouteWait,   // moe(): waiting for the router's picks (the card's layer head)
    kCpuExp,      // moe(): the routed experts computed on the CPU
    kMoeOther,    // moe(): the rest (dispatch of GPU experts, uploads asked, sums)
    kTail,        // tail(): a layer's launches after the experts
    kRunOther,    // run(): the rest (whole-pass graphs, halves, deferred finish)
    kOutLaunch,   // eval(): output head launches
    kOutWait,     // eval(): sync for the logits: the card's unfinished work
    kPost,        // eval(): expert use counts, async rank, draft rows
    kPleWait,     // qwen4: waiting for the n-gram table's rows from the SSD (PleReader::collect)
    kPleSync,     // qwen4: prepare_ple()'s wait for the last PLE upload (ev_ple_)
    kPlePrep,     // qwen4: the rest of prepare_ple() (hashes, cache, dequant, upload launch)
    kSample,      // caller: sampling / bookkeeping between two evals
    kCount
};

inline const char* name(int b) {
    static const char* const n[kCount] = {"swaps", "embed", "head", "route_wait", "cpu_exp", "moe_other",
                                          "tail", "run_other", "out_launch", "out_wait", "post", "ple_wait", "ple_sync", "ple_prep",
                                          "between"};
    return n[b];
}

using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

inline int every() {
    return POLY_LIVE(int, [] {
        const char* v = std::getenv("STRATA_POLY_TIMING");
        if (!v || !*v) return 0;
        const int n = std::atoi(v);
        return n == 1 ? 64 : (n < 0 ? 0 : n);
    });
}

struct Acc {
    double b[kCount] = {};
    double wall = 0, worst = 0;
    long tokens = 0, calls = 0;
    void clear() { *this = Acc{}; }
};

inline Acc& decode() { static Acc a; return a; }
inline Acc& prompt() { static Acc a; return a; }
inline double* cur() { static double c[kCount]; return c; }   // the running eval's buckets
inline Clock::time_point& last_end() { static Clock::time_point t{}; return t; }

// A family's own counters for the TIMING line (qwen4: the n-gram reads since the last line); null = none
using ExtraFn = void (*)(char* out, size_t cap);
inline ExtraFn& extra() { static ExtraFn f = nullptr; return f; }

// guesses: the draft block's calls (Engine::draft) and the windows that check them (Engine::window), wall ms with
// the card synced at the end; since the last TIMING line
struct Spec {
    double draft_ms = 0, win_ms = 0;
    long drafts = 0, wins = 0, win_rows = 0;
    long rows_by_t[9] = {};
    double ms_by_t[9] = {};
    double b[kCount] = {};   // the windows' own buckets (taken out of cur(), so the next eval's line leaves them out)
};
inline Spec& spec() { static Spec s; return s; }
inline void print(const char* what, const Acc& a) {
    if (a.tokens <= 0) return;
    const double per = 1.0 / (double) a.tokens;
    double sum = 0;
    for (int i = 0; i < kCount; ++i) sum += a.b[i];
    std::fprintf(stderr, "TIMING %s %ld tok %ld calls  %.2f ms/tok (worst call %.1f ms)", what, a.tokens, a.calls,
                 a.wall * per, a.worst);
    for (int i = 0; i < kCount; ++i)
        if (a.b[i] > 0.0005 * a.wall) std::fprintf(stderr, " | %s %.2f (%.0f%%)", name(i), a.b[i] * per, 100.0 * a.b[i] / (a.wall > 0 ? a.wall : 1));
    std::fprintf(stderr, " | unaccounted %.2f", (a.wall - sum) * per);
    if (Spec& g = spec(); g.drafts || g.wins) {
        std::fprintf(stderr, " || draft %ld calls %.2f ms each | window %ld calls, %.1f rows, %.2f ms each:", g.drafts,
                     g.drafts ? g.draft_ms / g.drafts : 0., g.wins, g.wins ? (double) g.win_rows / g.wins : 0.,
                     g.wins ? g.win_ms / g.wins : 0.);
        for (int t = 1; t <= 8; ++t)
            if (g.rows_by_t[t]) std::fprintf(stderr, " t%d x%ld %.1fms", t, g.rows_by_t[t], g.ms_by_t[t] / g.rows_by_t[t]);
        if (g.wins) {
            std::fprintf(stderr, " | a window's:");
            for (int i = 0; i < kCount; ++i)
                if (g.b[i] > 0.01 * g.win_ms) std::fprintf(stderr, " %s %.2f", name(i), g.b[i] / g.wins);
        }
        g = Spec{};
    }
    if (extra()) {
        char buf[256] = {};
        extra()(buf, sizeof buf);
        if (buf[0]) std::fprintf(stderr, " || %s", buf);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

// One eval of n tokens took `wall` ms (from eval() start to its end), its buckets in cur().
inline void eval_done(int n, double wall, Clock::time_point start, Clock::time_point end) {
    const int k = every();
    double* c = cur();
    if (k <= 0) {
        for (int i = 0; i < kCount; ++i) c[i] = 0;
        return;
    }
    const bool dec = n <= 8;
    if (!dec && decode().tokens > 0) {   // a new prompt: the last request's decode tokens, as they are
        print("decode", decode());
        decode().clear();
    }
    Acc& a = dec ? decode() : prompt();
    // the gap since the previous eval ended: sampling and the caller's work (decode only, one gap a call)
    double between = 0;
    if (dec && last_end() != Clock::time_point{}) {
        between = ms(last_end(), start);
        if (between > 1000.0) between = 0;   // idle between requests, not the token's
    }
    c[kSample] += between;
    for (int i = 0; i < kCount; ++i) a.b[i] += c[i], c[i] = 0;
    a.wall += wall + between;
    if (wall + between > a.worst) a.worst = wall + between;
    a.tokens += n;
    ++a.calls;
    last_end() = end;
    if (!dec) {
        print("prompt", a);
        a.clear();
    } else if (a.tokens >= k) {
        print("decode", a);
        a.clear();
    }
}

struct Span {   // adds its lifetime to a bucket of cur()
    int b;
    Clock::time_point t0;
    bool on;
    explicit Span(int bucket) : b(bucket), t0(), on(every() > 0) {
        if (on) t0 = Clock::now();
    }
    ~Span() {
        if (on) cur()[b] += ms(t0, Clock::now());
    }
};

}  // namespace poly_tm
