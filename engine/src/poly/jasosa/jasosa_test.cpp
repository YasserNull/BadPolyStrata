// src/poly/jasosa/jasosa_test.cpp - tests for the penalty spy.  No GPU and no model: hidden states are made up here.
//
//   c++ -std=c++20 -Isrc/poly/jasosa src/poly/jasosa/jasosa_test.cpp src/poly/jasosa/*.cpp -o jasosa_test
//   (leave tool.cpp out) && ./jasosa_test
#include "jasosa.hpp"
#include "fingerprint.hpp"
#include "key.hpp"
#include "trace.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly::jasosa;

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::vector<float> random_row(std::mt19937& rng, int n) {
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> v((size_t) n);
    for (auto& x : v) x = d(rng);
    return v;
}

void test_model_id() {
    const uint64_t a = model_id("qwen35moe", 40, 2048, 248320, 123);
    check(a == model_id("qwen35moe", 40, 2048, 248320, 123), "model id is the same for the same model");
    check(a != model_id("qwen35moe", 40, 2048, 248320, 124), "model id changes with the file size");
    check(a != model_id("qwen4", 40, 2048, 248320, 123), "model id changes with the architecture");
}

void test_keys() {
    std::mt19937 rng(1);
    const int n = 2048;
    const auto h = random_row(rng, n);
    const Key k = quantize(h.data(), n, 7);
    check(k.layer == 7 && k.q.size() == (size_t) n && k.scale > 0.f, "quantize keeps layer, length and a scale");
    check(cosine(k, h.data(), n) > 0.999f, "a key is close to the row it came from");

    std::vector<float> back((size_t) n);
    dequantize(k, back.data());
    float worst = 0.f;
    for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(back[(size_t) i] - h[(size_t) i]));
    check(worst <= k.scale * 0.5f + 1e-6f, "dequantize is within half a step");

    const auto other = random_row(rng, n);
    check(std::fabs(cosine(k, other.data(), n)) < 0.1f, "a random row is far from the key");

    std::vector<float> neg(h);
    for (auto& x : neg) x = -x;
    check(cosine(k, neg.data(), n) < -0.999f, "the negated row is opposite");
    check(cosine(k, quantize(neg.data(), n, 7)) < -0.999f, "key against key works the same");

    std::vector<float> zeros((size_t) n, 0.f);
    const Key z = quantize(zeros.data(), n, 0);
    check(z.scale == 0.f && cosine(z, h.data(), n) == 0.f, "a zero row gives a zero key and cosine 0");
    check(cosine(k, zeros.data(), n) == 0.f, "a zero hidden state gives cosine 0");

    check(throws([&] { (void) cosine(k, h.data(), n - 1); }), "lengths must match");
    std::vector<float> bad(h);
    bad[3] = NAN;
    check(throws([&] { (void) quantize(bad.data(), n, 0); }), "NaN is refused");
    check(throws([&] { (void) quantize(h.data(), 0, 0); }), "an empty row is refused");
}

Record make_record(std::mt19937& rng, int n_embd, int32_t bad, int32_t alt) {
    Record r;
    r.bad_token = bad;
    r.alt_token = alt;
    r.threshold = 0.8f;
    r.strength = 6.f;
    const auto h = random_row(rng, n_embd);
    r.keys.push_back(quantize(h.data(), n_embd, kOutputLayer));
    const auto m = random_row(rng, n_embd);
    r.keys.push_back(quantize(m.data(), n_embd, 30));
    r.route = {{30, 5}, {30, 77}, {31, 2}};
    return r;
}

std::string temp_path(const char* name) {
    return (std::filesystem::temp_directory_path() / (std::string("jasosa_test_") + name)).string();
}

void test_fingerprint_file() {
    std::mt19937 rng(2);
    Fingerprints f;
    f.header = {model_id("qwen35moe", 40, 64, 1000, 9), 64, 1000};
    f.records.push_back(make_record(rng, 64, 10, 11));
    f.records.push_back(make_record(rng, 64, 999, -1));

    const auto bytes = encode(f);
    const Fingerprints g = decode(bytes);
    check(g.header.model_id == f.header.model_id && g.header.n_embd == 64 && g.header.n_vocab == 1000,
          "the header comes back");
    check(g.records.size() == 2, "both records come back");
    for (size_t i = 0; i < 2; ++i) {
        const Record& a = f.records[i];
        const Record& b = g.records[i];
        check(a.bad_token == b.bad_token && a.alt_token == b.alt_token && a.threshold == b.threshold &&
                  a.strength == b.strength && a.route == b.route && a.keys.size() == b.keys.size(),
              "a record comes back as it was");
        for (size_t k = 0; k < a.keys.size(); ++k)
            check(a.keys[k].layer == b.keys[k].layer && a.keys[k].scale == b.keys[k].scale && a.keys[k].q == b.keys[k].q,
                  "a key comes back as it was");
    }

    Fingerprints empty;
    empty.header = f.header;
    check(decode(encode(empty)).records.empty(), "a file with no records is fine");

    auto damaged = bytes;
    damaged[40] ^= 1;
    check(throws([&] { (void) decode(damaged); }), "a flipped bit is caught by the checksum");
    auto cut = bytes;
    cut.resize(cut.size() / 2);
    check(throws([&] { (void) decode(cut); }), "half a file is refused");
    auto wrong = bytes;
    wrong[0] = 'X';
    check(throws([&] { (void) decode(wrong); }), "another magic is refused");

    Fingerprints bad = f;
    bad.records[0].alt_token = bad.records[0].bad_token;
    check(throws([&] { (void) encode(bad); }), "alt == bad is refused");
    bad = f;
    bad.records[0].bad_token = 1000;
    check(throws([&] { (void) encode(bad); }), "a token outside the vocabulary is refused");
    bad = f;
    bad.records[0].keys[1].layer = kOutputLayer;
    check(throws([&] { (void) encode(bad); }), "two keys at one layer are refused");
    bad = f;
    bad.records[0].keys[0].q.pop_back();
    check(throws([&] { (void) encode(bad); }), "a key of another width is refused");
    bad = f;
    bad.records[0].threshold = 1.f;
    check(throws([&] { (void) encode(bad); }), "threshold 1 is refused");
    bad = f;
    bad.records[0].keys.clear();
    check(throws([&] { (void) encode(bad); }), "a record without keys is refused");

    const std::string path = temp_path("file.jssa");
    save(path, f);
    check(load(path).records.size() == 2, "save and load");
    check(load_for(path, f.header).records.size() == 2, "load_for the same model");
    Header other = f.header;
    other.model_id ^= 1;
    check(throws([&] { (void) load_for(path, other); }), "load_for another model is refused");
    std::filesystem::remove(path);
    check(throws([&] { (void) load(path); }), "a missing file is refused");
}

// Feeds the recorder what an engine would for one position.
void feed(Tap& t, int64_t pos, const std::vector<float>& out_row, const std::vector<float>& mid_row,
          std::vector<float>& logits, int32_t picked) {
    if (t.wants_layer(20)) t.on_hidden(20, pos, mid_row.data(), (int) mid_row.size());
    if (t.wants_layer(kOutputLayer)) t.on_hidden(kOutputLayer, pos, out_row.data(), (int) out_row.size());
    if (t.wants_routes()) {
        const int32_t ex[3] = {(int32_t) (pos % 7), 40, 41};
        t.on_route(20, pos, ex, 3);
    }
    t.on_logits(pos, logits.data(), (int) logits.size());
    t.on_picked(pos, picked);
}

void test_trace() {
    std::mt19937 rng(3);
    const int n_embd = 32, n_vocab = 50;
    const Header h{model_id("qwen35moe", 40, n_embd, n_vocab, 1), (uint32_t) n_embd, (uint32_t) n_vocab};
    TraceConfig cfg;
    cfg.layers = {20, kOutputLayer};
    cfg.top_k = 3;
    TraceRecorder rec(h, cfg);
    check(rec.wants_layer(20) && rec.wants_layer(kOutputLayer) && !rec.wants_layer(5), "wants only its layers");

    std::vector<std::vector<float>> outs;
    for (int64_t pos = 10; pos < 14; ++pos) {
        outs.push_back(random_row(rng, n_embd));
        const auto mid = random_row(rng, n_embd);
        std::vector<float> logits((size_t) n_vocab, 0.f);
        logits[7] = 5.f;
        logits[9] = 4.f;
        logits[3] = 3.f;
        const auto before = logits;
        feed(rec, pos, outs.back(), mid, logits, 7);
        check(logits == before, "the recorder leaves the logits alone");
    }
    const Trace& t = rec.trace();
    check(t.steps.size() == 4 && t.steps[0].pos == 10 && t.steps[3].pos == 13, "one step per position");
    const Step& s = t.steps[2];
    check(s.picked == 7 && s.keys.size() == 2 && s.route.size() == 3, "a step has its token, keys and route");
    check(s.top.size() == 3 && s.top[0].token == 7 && s.top[1].token == 9 && s.top[2].token == 3, "top tokens in order");
    check(cosine(s.keys[1], outs[2].data(), n_embd) > 0.999f, "the output key is the output row");

    Record r = mark(s, MarkOptions{});
    check(r.bad_token == 7 && r.alt_token == 9, "mark: the picked token is bad, the next likeliest the alternative");
    check(r.keys.size() == 2 && r.route.size() == 3, "mark keeps the path");
    MarkOptions only_out;
    only_out.layers = {kOutputLayer};
    only_out.alt = -1;
    only_out.with_route = false;
    r = mark(s, only_out);
    check(r.keys.size() == 1 && r.keys[0].layer == kOutputLayer && r.alt_token == -1 && r.route.empty(),
          "mark with one layer, no alternative and no route");
    MarkOptions missing;
    missing.layers = {3};
    check(throws([&] { (void) mark(s, missing); }), "mark of a layer the step does not have is refused");
    Step unpicked = s;
    unpicked.picked = -1;
    check(throws([&] { (void) mark(unpicked, MarkOptions{}); }), "mark of a step with no token is refused");

    const Trace back = decode_trace(encode(t));
    check(back.steps.size() == 4 && back.steps[2].picked == 7 && back.steps[2].keys[0].q == s.keys[0].q &&
              back.steps[2].route == s.route && back.steps[2].top.size() == 3 && back.steps[2].top[1].token == 9,
          "a trace file keeps its steps");
    auto damaged = encode(t);
    damaged[damaged.size() / 2] ^= 0x10;
    check(throws([&] { (void) decode_trace(damaged); }), "a damaged trace is refused");

    rec.on_rewind(12);
    check(rec.trace().steps.size() == 2, "rewind forgets the positions from there");
    std::vector<float> lg((size_t) n_vocab, 0.f);
    check(throws([&] { rec.on_logits(5, lg.data(), n_vocab); }), "going back without a rewind is a bug, and loud");
}

}  // namespace

int main() {
    test_model_id();
    test_keys();
    test_fingerprint_file();
    test_trace();
    std::printf("jasosa_test: %d checks passed\n", checks);
    return 0;
}
