// src/jasosa/jasosa_test.cpp - tests for the penalty spy.  No GPU and no model: hidden states are made up here.
//
//   cd engine/src/jasosa
//   c++ -std=c++20 jasosa_test.cpp jasosa.cpp key.cpp fingerprint.cpp trace.cpp spy.cpp calibrate.cpp hook.cpp -o t
//   ./t
#include "jasosa.hpp"
#include "calibrate.hpp"
#include "fingerprint.hpp"
#include "io.hpp"
#include "hook.hpp"
#include "answer.hpp"
#include "find.hpp"
#include "judge.hpp"
#include "learn.hpp"
#include "trials.hpp"
#include "key.hpp"
#include "steplog.hpp"
#include "loop.hpp"
#include "notes.hpp"
#include "resume.hpp"
#include "serve.hpp"
#include "spy.hpp"
#include "trace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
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

// Version 2: the action and the note.  Version 1 files load as penalty records and re-save byte for byte.
void test_note_format() {
    std::mt19937 rng(21);
    Fingerprints f;
    f.header = {model_id("qwen35moe", 40, 64, 1000, 9), 64, 1000};
    f.records.push_back(make_record(rng, 64, 10, 11));
    f.records.push_back(make_record(rng, 64, 999, -1));
    const auto v1 = encode(f);
    check(v1[4] == 1 && v1[5] == 0, "a file of penalty records is written as version 1");
    check(version_for(f) == 1, "version_for: penalty only is 1");
    const Fingerprints back = decode(v1);
    check(back.records[0].action == kActPenalty && back.records[0].note.empty(), "a version 1 record reads as a penalty");
    check(encode(back) == v1, "a version 1 file re-saves byte for byte");

    Fingerprints n = f;
    Record note = make_record(rng, 64, 12, -1);
    note.action = kActNote;
    note.note = "Sara is one of the sisters.\nCount her too.";
    n.records.push_back(note);
    Record both = make_record(rng, 64, 13, 14);
    both.action = kActBoth;
    both.note = "Check the type of x first.";
    n.records.push_back(both);
    Record no_bad = make_record(rng, 64, -1, -1);
    no_bad.action = kActNote;
    no_bad.note = "A note with no token named.";
    n.records.push_back(no_bad);
    const auto v2 = encode(n);
    check(v2[4] == 2 && version_for(n) == 2, "a file with a note is written as version 2");
    const Fingerprints m = decode(v2);
    check(m.records.size() == 5, "every record of a version 2 file comes back");
    check(m.records[0].action == kActPenalty && m.records[0].note.empty(), "a penalty record in version 2 stays one");
    check(m.records[2].action == kActNote && m.records[2].note == note.note, "a note record and its text come back");
    check(m.records[3].action == kActBoth && m.records[3].note == both.note && m.records[3].alt_token == 14,
          "a both record comes back");
    check(m.records[4].bad_token == -1, "a note record may name no bad token");
    check(m.records[2].keys.size() == note.keys.size() && m.records[2].keys[0].q == note.keys[0].q, "a note record's keys come back");
    check(encode(m) == v2, "a version 2 file re-saves byte for byte");

    Fingerprints bad = n;
    bad.records[2].note.clear();
    check(throws([&] { (void) encode(bad); }), "the note bit without a note is refused");
    bad = n;
    bad.records[0].note = "a note on a penalty-only record";
    check(throws([&] { (void) encode(bad); }), "a note without the note bit is refused");
    bad = n;
    bad.records[2].action = 4;
    check(throws([&] { (void) encode(bad); }), "an unknown action is refused");
    bad = n;
    bad.records[2].action = 0;
    check(throws([&] { (void) encode(bad); }), "action 0 is refused");
    bad = n;
    bad.records[3].bad_token = -1;
    check(throws([&] { (void) encode(bad); }), "the penalty bit needs a bad token");
    bad = n;
    bad.records[2].note = std::string(kMaxNoteBytes + 1, 'a');
    check(throws([&] { (void) encode(bad); }), "a note over the limit is refused");
    bad.records[2].note = std::string(kMaxNoteBytes, 'a');
    check(!throws([&] { (void) encode(bad); }), "a note at the limit is fine");
    for (const char* t : {"then </think> the answer", "<|im_end|>", "open <think> again", "caf\xc3\xa9", "bell\x07"}) {
        bad = n;
        bad.records[2].note = t;
        check(throws([&] { (void) encode(bad); }), "a note with a special token or a byte outside printable ASCII is refused");
    }
    check(check_note("Count the sister herself.").empty() && !check_note("").empty(), "check_note");

    auto future = v2;
    future[4] = kFingerprintVersion + 1;   // a version after this build's, with the checksum made again
    future.resize(future.size() - 4);
    const uint32_t c = io::crc32(future.data(), future.size());
    for (int i = 0; i < 4; ++i) future.push_back((uint8_t) (c >> (8 * i)));
    check(throws([&] { (void) decode(future); }), "a version this build does not know is refused");

    const std::string path = temp_path("notes.jssa");
    save(path, n);
    check(load(path).records[3].note == both.note, "a version 2 file saves and loads");
    std::filesystem::remove(path);
}

// Version 3: prompt (fact) records.  Their rules, the bytes, and the step spy leaving them alone.
void test_fact_format() {
    std::mt19937 rng(31);
    const int n = 64;
    Fingerprints f;
    f.header = {model_id("qwen35moe", 40, n, 1000, 9), (uint32_t) n, 1000};
    Record note = make_record(rng, n, -1, -1);
    note.action = kActNote;
    note.note = "an earlier note";
    f.records.push_back(note);
    const auto v2 = encode(f);
    check(v2[4] == 2, "facts: a file of step notes stays version 2");

    Record fact;
    fact.action = kActNote;
    fact.where = kWherePrompt;
    fact.note = "Ada wrote the first program.";
    fact.threshold = 0.8f;
    const auto a = random_row(rng, n), b = random_row(rng, n);
    fact.keys.push_back(quantize(a.data(), n, 16));
    fact.keys.push_back(quantize(b.data(), n, 16));   // two keys at one layer: alternatives
    Fingerprints g = f;
    g.records.push_back(fact);
    check(version_for(g) == 3, "facts: a prompt record makes version 3");
    const auto v3 = encode(g);
    check(v3[4] == 3, "facts: written as version 3");
    const Fingerprints back = decode(v3);
    check(back.records.size() == 2 && back.records[0].where == kWhereStep && back.records[1].where == kWherePrompt,
          "facts: where comes back for each record");
    check(back.records[1].keys.size() == 2 && back.records[1].keys[1].q == fact.keys[1].q && back.records[1].note == fact.note,
          "facts: both keys and the note come back");
    check(encode(back) == v3, "facts: a version 3 file re-saves byte for byte");

    Fingerprints bad = g;
    bad.records[1].action = kActBoth;
    bad.records[1].bad_token = 5;
    check(throws([&] { (void) encode(bad); }), "facts: a prompt record with a penalty is refused");
    bad = g;
    bad.records[1].alt_token = 5;
    check(throws([&] { (void) encode(bad); }), "facts: a prompt record naming a token is refused");
    bad = g;
    bad.records[1].route.push_back({16, 3});
    check(throws([&] { (void) encode(bad); }), "facts: a prompt record with a route is refused");
    bad = g;
    bad.records[1].keys[0].layer = kOutputLayer;
    check(throws([&] { (void) encode(bad); }), "facts: a prompt record keyed at the output row is refused");
    bad = g;
    bad.records[1].where = 2;
    check(throws([&] { (void) encode(bad); }), "facts: an unknown where is refused");
    bad = g;
    bad.records[0].keys.push_back(bad.records[0].keys[0]);
    check(throws([&] { (void) encode(bad); }), "facts: a step record still may not have two keys at one layer");

    // the step spy: the fact record never fires at a step, even on its own key's row at that layer
    Spy spy(back);
    check(!spy.wants_layer(16), "facts: the spy does not ask for a fact record's layer");
    std::vector<float> logits(1000, 0.f);
    spy.on_hidden(kOutputLayer, 0, a.data(), n);
    spy.on_logits(0, logits.data(), 1000);
    for (const Fire& x : spy.last_fires()) check(x.record != 1, "facts: the spy never fires a fact record");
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
    {   // automatic strength: logits 7:5.0 (bad), 9:4.0, 3:3.0 (best other for alt 9 is 3.0; for alt 3 it is 9 at 4.0)
        MarkOptions a;
        a.alt = 3;
        MarkReport rep;
        r = mark(s, a, &rep);   // other = 4.0 (token 9), alt = 3.0, g = 0.5: (4-3+1)/0.5 = 4 ; bad: (5-3+1)/1.5 = 2 -> floor 8
        check(rep.automatic && rep.strength == 8.f && std::string(rep.term) == "minimum" && r.strength == 8.f,
              "auto strength: the minimum when the margin is already reached");
        check(std::fabs(rep.over_other - (3.f + 4.f - 4.f)) < 1e-4f && std::fabs(rep.over_bad - (3.f + 4.f - (5.f - 8.f))) < 1e-4f,
              "auto strength: predicted margins");
        Step t2 = s;   // widen the gap: other 9 at 12.0, alt 3 at 3.0, bad 7 at 13.0
        t2.top = {{7, 13.f}, {9, 12.f}, {3, 3.f}};
        a.strength_max = 100.f;
        r = mark(t2, a, &rep);   // (12-3+1)/0.5 = 20 sets it
        check(std::fabs(r.strength - 20.f) < 1e-4f && std::string(rep.term) == "other token" &&
                  std::fabs(rep.over_other - 1.f) < 1e-4f && !rep.capped,
              "auto strength: the other token sets it and the alternative ends exactly the margin above");
        a.strength_max = 16.f;
        r = mark(t2, a, &rep);
        check(r.strength == 16.f && rep.capped && std::string(rep.term) == "maximum" && rep.over_other < 1.f,
              "auto strength: the cap is reported");
        t2.top = {{7, 30.f}, {3, 3.f}};   // no other token; the bad token sets it: (30-3+1)/1.5 = 18.67
        a.strength_max = 100.f;
        r = mark(t2, a, &rep);
        check(!rep.has_other && std::string(rep.term) == "bad token" && std::fabs(r.strength - 28.f / 1.5f) < 1e-3f,
              "auto strength: the bad token sets it when no other token is kept");
        a.margin = 3.f;
        r = mark(s, a, &rep);   // (4-3+3)/0.5 = 8
        check(std::fabs(r.strength - 8.f) < 1e-4f, "auto strength: --margin");
        a.alt = 40;
        check(throws([&] { (void) mark(s, a); }), "auto strength: an alternative not among the kept tokens is refused");
        a.strength_set = true;
        a.strength = 5.f;
        r = mark(s, a, &rep);
        check(r.strength == 5.f && !rep.automatic && r.alt_token == 40, "an explicit strength wins and needs no kept alternative");
        MarkOptions none;
        none.alt = -1;
        r = mark(s, none, &rep);
        check(r.strength == 8.f && !rep.automatic, "no alternative: the default strength");
        r = mark(s, MarkOptions{}, &rep);
        check(r.strength == 8.f && !rep.automatic, "automatic alternative: the default strength");
    }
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

std::vector<float> mix(const std::vector<float>& a, float wa, const std::vector<float>& b, float wb) {
    std::vector<float> v(a.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = wa * a[i] + wb * b[i];
    return v;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Runs one position through the spy: the output row, then the logits; returns the logits after.
std::vector<float> run(Spy& spy, int64_t pos, const std::vector<float>& out_row, int n_vocab,
                       const std::vector<float>* mid_row = nullptr, const std::vector<int32_t>& experts = {}) {
    if (mid_row && spy.wants_layer(20)) spy.on_hidden(20, pos, mid_row->data(), (int) mid_row->size());
    if (spy.wants_layer(kOutputLayer)) spy.on_hidden(kOutputLayer, pos, out_row.data(), (int) out_row.size());
    if (spy.wants_routes() && !experts.empty()) spy.on_route(20, pos, experts.data(), (int) experts.size());
    std::vector<float> logits((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) logits[(size_t) i] = 0.01f * (float) i;
    spy.on_logits(pos, logits.data(), n_vocab);
    return logits;
}

std::vector<float> plain_logits(int n_vocab) {
    std::vector<float> logits((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i) logits[(size_t) i] = 0.01f * (float) i;
    return logits;
}

void test_spy() {
    std::mt19937 rng(4);
    const int n_embd = 256, n_vocab = 100;
    const Header h{1234, (uint32_t) n_embd, (uint32_t) n_vocab};

    // No file: the spy asks for nothing and touches nothing.
    Spy none(Fingerprints{h, {}});
    check(!none.wants_layer(kOutputLayer) && !none.wants_layer(0) && !none.wants_routes(), "an empty spy wants nothing");
    const auto r0 = run(none, 0, random_row(rng, n_embd), n_vocab);
    check(same_bits(r0, plain_logits(n_vocab)) && none.last_fires().empty(), "an empty spy leaves the logits bit for bit");

    // The mistake: the same token after two prompts.  The row holds the token's part and the prompt's part.
    const auto token_part = random_row(rng, n_embd);
    const auto write_c = random_row(rng, n_embd);       // "write C code"
    const auto write_this = random_row(rng, n_embd);    // "write import stdio.h"
    const auto wrong = mix(token_part, 1.f, write_c, 1.f);
    const auto asked = mix(token_part, 1.f, write_this, 1.f);

    Record rec;
    rec.bad_token = 42;
    rec.alt_token = 43;
    rec.threshold = 0.9f;
    rec.strength = 8.f;
    rec.keys.push_back(quantize(wrong.data(), n_embd, kOutputLayer));
    Spy spy(Fingerprints{h, {rec}});
    check(spy.wants_layer(kOutputLayer) && !spy.wants_layer(20) && !spy.wants_routes(), "the spy wants its key's layer");

    const auto fired = run(spy, 5, wrong, n_vocab);
    check(spy.last_fires().size() == 1 && spy.last_fires()[0].gate > 0.95f, "the same path fires the neuron");
    const auto base = plain_logits(n_vocab);
    check(fired[42] < base[42] - 7.f && fired[43] > base[43] + 3.5f, "the bad token goes down, the alternative up");
    int changed = 0;
    for (int i = 0; i < n_vocab; ++i) changed += fired[(size_t) i] != base[(size_t) i];
    check(changed == 2, "only the two tokens change");

    const auto other = run(spy, 6, asked, n_vocab);
    check(spy.last_fires().empty() && same_bits(other, base), "the same token after another prompt: nothing changes");

    // A note record fires (it is in last_fires) and leaves every logit as it is; a both record lowers as a penalty does.
    Record note_rec = rec;
    note_rec.action = kActNote;
    note_rec.note = "Look again at who is asking.";
    Spy note_spy(Fingerprints{h, {note_rec}});
    const auto noted = run(note_spy, 5, wrong, n_vocab);
    check(note_spy.last_fires().size() == 1 && same_bits(noted, base), "a note record fires and changes no logit");
    Record no_tok = note_rec;
    no_tok.bad_token = -1;
    no_tok.alt_token = -1;
    Spy no_tok_spy(Fingerprints{h, {no_tok}});
    check(same_bits(run(no_tok_spy, 5, wrong, n_vocab), base) && no_tok_spy.last_fires().size() == 1,
          "a note record with no bad token fires and changes nothing");
    Record both_rec = note_rec;
    both_rec.action = kActBoth;
    Spy both_spy(Fingerprints{h, {both_rec}});
    check(same_bits(run(both_spy, 5, wrong, n_vocab), fired), "a both record lowers and raises as the penalty record does");
    check(same_bits(run(spy, 7, random_row(rng, n_embd), n_vocab), base), "an unrelated row: nothing changes");

    // The gate grows from the threshold: a path a little off fires less.
    const auto near = mix(wrong, 1.f, random_row(rng, n_embd), 0.3f);
    const auto weaker = run(spy, 8, near, n_vocab);
    check(spy.last_fires().size() == 1 && spy.last_fires()[0].gate < 0.95f && weaker[42] > fired[42],
          "a nearer-the-threshold path fires less");

    // On the logits of another position than the one seen, nothing happens.
    spy.on_hidden(kOutputLayer, 9, wrong.data(), n_embd);
    auto lg = plain_logits(n_vocab);
    spy.on_logits(10, lg.data(), n_vocab);
    check(same_bits(lg, base), "a row seen at another position is not used");
    spy.on_hidden(kOutputLayer, 11, wrong.data(), n_embd);
    spy.on_rewind(11);
    lg = plain_logits(n_vocab);
    spy.on_logits(11, lg.data(), n_vocab);
    check(same_bits(lg, base), "a rewind forgets what was seen");

    // Two keys: both layers must be seen and match.
    const auto mid = random_row(rng, n_embd);
    Record two = rec;
    two.keys.push_back(quantize(mid.data(), n_embd, 20));
    Spy spy2(Fingerprints{h, {two}});
    check(spy2.wants_layer(20) && spy2.wants_layer(kOutputLayer), "a two-key record wants both layers");
    run(spy2, 1, wrong, n_vocab, &mid);
    check(spy2.last_fires().size() == 1, "both layers match: fires");
    run(spy2, 2, wrong, n_vocab, nullptr);
    check(spy2.last_fires().empty(), "a layer not seen: no fire on half a path");
    const auto mid_other = random_row(rng, n_embd);
    run(spy2, 3, wrong, n_vocab, &mid_other);
    check(spy2.last_fires().empty(), "one layer off: the mean falls under the threshold");

    // The route.
    Record routed = rec;
    routed.route = {{20, 5}, {20, 77}};
    Spy spy3(Fingerprints{h, {routed}});
    check(spy3.wants_routes(), "a record with a route wants routes");
    run(spy3, 1, wrong, n_vocab, nullptr, {5, 77, 3});
    check(spy3.last_fires().size() == 1, "the experts on the path: fires");
    run(spy3, 2, wrong, n_vocab, nullptr, {5, 9, 3});
    check(spy3.last_fires().size() == 1, "half the experts (min_route_overlap 0.5): fires");
    run(spy3, 3, wrong, n_vocab, nullptr, {1, 2, 3});
    check(spy3.last_fires().empty(), "other experts: no fire");

    // max_fire: the strongest act, the rest do not.
    Fingerprints many{h, {}};
    for (int i = 0; i < 6; ++i) {
        Record x = rec;
        x.bad_token = 50 + i;
        x.alt_token = -1;
        x.threshold = 0.5f + 0.05f * (float) i;
        many.records.push_back(x);
    }
    SpyConfig cfg;
    cfg.max_fire = 2;
    Spy spy4(many, cfg);
    const auto capped = run(spy4, 1, wrong, n_vocab);
    check(spy4.last_fires().size() == 2 && spy4.last_fires()[0].record == 0 && spy4.last_fires()[1].record == 1,
          "max_fire keeps the strongest");
    check(capped[52] == base[52] && capped[50] < base[50], "only the kept neurons act");

    SpyConfig bad_cfg;
    bad_cfg.probe = 0;
    check(throws([&] { Spy x(Fingerprints{h, {}}, bad_cfg); }), "a config out of range is refused");
    Record broken = rec;
    broken.bad_token = n_vocab;
    check(throws([&] { Spy x(Fingerprints{h, {broken}}); }), "a broken record is refused at load");
}

void test_spy_index() {
    std::mt19937 rng(5);
    const int n_embd = 64, n_vocab = 4000, n = 2000;
    const Header h{1, (uint32_t) n_embd, (uint32_t) n_vocab};
    Fingerprints f{h, {}};
    std::vector<std::vector<float>> rows;
    for (int i = 0; i < n; ++i) {
        rows.push_back(random_row(rng, n_embd));
        Record r;
        r.bad_token = i;
        r.threshold = 0.95f;
        r.keys.push_back(quantize(rows.back().data(), n_embd, kOutputLayer));
        f.records.push_back(std::move(r));
    }
    Spy spy(f);
    size_t looked = 0;
    int found = 0, fired_right = 0;
    for (int q = 0; q < 300; ++q) {
        const int i = (q * 7) % n;
        auto row = mix(rows[(size_t) i], 1.f, random_row(rng, n_embd), 0.1f);
        std::vector<float> unit_row(row);
        double nn = 0.0;
        for (float x : unit_row) nn += (double) x * x;
        for (float& x : unit_row) x = (float) (x / std::sqrt(nn));
        const auto c = spy.candidates(kOutputLayer, unit_row.data());
        looked += c.size();
        found += std::find(c.begin(), c.end(), (size_t) i) != c.end();
        run(spy, q, row, n_vocab);
        fired_right += spy.last_fires().size() == 1 && spy.last_fires()[0].record == (size_t) i;
    }
    check(found == 300, "the index finds the matching record every time");
    check(fired_right == 300, "and only that one fires");
    check(looked / 300 < (size_t) n / 4, "the index looks at far fewer records than all of them");
    std::printf("  index: %zu of %d records looked at per token on average\n", looked / 300, n);
}

void test_calibrate() {
    std::mt19937 rng(6);
    const int n_embd = 256;
    const auto token_part = random_row(rng, n_embd);
    const auto ctx_c = random_row(rng, n_embd);
    const auto ctx_c2 = random_row(rng, n_embd);
    const auto ctx_asked = random_row(rng, n_embd);
    const auto path_of = [&](const std::vector<float>& ctx, float w) {
        const auto row = mix(token_part, 1.f, ctx, w);
        return Path{quantize(row.data(), n_embd, kOutputLayer)};
    };
    Record r;
    r.bad_token = 1;
    r.keys = path_of(mix(ctx_c, 1.f, ctx_c2, 0.f), 1.f);   // "write C code"

    const Path same = path_of(ctx_c, 1.f);
    const Path also_wrong = path_of(mix(ctx_c, 1.f, ctx_c2, 0.4f), 1.f);   // a close rewording of the C prompt
    const Path asked = path_of(ctx_asked, 1.f);                             // "write import stdio.h"
    check(std::fabs(path_score(r, same) - 1.f) < 1e-3f, "a record scores 1 on its own path");
    check(std::isnan(path_score(r, Path{quantize(token_part.data(), n_embd, 3)})), "a missing layer scores NaN");

    const Calibration c = calibrate(r, {same, also_wrong}, {asked});
    check(c.ok && c.threshold > c.highest_quiet && c.threshold < c.lowest_fire, "the threshold sits between the two sides");
    check(path_score(r, also_wrong) > c.threshold && path_score(r, asked) < c.threshold,
          "it fires on the rewording and stays quiet on the other prompt");

    const Calibration clash = calibrate(r, {asked}, {same});
    check(!clash.ok, "a quiet path closer than a firing one cannot be told apart");

    const Calibration alone = calibrate(r, {}, {});
    check(alone.ok && alone.threshold > 0.9f && alone.threshold < 1.f, "with no paths: just under its own path");
    check(throws([&] { (void) calibrate(r, {Path{quantize(token_part.data(), n_embd, 3)}}, {}); }),
          "a firing path without the record's layer is refused");
}

void test_hook() {
    std::mt19937 rng(7);
    const int n_embd = 64, n_vocab = 100;
    const Header h{99, (uint32_t) n_embd, (uint32_t) n_vocab};
    std::map<std::string, std::string> env;
    const auto get = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };

    check(!settings_from_env(get).on() && Hook::make(settings_from_env(get), h) == nullptr,
          "nothing set: no hook, the engine runs as before");

    env["STRATA_JASOSA_LAYERS"] = "20,out";
    check(settings_from_env(get).trace_layers == std::vector<int>{20, kOutputLayer}, "the layer list is read");
    env["STRATA_JASOSA_LAYERS"] = "20,,out";
    check(throws([&] { (void) settings_from_env(get); }), "a layer list it cannot read is refused");
    env["STRATA_JASOSA_LAYERS"] = "20,out";

    const std::string run = temp_path("hook.jssa"), trace = temp_path("hook.jstr");
    env["STRATA_JASOSA_RUN"] = run;
    check(throws([&] { (void) Hook::make(settings_from_env(get), h); }), "a missing fingerprint file fails loudly");

    const auto wrong = random_row(rng, n_embd);
    Record rec;
    rec.bad_token = 4;
    rec.alt_token = 5;
    rec.keys.push_back(quantize(wrong.data(), n_embd, kOutputLayer));
    save(run, Fingerprints{h, {rec}});
    Header other = h;
    other.model_id = 1;
    check(throws([&] { (void) Hook::make(settings_from_env(get), other); }), "fingerprints of another model fail loudly");

    env["STRATA_JASOSA_TRACE"] = trace;
    auto hook = Hook::make(settings_from_env(get), h);
    check(hook && hook->spy() && hook->recorder(), "both modes at once");
    check(hook->wants_layer(20) && hook->wants_layer(kOutputLayer) && !hook->wants_layer(3), "the hook wants both sets");

    std::vector<float> logits((size_t) n_vocab, 0.f);
    logits[4] = 3.f;
    logits[5] = 2.f;
    hook->on_hidden(kOutputLayer, 0, wrong.data(), n_embd);
    hook->on_logits(0, logits.data(), n_vocab);
    hook->on_picked(0, 5);
    check(logits[4] < 3.f && hook->spy()->last_fires().size() == 1, "the spy acted on the logits");
    check(hook->recorder()->trace().steps.size() == 1 && hook->recorder()->trace().steps[0].top[0].token == 5,
          "the trace keeps the logits as the spy left them");
    hook->finish();
    check(load_trace(trace).steps.size() == 1, "finish writes the trace");

    // what the engine gives today: the output row, no routes
    const EngineGives out_only{{kOutputLayer}, false};
    check(throws([&] { hook->require(out_only); }), "a trace layer the engine does not give is refused");
    check(!throws([&] { hook->require(EngineGives{{20, kOutputLayer}, true}); }), "an engine that gives it all passes");
    env["STRATA_JASOSA_LAYERS"] = "out";
    auto out_hook = Hook::make(settings_from_env(get), h);
    check(!throws([&] { out_hook->require(out_only); }), "output-row keys and trace pass with the output row alone");

    // one turn through before_pick(): the row, then the logits, then the pick
    std::vector<float> l2((size_t) n_vocab, 0.f);
    l2[4] = 3.f;
    l2[5] = 2.f;
    out_hook->before_pick(7, wrong.data(), n_embd, l2.data(), n_vocab);
    out_hook->on_picked(7, 5);
    check(l2[4] < 3.f && out_hook->recorder()->trace().steps.size() == 1 &&
              out_hook->recorder()->trace().steps[0].pos == 7 && out_hook->recorder()->trace().steps[0].keys.size() == 1,
          "before_pick feeds the row and fires on the logits");
    out_hook->on_rewind(0);
    check(out_hook->recorder()->trace().steps.empty(), "a rewind to the start forgets the steps");

    Record routed = rec;
    routed.route.push_back(Route{3, 17});
    save(run, Fingerprints{h, {routed}});
    env.erase("STRATA_JASOSA_TRACE");
    auto routed_hook = Hook::make(settings_from_env(get), h);
    check(throws([&] { routed_hook->require(out_only); }), "a record with a route is refused without routes");
    Record mid = rec;
    mid.keys[0].layer = 20;
    save(run, Fingerprints{h, {mid}});
    auto mid_hook = Hook::make(settings_from_env(get), h);
    check(throws([&] { mid_hook->require(out_only); }), "a key at a middle layer is refused without that layer");
    std::filesystem::remove(run);
    std::filesystem::remove(trace);
}

}  // namespace

// A made-up vocabulary for the injector: 1 <think>, 2 </think>, 3 ".", 20 a plain word; record 0's note is
// 10 (prefix) 11 12 13, record 1's is 10 14 15.
NoteTokens toy_note_tokens() {
    NoteTokens t;
    t.think_start = 1;
    t.think_end = 2;
    t.boundary.assign(32, 0);
    t.boundary[3] = 1;
    return t;
}

std::vector<NoteText> toy_notes() {
    return {NoteText{0, "check the units", {10, 11, 12, 13}, 1}, NoteText{1, "count again", {10, 14, 15}, 1}};
}

void test_notes() {
    // the settings
    {
        const NoteConfig d = parse_notes(nullptr, nullptr, nullptr);
        check(d.on && d.max_notes == 3 && d.wait == 64 && d.suffix == "\n" && d.prefix.rfind("\nNote to self", 0) == 0,
              "notes: the defaults");
        check(!parse_notes("0", nullptr, nullptr).on, "notes: 0 turns notes off");
        const NoteConfig c = parse_notes("2:10", "\\nHint: ", "");
        check(c.on && c.max_notes == 2 && c.wait == 10 && c.prefix == "\nHint: " && c.suffix.empty(),
              "notes: MAX:WAIT and the frame are read, \\n becomes a newline");
        for (const char* bad : {"3", "0:5", "a:b", "3:-1", "3:", ":4", "99:4", "3:5000"})
            check(throws([&] { (void) parse_notes(bad, nullptr, nullptr); }), "notes: a setting it cannot read is refused");
        check(throws([&] { (void) parse_notes(nullptr, "<|im_end|>", nullptr); }), "notes: a prefix with a special token is refused");
        check(throws([&] { (void) parse_notes(nullptr, nullptr, "</think>"); }), "notes: a suffix that closes the thinking is refused");
    }
    const NoteConfig cfg = parse_notes("3:64", nullptr, nullptr);
    const NoteTokens tok = toy_note_tokens();
    const auto fire = [](size_t r) { return std::vector<Fire>{Fire{r, 0.95f, 0.5f}}; };

    // the constructor's refusals
    check(throws([&] { NoteInjector(cfg, tok, {NoteText{0, "x", {}, 0}}); }), "notes: a note without ids is refused");
    check(throws([&] { NoteInjector(cfg, tok, {NoteText{0, "x", {10, 2}, 1}}); }), "notes: a note that closes the thinking is refused");
    check(throws([&] { NoteInjector(cfg, tok, {NoteText{0, "x", {10}, 0}, NoteText{0, "y", {11}, 0}}); }),
          "notes: two notes for one record are refused");
    NoteConfig zero = cfg;
    zero.max_notes = 0;
    check(throws([&] { NoteInjector(zero, tok, toy_notes()); }), "notes: max_notes 0 is refused");

    // a fire, then the next sentence end, then the note as forced picks
    {
        std::vector<std::string> lines;
        NoteInjector n(cfg, tok, toy_notes(), [&](const std::string& s) { lines.push_back(s); });
        n.seed({5, 1}, 0);
        check(n.thinking_open() && n.forced() == -1, "notes: the prompt opened the thinking, nothing is forced");
        n.on_fires(fire(0));
        check(n.pending() && !n.writing(), "notes: a fire makes the note pending");
        n.on_picked(20);
        n.on_fires(fire(1));
        check(n.pending() && n.forced() == -1, "notes: no sentence end yet, the note waits, a second fire is ignored");
        n.on_picked(3);
        check(n.writing() && n.forced() == 10 && !n.pending(), "notes: after the sentence end the note is forced");
        n.on_fires(fire(1));
        check(!n.pending(), "notes: no fire counts while a note is written");
        for (int32_t t : {10, 11, 12}) n.on_picked(t);
        check(n.forced() == 13, "notes: the note goes on token by token");
        n.on_picked(13);
        check(!n.writing() && n.written() == 1 && n.step() == 6, "notes: the note is written, steps count its tokens");
        n.on_fires(fire(0));
        check(!n.pending(), "notes: a record writes its note once in an answer");
        n.on_fires(fire(1));
        check(n.pending(), "notes: another record can still fire");
        const auto& e = n.events();
        check(e.size() == 4 && e[0].kind == NoteEvent::Fired && e[0].step == 0 && e[1].kind == NoteEvent::Started &&
                  e[1].step == 2 && e[2].kind == NoteEvent::Written && e[2].step == 5 && e[3].record == 1,
              "notes: fired at step 0, started at step 2, written at step 5");
        check(!lines.empty() && lines[1].find("check the units") != std::string::npos, "notes: the log names the note");
    }
    // a wrong pick while a note is due is a bug in the engine
    {
        NoteInjector n(cfg, tok, toy_notes());
        n.seed({1}, 0);
        n.on_fires(fire(0));
        n.on_picked(3);
        check(throws([&] { n.on_picked(20); }), "notes: another token where a note token was due throws");
    }
    // no sentence end: the note goes in after WAIT tokens
    {
        NoteConfig w = cfg;
        w.wait = 2;
        NoteInjector n(w, tok, toy_notes());
        n.seed({1}, 0);
        n.on_fires(fire(0));
        n.on_picked(20);
        check(!n.writing(), "notes: one token of a two-token wait");
        n.on_picked(20);
        check(n.writing() && n.events().back().why == "no sentence end in the wait", "notes: the wait ran out, the note goes in");
    }
    // wait 0: the note takes the place of the token the record fired on
    {
        NoteConfig now = cfg;
        now.wait = 0;
        NoteInjector n(now, tok, toy_notes());
        n.seed({1}, 0);
        n.on_fires(fire(0));
        check(n.writing() && n.forced() == 10 && !n.pending() && n.events().back().why == "at once",
              "notes: wait 0 starts the note at the step it fired");
        for (int32_t t : {10, 11, 12, 13}) n.on_picked(t);
        check(!n.writing() && n.step() == 4 && n.written() == 1, "notes: wait 0, the note's four tokens are steps 0 to 3");
    }
    // the thinking closes before the sentence end: the note is dropped
    {
        NoteInjector n(cfg, tok, toy_notes());
        n.seed({1}, 0);
        n.on_fires(fire(0));
        n.on_picked(2);
        check(!n.pending() && !n.writing() && n.events().back().kind == NoteEvent::Dropped && !n.thinking_open(),
              "notes: </think> before a sentence end drops the note");
        n.on_fires(fire(1));
        check(!n.pending(), "notes: no note after the thinking closed");
        n.on_picked(1);
        n.on_fires(fire(0));
        check(n.pending(), "notes: a dropped note was not used; it can fire when the thinking opens again");
    }
    // closed thinking, notes off, max_notes
    {
        NoteInjector n(cfg, tok, toy_notes());
        n.seed({5, 1, 20, 2}, 0);
        n.on_fires(fire(0));
        check(!n.thinking_open() && !n.pending(), "notes: the prompt closed the thinking, no note");
        NoteInjector m(cfg, tok, toy_notes());
        m.seed({}, 0);
        m.on_fires(fire(0));
        check(!m.pending(), "notes: no <think> anywhere: the thinking counts as closed");
        NoteConfig off = cfg;
        off.on = false;
        NoteInjector o(off, tok, toy_notes());
        o.seed({1}, 0);
        o.on_fires(fire(0));
        check(!o.pending(), "notes: notes off, a fire does nothing");
        NoteConfig one = cfg;
        one.max_notes = 1;
        NoteInjector p(one, tok, toy_notes());
        p.seed({1}, 0);
        p.on_fires(fire(0));
        for (int32_t t : {3, 10, 11, 12, 13}) p.on_picked(t);
        p.on_fires(fire(1));
        check(p.written() == 1 && !p.pending(), "notes: max_notes caps the notes in one answer");
    }
    // a resumed run
    {
        NoteInjector n(cfg, tok, toy_notes());
        n.seed({1, 20, 3, 10, 11, 12, 13, 20}, 5);
        check(n.written() == 1 && n.step() == 5 && n.events()[0].kind == NoteEvent::Seeded, "notes: a whole note in the resumed ids is counted");
        n.on_fires(fire(0));
        check(!n.pending(), "notes: and its record does not write it again");
        NoteInjector m(cfg, tok, toy_notes());
        m.seed({1, 20, 3, 10, 11}, 2);
        check(m.writing() && m.forced() == 12, "notes: resumed inside a note, the rest of it is forced");
        m.on_picked(12);
        m.on_picked(13);
        check(!m.writing() && m.written() == 1, "notes: and then it is written");
        NoteInjector k(cfg, tok, toy_notes());
        k.seed({1, 20, 3, 10}, 2);
        check(!k.writing() && k.written() == 0, "notes: the prefix alone is not inside a note (both notes share it)");
        NoteInjector z(cfg, tok, {NoteText{0, "x", {11, 12, 13}, 0}});
        z.seed({1, 11, 12}, 2);
        check(!z.writing(), "notes: without a prefix a resumed run never continues a note");
    }
}

void test_hook_notes() {
    std::mt19937 rng(11);
    const int n_embd = 64, n_vocab = 32;
    const Header h{99, (uint32_t) n_embd, (uint32_t) n_vocab};
    std::map<std::string, std::string> env;
    const auto get = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    const std::string run = temp_path("notes.jssa"), log = temp_path("notes.jsonl");
    const auto row = random_row(rng, n_embd);
    Record rec;
    rec.action = kActNote;
    rec.bad_token = -1;
    rec.note = "check the units";
    rec.keys.push_back(quantize(row.data(), n_embd, kOutputLayer));
    save(run, Fingerprints{h, {rec}});
    env["STRATA_JASOSA_RUN"] = run;
    env["STRATA_JASOSA_LOG"] = log;
    env["STRATA_JASOSA_NOTES"] = "0";
    check(!Hook::make(settings_from_env(get), h)->wants_notes(), "hook notes: STRATA_JASOSA_NOTES=0 wants no injector");
    env.erase("STRATA_JASOSA_NOTES");
    auto hook = Hook::make(settings_from_env(get), h);
    const EngineGives out_only{{kOutputLayer}, false};
    check(hook->wants_notes() && throws([&] { hook->require(out_only); }), "hook notes: a note record needs the injector");
    check(hook->forced() == -1, "hook notes: nothing is forced before the injector");
    hook->attach_notes(toy_note_tokens(), {NoteText{0, rec.note, {10, 11, 12}, 1}}, [](const std::string&) {});
    check(!throws([&] { hook->require(out_only); }), "hook notes: with the injector it passes");
    hook->set_log([](int32_t t) { return std::to_string(t); }, 0);
    hook->seed_notes({1}, 0);

    std::vector<float> logits((size_t) n_vocab, 0.f);
    logits[20] = 1.f;
    const auto plain = logits;
    hook->before_pick(0, row.data(), n_embd, logits.data(), n_vocab);
    check(logits == plain && hook->spy()->last_fires().size() == 1 && hook->notes()->pending(),
          "hook notes: the note record fires, leaves the logits alone and the note is pending");
    hook->on_picked(0, 3);
    check(hook->forced() == 10, "hook notes: after the sentence end the hook forces the note");
    int64_t pos = 1;
    while (hook->forced() >= 0) {
        std::vector<float> l = plain;
        hook->before_pick(pos, row.data(), n_embd, l.data(), n_vocab);
        check(hook->spy()->last_fires().empty() || hook->notes()->writing(), "hook notes: the spy is quiet while the note is written");
        hook->on_picked(pos, hook->forced());
        ++pos;
    }
    check(pos == 4 && hook->notes()->written() == 1, "hook notes: three forced picks");
    std::vector<float> l = plain;
    hook->before_pick(pos, row.data(), n_embd, l.data(), n_vocab);
    hook->on_picked(pos, 20);
    check(!hook->notes()->pending() && hook->forced() == -1, "hook notes: the record fires again but its note is used");
    hook->finish();

    std::ifstream in(log);
    std::vector<std::string> lines;
    for (std::string s; std::getline(in, s);) lines.push_back(s);
    check(lines.size() == 5, "hook notes: one log line a step");
    check(lines[0].find("\"note_starts\":0") != std::string::npos && lines[0].find("\"forced\"") == std::string::npos,
          "hook notes: the sentence-end step says a note starts");
    check(lines[1].find("\"forced\":\"note\"") != std::string::npos && lines[3].find("\"forced\":\"note\"") != std::string::npos &&
              lines[4].find("\"forced\"") == std::string::npos,
          "hook notes: the note's steps are marked forced");
    check(parse_step_line(lines[2]).forced && !parse_step_line(lines[4]).forced, "hook notes: the parser reads the mark");
    // wait 0 through the hook: the note's first token is forced at the very step the record fires on
    env["STRATA_JASOSA_NOTES"] = "3:0";
    env.erase("STRATA_JASOSA_LOG");
    auto now = Hook::make(settings_from_env(get), h);
    now->attach_notes(toy_note_tokens(), {NoteText{0, rec.note, {10, 11, 12}, 1}}, [](const std::string&) {});
    now->seed_notes({1}, 0);
    std::vector<float> l0 = plain;
    now->before_pick(0, row.data(), n_embd, l0.data(), n_vocab);
    check(now->forced() == 10, "hook notes: wait 0 forces the note at the step it fired on");
    std::filesystem::remove(run);
    std::filesystem::remove(log);
}

// Fact records through the hook: the prompt's rows fire them, and the note goes in right after <think>.
void test_hook_facts() {
    std::mt19937 rng(17);
    const int n_embd = 64, n_vocab = 32;
    const Header h{99, (uint32_t) n_embd, (uint32_t) n_vocab};
    const auto subj = random_row(rng, n_embd), other = random_row(rng, n_embd), unrelated = random_row(rng, n_embd);
    Record fact;
    fact.action = kActNote;
    fact.where = kWherePrompt;
    fact.threshold = 0.9f;
    fact.note = "the subject is a toy";
    fact.keys.push_back(quantize(subj.data(), n_embd, 12));
    fact.keys.push_back(quantize(other.data(), n_embd, 12));
    Record step;   // a step note record beside it
    step.action = kActNote;
    step.note = "a step note";
    step.keys.push_back(quantize(unrelated.data(), n_embd, kOutputLayer));
    const std::string run = temp_path("facts.jssa");
    save(run, Fingerprints{h, {step, fact}});
    HookSettings hs;
    hs.run_files = {run};
    auto hook = Hook::make(hs, h);
    check(hook->facts() && hook->prompt_layers() == std::vector<int>{12}, "hook facts: the fact record's layer is tapped");
    check(hook->spy()->layers() == std::vector<uint16_t>{kOutputLayer}, "hook facts: the step spy has only the step record's layer");
    hook->attach_notes(toy_note_tokens(), {NoteText{0, step.note, {20, 21}, 1}, NoteText{1, fact.note, {10, 11, 12}, 1}},
                       [](const std::string&) {});
    check(throws([&] { hook->require(EngineGives{{kOutputLayer}, false, {}}); }),
          "hook facts: an engine with no prompt rows at the record's layer is refused");
    check(!throws([&] { hook->require(EngineGives{{kOutputLayer}, false, {12}}); }), "hook facts: with the rows it passes");

    // a prompt that names the subject: its row at layer 12 is the key plus a little noise
    hook->seed_notes({5}, 0);   // the thinking is closed: the model writes <think> itself
    hook->begin_prompt();
    std::vector<float> near = subj;
    for (float& x : near) x += 0.05f * std::normal_distribution<float>(0.f, 1.f)(rng);
    hook->on_prompt_row(12, 0, unrelated.data(), n_embd);
    hook->on_prompt_row(12, 1, near.data(), n_embd);
    hook->end_prompt(0);
    check(hook->facts()->rows() == 2 && hook->facts()->best_pos(1) == 1, "hook facts: the best row is the subject's");
    check(hook->facts()->fires().size() == 1 && hook->notes()->armed() == 1, "hook facts: the record fires and its note is armed");
    std::vector<float> logits((size_t) n_vocab, 0.f);
    const std::vector<float> far = random_row(rng, n_embd);
    hook->before_pick(0, far.data(), n_embd, logits.data(), n_vocab);
    check(hook->forced() == -1, "hook facts: nothing is forced while the thinking is closed");
    hook->on_picked(0, 1);   // <think>
    hook->before_pick(1, far.data(), n_embd, logits.data(), n_vocab);
    check(hook->forced() == 10, "hook facts: the fact's note starts right after <think>");
    int64_t pos = 1;
    while (hook->forced() >= 0) {
        const int32_t t = hook->forced();
        hook->on_picked(pos, t);
        ++pos;
        hook->before_pick(pos, far.data(), n_embd, logits.data(), n_vocab);
    }
    check(pos == 4 && hook->notes()->written() == 1 && hook->notes()->armed() == 0, "hook facts: the note is written once");
    hook->on_picked(pos, 7);

    // the serve lines name the fact record's score
    const auto lines = serve_result_lines(*hook, hs, 0, 5);
    bool fact_line = false, score_line = false;
    for (const std::string& l : lines) {
        if (l == "JFACT 2 0") fact_line = true;
        if (l.rfind("JFACTSCORE 1 0.9", 0) == 0) score_line = true;
    }
    check(fact_line && score_line, "hook facts: JFACT and JFACTSCORE lines");

    // a prompt without the subject: no fire, no note
    auto quiet = Hook::make(hs, h);
    quiet->attach_notes(toy_note_tokens(), {NoteText{0, step.note, {20, 21}, 1}, NoteText{1, fact.note, {10, 11, 12}, 1}},
                        [](const std::string&) {});
    quiet->seed_notes({1}, 0);   // the prompt opened the thinking
    quiet->begin_prompt();
    quiet->on_prompt_row(12, 0, unrelated.data(), n_embd);
    quiet->end_prompt(3);
    check(quiet->facts()->fires().empty() && quiet->notes()->armed() == 0 && quiet->prompt_missed() == 3,
          "hook facts: another prompt fires nothing, and the missed rows are kept");
    std::vector<float> l2((size_t) n_vocab, 0.f);
    quiet->before_pick(0, far.data(), n_embd, l2.data(), n_vocab);
    check(quiet->forced() == -1, "hook facts: no note for another prompt");
    // the prompt opened the thinking: the note goes in at the first step
    auto open = Hook::make(hs, h);
    open->attach_notes(toy_note_tokens(), {NoteText{0, step.note, {20, 21}, 1}, NoteText{1, fact.note, {10, 11, 12}, 1}},
                       [](const std::string&) {});
    open->seed_notes({1}, 0);
    open->begin_prompt();
    open->on_prompt_row(12, 4, other.data(), n_embd);   // the second key: another wording
    open->end_prompt(0);
    std::vector<float> l3((size_t) n_vocab, 0.f);
    open->before_pick(0, far.data(), n_embd, l3.data(), n_vocab);
    check(open->forced() == 10, "hook facts: any of the record's keys fires it, and the note goes in at step 0");
    std::filesystem::remove(run);
}

// capture= and layers=: the prompt's rows as a trace.
void test_capture() {
    std::mt19937 rng(19);
    const int n_embd = 32;
    const Header h{77, (uint32_t) n_embd, 50};
    const ServeJasosa sj = parse_serve_line("JASOSA capture=/tmp/c.jstr layers=12,20");
    check(sj.settings.capture_file == "/tmp/c.jstr" && sj.settings.capture_layers == std::vector<int>{12, 20},
          "capture: the line is read");
    check(throws([] { (void) parse_serve_line("JASOSA capture=/tmp/c.jstr"); }), "capture: capture= without layers= is refused");
    check(throws([] { (void) parse_serve_line("JASOSA layers=3 trace=/tmp/t.jstr"); }), "capture: layers= without capture= is refused");
    check(throws([] { (void) parse_serve_line("JASOSA capture=/tmp/c.jstr layers=3,3"); }), "capture: a layer twice is refused");
    check(throws([] { (void) parse_serve_line("JASOSA capture=/tmp/c.jstr layers=out"); }), "capture: the output row is refused");
    HookSettings hs = sj.settings;
    hs.capture_file = temp_path("capture.jstr");
    auto hook = Hook::make(hs, h);
    check(hook && hook->prompt_layers() == std::vector<int>{12, 20}, "capture: its layers are tapped");
    check(throws([&] { hook->require(EngineGives{{kOutputLayer}, false, {12}}); }), "capture: an engine without layer 20 is refused");
    check(!throws([&] { hook->require(EngineGives{{kOutputLayer}, false, {12, 20}}); }), "capture: with both it passes");
    hook->capture_prompt({100, 101, 102, 103, 104});
    hook->begin_prompt();
    std::vector<std::vector<float>> r12, r20;
    for (int64_t pos = 3; pos < 5; ++pos) {   // tokens 0..2 were held from before: only 3 and 4 are read
        r12.push_back(random_row(rng, n_embd));
        r20.push_back(random_row(rng, n_embd));
    }
    for (int i = 0; i < 2; ++i) hook->on_prompt_row(12, 3 + i, r12[(size_t) i].data(), n_embd);   // a layer for the call's rows,
    for (int i = 0; i < 2; ++i) hook->on_prompt_row(20, 3 + i, r20[(size_t) i].data(), n_embd);   // then the next layer
    hook->end_prompt(0);
    hook->finish();
    const Trace t = load_trace(hs.capture_file);
    check(t.steps.size() == 2 && t.steps[0].pos == 3 && t.steps[1].pos == 4, "capture: a step per new prompt token, by position");
    check(t.steps[0].picked == 103 && t.steps[1].picked == 104, "capture: each step holds the prompt's token");
    check(t.steps[1].keys.size() == 2 && t.steps[1].keys[0].layer == 12 && t.steps[1].keys[1].layer == 20,
          "capture: a key per layer");
    check(cosine(t.steps[1].keys[1], r20[1].data(), n_embd) > 0.999f, "capture: the key is the row");
    const auto lines = serve_result_lines(*hook, hs, 0, 0);
    check(std::find(lines.begin(), lines.end(), "JCAPTURE 2 3 " + hs.capture_file) != lines.end(), "capture: the JCAPTURE line");
    std::filesystem::remove(hs.capture_file);
}

// plan_fact: the layer that tells the wordings from the quiet names, and the record made from it.
void test_plan_fact() {
    std::mt19937 rng(23);
    const int n = 64;
    const auto noisy = [&](const std::vector<float>& base, float amount) {
        std::vector<float> v = base;
        std::normal_distribution<float> d(0.f, 1.f);
        for (float& x : v) x += amount * d(rng);
        return v;
    };
    const auto subj = random_row(rng, n), near_name = random_row(rng, n);
    // layer 10: wordings close, quiet names far.  layer 20: a quiet name as close as the wordings.
    std::vector<std::vector<Key>> fire, quiet;
    for (int i = 0; i < 3; ++i) {
        const auto a = noisy(subj, 0.2f), b = noisy(subj, 0.6f);
        fire.push_back({quantize(a.data(), n, 10), quantize(b.data(), n, 20)});
    }
    for (int i = 0; i < 2; ++i) {
        const auto a = random_row(rng, n), b = noisy(subj, 0.3f);
        quiet.push_back({quantize(a.data(), n, 10), quantize(b.data(), n, 20)});
    }
    const FactPlan p = plan_fact(fire, quiet);
    check(p.layers.size() == 2 && p.layers[0].layer == 10 && p.layers[1].layer == 20, "plan_fact: both layers looked at");
    check(p.layers[0].ok && !p.layers[1].ok, "plan_fact: layer 10 tells them apart, layer 20 does not");
    check(p.ok && p.layer == 10 && p.threshold > p.layers[0].highest_quiet && p.threshold < p.layers[0].lowest_fire,
          "plan_fact: layer 10 is chosen, the threshold between");
    const Record r = fact_record(fire, p, "The subject is a test.");
    check(r.where == kWherePrompt && r.action == kActNote && r.keys.size() == 3 && r.keys[0].layer == 10,
          "plan_fact: the record holds every wording's key at the layer");
    Fingerprints f{{1, (uint32_t) n, 100}, {r}};
    check(!throws([&] { (void) encode(f); }), "plan_fact: the record is valid");
    // the record fires on a new wording and not on a quiet name (through PromptSpy)
    PromptSpy ps(f);
    const auto fresh = noisy(subj, 0.2f);
    ps.on_row(10, 0, fresh.data(), n);
    check(ps.fires().size() == 1, "plan_fact: a wording it was not made from fires it");
    ps.begin();
    std::vector<float> q;
    for (const Key& k : quiet[0])
        if (k.layer == 10) {
            q.resize((size_t) n);
            dequantize(k, q.data());
        }
    ps.on_row(10, 0, q.data(), n);
    check(ps.fires().empty(), "plan_fact: a quiet name does not");
    // nothing tells them apart: refused
    std::vector<std::vector<Key>> twin = {fire[0]};
    const FactPlan bad = plan_fact(fire, {fire[1]});
    check(!bad.ok && throws([&] { (void) fact_record(fire, bad, "x"); }), "plan_fact: a quiet name among the wordings is refused");
    const FactPlan one = plan_fact(twin, {});
    check(one.ok && one.layers[0].lowest_fire == 1.f && std::abs(one.threshold - 0.95f) < 1e-6f,
          "plan_fact: one wording and no quiet name: the threshold is a margin under 1");
    check(throws([&] { (void) plan_fact({}, quiet); }), "plan_fact: no wording is refused");
    check(throws([&] { (void) fact_record(fire, p, "caf\xc3\xa9"); }), "plan_fact: a note outside ASCII is refused");
}

// Several record files in one run: one set, file after file, each record named by its file.
void test_hook_files() {
    std::mt19937 rng(13);
    const int n_embd = 64, n_vocab = 32;
    const Header h{99, (uint32_t) n_embd, (uint32_t) n_vocab};
    std::map<std::string, std::string> env;
    const auto get = [&](const char* k) -> const char* {
        auto it = env.find(k);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    check(split_path_list("a.jssa::b.jssa:") == std::vector<std::string>{"a.jssa", "b.jssa"}, "files: the list drops empty parts");
    const std::string a = temp_path("files_a.jssa"), b = temp_path("files_b.jssa"), log = temp_path("files.jsonl");
    const auto row_a = random_row(rng, n_embd), row_b = random_row(rng, n_embd);
    Record ra;
    ra.bad_token = 4;
    ra.alt_token = 5;
    ra.keys.push_back(quantize(row_a.data(), n_embd, kOutputLayer));
    Record rb;
    rb.action = kActNote;
    rb.bad_token = -1;
    rb.note = "count again";
    rb.keys.push_back(quantize(row_b.data(), n_embd, kOutputLayer));
    save(a, Fingerprints{h, {ra, ra}});
    save(b, Fingerprints{h, {rb}});

    std::vector<RecordFrom> from;
    const Fingerprints all = load_many({a, b}, h, &from);
    check(all.records.size() == 3 && from.size() == 3 && from[2].file == b && from[2].index == 0 && from[1].index == 1,
          "files: the records of both, in order, each with its file");
    check(throws([&] { (void) load_many({a, a}, h); }), "files: one file named twice is refused");
    check(throws([&] { (void) load_many({}, h); }), "files: an empty list is refused");
    Header other = h;
    other.model_id = 1;
    save(b, Fingerprints{other, {rb}});
    check(throws([&] { (void) load_many({a, b}, h); }), "files: one file of another model refuses the set");
    save(b, Fingerprints{h, {rb}});

    env["STRATA_JASOSA_RUN"] = a + ":" + b;
    env["STRATA_JASOSA_LOG"] = log;
    auto hook = Hook::make(settings_from_env(get), h);
    check(hook->spy()->records() == 3 && hook->wants_notes(), "files: the spy has every record, the note one too");
    check(hook->record_name(2) == "files_b.jssa #0" || hook->record_name(2).find("files_b.jssa #0") != std::string::npos,
          "files: a record is named by its file and its number there");
    std::vector<std::string> said;
    hook->attach_notes(toy_note_tokens(), {NoteText{2, rb.note, {10, 14, 15}, 1}}, [&](const std::string& s) { said.push_back(s); });
    hook->set_log([](int32_t t) { return std::to_string(t); }, 0);
    hook->seed_notes({1}, 0);
    std::vector<float> logits((size_t) n_vocab, 0.f);
    logits[20] = 1.f;
    hook->before_pick(0, row_b.data(), n_embd, logits.data(), n_vocab);
    hook->on_picked(0, 20);
    check(!said.empty() && said[0].find("record 2 (") != std::string::npos && said[0].find("files_b.jssa #0") != std::string::npos,
          "files: stderr names the record's file");
    hook->finish();
    std::ifstream in(log);
    std::string line;
    std::getline(in, line);
    check(line.find("\"from\":\"") != std::string::npos && line.find("files_b.jssa #0") != std::string::npos,
          "files: the step log names the record's file");
    check(parse_step_line(line).n_fires == 1, "files: the parser still reads the line");
    std::filesystem::remove(a);
    std::filesystem::remove(b);
    std::filesystem::remove(log);
}

// The JASOSA line of strata-poly --serve, and the lines it prints after the answer.
void test_serve_line() {
    check(throws([] { (void) parse_serve_line("JASOSA"); }), "serve: a line with nothing asked is refused");
    check(throws([] { (void) parse_serve_line("JASOSAX run=a"); }), "serve: another command is refused");
    check(throws([] { (void) parse_serve_line("JASOSA run="); }), "serve: an empty value is refused");
    check(throws([] { (void) parse_serve_line("JASOSA color=red"); }), "serve: an unknown key is refused");
    check(throws([] { (void) parse_serve_line("JASOSA run=a.jssa run=a.jssa"); }), "serve: one file twice is refused");
    check(throws([] { (void) parse_serve_line("JASOSA run=a.jssa notes=x"); }), "serve: notes it cannot read are refused");
    check(throws([] { (void) parse_serve_line("JASOSA notes=3:0"); }), "serve: notes alone ask for nothing");
    const ServeJasosa r = parse_serve_line("JASOSA run=a.jssa  run=b.jssa notes=2:0 trace=t.jstr log=l.jsonl\r");
    check(r.settings.run_files == std::vector<std::string>{"a.jssa", "b.jssa"} && r.settings.trace_file == "t.jstr" &&
              r.settings.log_file == "l.jsonl" && r.settings.notes.max_notes == 2 && r.settings.notes.wait == 0,
          "serve: every key is read");
    check(parse_serve_line("JASOSA trace=t.jstr").settings.notes.wait == NoteConfig{}.wait, "serve: notes keep their default");
    check(parse_serve_line("JASOSA trace=t.jstr follow=5,0,17").follow == std::vector<int32_t>{5, 0, 17}, "serve: follow= is read");
    check(throws([] { (void) parse_serve_line("JASOSA trace=t.jstr follow=5,,7"); }), "serve: an empty id in follow= is refused");
    check(throws([] { (void) parse_serve_line("JASOSA trace=t.jstr follow=-1"); }), "serve: an id below 0 is refused");
    check(throws([] { (void) parse_serve_line("JASOSA follow=5"); }), "serve: follow= alone asks for nothing");
    check(throws([] { (void) parse_serve_line("JASOSA run=a.jssa trace=t.jstr follow=5"); }), "serve: follow= with run= is refused");

    std::mt19937 rng(17);
    const int n_embd = 64, n_vocab = 32;
    const Header h{99, (uint32_t) n_embd, (uint32_t) n_vocab};
    const std::string a = temp_path("serve_a.jssa"), b = temp_path("serve_b.jssa"), tr = temp_path("serve.jstr");
    const auto row = random_row(rng, n_embd);
    Record pen;
    pen.bad_token = 4;
    pen.alt_token = 5;
    pen.keys.push_back(quantize(random_row(rng, n_embd).data(), n_embd, kOutputLayer));
    Record note;
    note.action = kActNote;
    note.bad_token = -1;
    note.note = "count again";
    note.keys.push_back(quantize(row.data(), n_embd, kOutputLayer));
    save(a, Fingerprints{h, {pen}});
    save(b, Fingerprints{h, {note}});
    const ServeJasosa req = parse_serve_line("JASOSA run=" + a + " run=" + b + " notes=3:0 trace=" + tr);
    auto hook = Hook::make(req.settings, h);
    check(serve_ok_line(*hook, req.settings) == "JASOSA ok records=2 notes=on trace=yes", "serve: the ok line");
    hook->attach_notes(toy_note_tokens(), {NoteText{1, note.note, {10, 14, 15}, 1}}, [](const std::string&) {});
    hook->seed_notes({1}, 0);
    std::vector<float> logits((size_t) n_vocab, 0.f);
    logits[20] = 1.f;
    int64_t pos = 0;
    hook->before_pick(pos, random_row(rng, n_embd).data(), n_embd, logits.data(), n_vocab);
    hook->on_picked(pos++, 20);
    hook->before_pick(pos, row.data(), n_embd, logits.data(), n_vocab);   // the note record fires: wait 0, in at step 1
    while (hook->forced() >= 0) {
        const int32_t t = hook->forced();
        hook->on_picked(pos++, t);
        if (hook->forced() < 0) break;
        hook->before_pick(pos, row.data(), n_embd, logits.data(), n_vocab);
    }
    hook->finish();
    const std::vector<std::string> lines = serve_result_lines(*hook, req.settings, 1, 5);
    check(lines.size() == 3 && lines[0] == "JNOTE 1 0 " + b && lines[1] == "JSPY 1 5" && lines[2].rfind("JTRACE ", 0) == 0 &&
              lines[2].find(" " + tr) != std::string::npos,
          "serve: JNOTE names the step, the record's number in its file and the file; then JSPY and JTRACE");
    std::filesystem::remove(a);
    std::filesystem::remove(b);
    std::filesystem::remove(tr);
}

void test_loop() {
    // vocabulary of 20: 7 = </think>, 13 = <|im_end|>, 9 = "\n\n" and 12 = "." (sentence ends); the rest are not
    LoopTokens tk;
    tk.think_end = 7;
    tk.im_end = 13;
    tk.boundary.assign(20, 0);
    tk.boundary[9] = tk.boundary[12] = 1;
    LoopConfig cfg;
    cfg.n = 4;
    cfg.copies = 4;
    std::vector<std::string> lines;
    const auto log = [&](const std::string& s) { lines.push_back(s); };
    const auto feed = [](LoopGuard& g, int64_t& pos, const std::vector<int32_t>& ts) {
        for (int32_t t : ts) g.on_picked(pos++, t);
    };
    const auto flat = []() { return std::vector<float>(20, 0.f); };
    const auto rounds = [&](LoopGuard& g, int64_t& pos, int r) {   // r rounds of an 8-token loop (period 8)
        for (int i = 0; i < r; ++i) feed(g, pos, {1, 2, 3, 4, 9, 11, 6, 8});
    };

    {   // 3 copies of a 4-token span do not arm it, the 4th does
        LoopGuard g(cfg, tk, log);
        int64_t pos = 100;
        feed(g, pos, {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4});
        check(!g.armed() && lines.empty(), "loop: 3 copies do not arm the guard");
        feed(g, pos, {1, 2, 3, 4});
        check(g.armed() && lines.size() == 1 && lines[0].find("armed") != std::string::npos, "loop: the 4th copy arms it and says so");
    }
    {   // overlapping copies do not count: a run of one token
        LoopGuard g(cfg, tk, log);
        int64_t pos = 0;
        feed(g, pos, {5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5});   // 11 tokens: only 2 non-overlapping copies of 5,5,5,5
        check(!g.armed(), "loop: copies that overlap are not counted");
    }
    {   // not armed: it leaves every logit alone, <|im_end|> included
        LoopGuard g(cfg, tk, log);
        int64_t pos = 0;
        feed(g, pos, {1, 2, 3, 9});
        std::vector<float> l = flat();
        l[13] = 9.f;
        l[7] = 1.f;
        const auto before = l;
        g.on_logits(pos, l.data(), 20);
        check(l == before && g.blocks() == 0, "loop: not armed, nothing changes");
    }
    {   // </think> is raised only at a sentence end, to top + 1.0 from the real logits
        lines.clear();
        LoopGuard g(cfg, tk, log);
        int64_t pos = 0;
        rounds(g, pos, 3);
        feed(g, pos, {1, 2, 3, 4});   // armed; the last token 4 is no sentence end
        check(g.armed(), "loop: armed");
        std::vector<float> l = flat();
        for (int i = 0; i < 20; ++i) l[(size_t) i] = (float) i * 0.1f;   // the top is token 19 at 1.9
        l[7] = 1.65f;                                                      // </think> is the 4th likeliest
        const auto before = l;
        g.on_logits(pos, l.data(), 20);
        check(l == before && g.raises() == 0, "loop: no raise mid-sentence");
        g.on_picked(pos++, 9);   // a sentence end
        g.on_logits(pos, l.data(), 20);
        check(std::fabs(l[7] - 2.9f) < 1e-5f && g.raises() == 1, "loop: </think> in the top 8 goes to top + 1.0 at a sentence end");
        check(lines.back().find("raised </think>") != std::string::npos, "loop: the raise is logged");
        for (int i = 0; i < 5; ++i) {   // the safety stop: 3 raises in all
            std::vector<float> m = before;
            g.on_logits(pos, m.data(), 20);
        }
        check(g.raises() == 3, "loop: at most 3 raises");
        g.on_picked(pos++, 7);
        check(g.off(), "loop: off once </think> is picked");
        std::vector<float> l2 = flat();
        l2[3] = 5.f;
        l2[13] = 9.f;
        const auto b2 = l2;
        g.on_logits(pos, l2.data(), 20);
        check(l2 == b2, "loop: nothing after </think>");
    }
    {   // no lowering by default: </think> out of reach before 2 periods change nothing
        lines.clear();
        LoopGuard g(cfg, tk, log);
        int64_t pos = 0;
        rounds(g, pos, 4);   // armed at step 28 (period 8): the fallback is not before step 44
        feed(g, pos, {1, 2, 3, 4, 9});   // len 37, a sentence end, the earlier copies went on with 11
        check(g.armed(), "loop: armed by the copies of 1,2,3,4,9,11,6,8");
        std::vector<float> l = flat();
        l[11] = 8.f;
        l[7] = -50.f;   // </think> far out of the top 8
        l[13] = -60.f;  // and <|im_end|> below it
        const auto before = l;
        g.on_logits(pos, l.data(), 20);
        check(l == before && g.lowers() == 0, "loop: </think> out of reach: nothing is lowered by default");
        // 2 periods after arming (step 44) and still no chance: the fallback lowers the continuing token, once
        feed(g, pos, {11, 6, 8, 1, 2, 3, 4, 9});   // len 45
        std::vector<float> l2 = l;
        g.on_logits(pos, l2.data(), 20);
        check(g.lowers() == 1 && std::fabs(l2[11] - (8.f - 10.f)) < 1e-5f && l2[7] == -50.f,
              "loop: the fallback lowers only the continuing token, by 10, after 2 periods");
        check(lines.back().find("fallback") != std::string::npos, "loop: the fallback is logged");
        feed(g, pos, {11, 6, 8, 1, 2, 3, 4, 9});   // len 53: only 1 period since the last fallback
        std::vector<float> l3 = l;
        g.on_logits(pos, l3.data(), 20);
        check(l3 == l && g.lowers() == 1, "loop: after a fallback it waits 2 periods again");
        for (int r = 0; r < 4; ++r) {   // the next ones, until the cap
            feed(g, pos, {11, 6, 8, 1, 2, 3, 4, 9, 11, 6, 8, 1, 2, 3, 4, 9});
            std::vector<float> m = l;
            g.on_logits(pos, m.data(), 20);
        }
        check(g.lowers() == 3, "loop: the fallback lowers at most 3 times");
    }
    {   // <|im_end|> is kept below </think> while armed and the thinking is open, at any step
        lines.clear();
        LoopGuard g(cfg, tk, log);
        int64_t pos = 0;
        rounds(g, pos, 4);   // armed; the last token 8 is no sentence end
        std::vector<float> l = flat();
        l[13] = 20.f;   // <|im_end|> the top
        l[7] = 12.f;
        l[3] = 15.f;
        g.on_logits(pos, l.data(), 20);
        check(l[13] < l[7] && std::fabs(l[13] - 11.f) < 1e-5f && l[7] == 12.f && l[3] == 15.f && g.blocks() == 1,
              "loop: <|im_end|> goes below </think>, nothing else changes");
        check(lines.back().find("<|im_end|>") != std::string::npos, "loop: the block is logged");
        std::vector<float> m = flat();
        m[13] = 3.f;
        m[7] = 12.f;
        const auto mb = m;
        g.on_logits(pos, m.data(), 20);
        check(m == mb && g.blocks() == 1, "loop: <|im_end|> already below </think>: untouched, not logged");
    }
    {   // a rewind forgets what was picked from there on
        LoopGuard g(cfg, tk, log);
        int64_t pos = 100;
        feed(g, pos, {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4});
        check(g.armed(), "loop: armed before the rewind");
        g.on_rewind(112);
        check(!g.armed(), "loop: a rewind to before the 4th copy disarms it");
    }
    // the switch
    check(!parse_loop(nullptr) && !parse_loop(""), "loop: unset is off");
    const auto p = parse_loop("24:4");
    check(p && p->n == 24 && p->copies == 4 && p->max_raises == 3 && p->max_lowers == 3, "loop: 24:4 is read");
    for (const char* bad : {"24", "x:4", "24:", "1:4", "24:1", "24:4x", ":"})
        check(throws([&] { (void) parse_loop(bad); }), "loop: a switch it cannot read is refused");
    const Header h{model_id("qwen35moe", 40, 32, 20, 1), 32, 20};
    std::map<std::string, std::string> env;
    const auto get = [&](const char* k) -> const char* { return env.count(k) ? env[k].c_str() : nullptr; };
    check(!settings_from_env(get).on() && Hook::make(settings_from_env(get), h) == nullptr, "loop: no variable, no hook");
    env["STRATA_JASOSA_LOOP"] = "4:4";
    check(settings_from_env(get).on(), "loop: the switch alone turns the hook on");
    auto hook = Hook::make(settings_from_env(get), h);
    check(hook && throws([&] { hook->require(EngineGives{{kOutputLayer}, false}); }), "loop: a hook that needs the vocabulary says so");
    hook->attach_loop(tk, log);
    hook->require(EngineGives{{kOutputLayer}, false});
    check(hook->loop() != nullptr, "loop: attached");
}

void test_resume() {
    check(parse_resume_ids("5,6,7,8\n", 2) == std::vector<int32_t>({5, 6}), "resume: the first K ids");
    check(parse_resume_ids("5,6,7,8", 4).size() == 4 && parse_resume_ids("5,6,7,8", 0).empty(), "resume: K = all, K = 0");
    check(throws([&] { (void) parse_resume_ids("5,6,7,8", 5); }), "resume: K above the number of ids is refused");
    check(throws([&] { (void) parse_resume_ids("5,6,7,8", -1); }), "resume: K below 0 is refused");
    check(throws([&] { (void) parse_resume_ids("5,x,7", 1); }) && throws([&] { (void) parse_resume_ids("5,,7", 1); }),
          "resume: an id it cannot read is refused");
    check(throws([&] { (void) parse_resume_ids("", 0); }), "resume: an empty line is refused");
    check(throws([&] { (void) load_resume_ids("/nonexistent/ids", 0); }), "resume: a missing file is refused");
    const std::string path = (std::filesystem::temp_directory_path() / "jasosa_resume_test.ids").string();
    { std::ofstream(path) << "1,2,3\n9,9,9\n"; }
    check(load_resume_ids(path, 3) == std::vector<int32_t>({1, 2, 3}), "resume: only the first line is read");
    std::filesystem::remove(path);
    // the loop guard knows the resumed ids: resuming inside a loop arms it like the full run
    LoopTokens tk;
    tk.think_end = 7;
    tk.boundary.assign(20, 0);
    LoopConfig cfg;
    cfg.n = 4;
    cfg.copies = 4;
    std::vector<std::string> lines;
    LoopGuard full(cfg, tk, [&](const std::string& s) { lines.push_back(s); });
    LoopGuard res(cfg, tk, [&](const std::string& s) { lines.push_back(s); });
    std::vector<int32_t> loop;
    for (int i = 0; i < 4; ++i) loop.insert(loop.end(), {1, 2, 3, 4});
    for (size_t i = 0; i < loop.size(); ++i) full.on_picked(50 + (int64_t) i, loop[i]);
    res.seed(std::vector<int32_t>(loop.begin(), loop.begin() + 12), 50);
    check(!res.armed(), "resume: 3 copies seeded do not arm it");
    for (size_t i = 12; i < loop.size(); ++i) res.on_picked(50 + (int64_t) i, loop[i]);
    check(full.armed() && res.armed(), "resume: a seeded guard arms like the full run");
}

void test_answer_stop() {
    AnswerTokens at;
    at.think_end = 7;
    at.im_end = 13;
    at.blank_line.assign(20, 0);
    at.blank.assign(20, 0);
    at.blank_line[9] = 1;   // "\n\n"
    at.blank[9] = at.blank[10] = 1;   // 10: a space
    {
        AnswerStop s(at);
        check(!s.feed(1) && !s.feed(9) && !s.feed(2), "answer stop: nothing in the thinking ends it, a blank line there included");
        check(!s.feed(7) && !s.feed(9) && !s.feed(10), "answer stop: </think> and the blanks after it do not start the answer");
        check(!s.feed(3) && !s.feed(4), "answer stop: the answer's words");
        check(s.feed(9) && s.done(), "answer stop: the next blank line ends it");
        check(s.feed(5), "answer stop: and it stays ended");
    }
    {
        AnswerStop s(at);
        s.feed(7);
        s.feed(3);
        check(s.feed(13), "answer stop: <|im_end|> ends it");
    }
    {
        AnswerStop s(at);
        s.feed(7);
        check(s.feed(13) && s.done(), "answer stop: <|im_end|> right after </think> ends it too");
        AnswerStop closed(at, false);   // --no-think: the prompt closed the thinking
        check(!closed.feed(3) && closed.feed(9), "answer stop: without thinking the answer starts at once");
    }
    {   // a resumed run feeds the earlier tokens
        AnswerStop s(at);
        for (int32_t t : {1, 2, 7, 3}) s.feed(t);
        check(s.feed(9), "answer stop: tokens fed from a resumed run count");
    }
}

void test_find() {
    Trace t;
    const auto step = [&](int32_t picked, std::vector<Candidate> top) {
        Step s;
        s.picked = picked;
        s.top = std::move(top);
        t.steps.push_back(s);
    };
    step(5, {{5, 10.f}, {6, 9.5f}});            // 0: gap 0.5
    step(7, {{7, 20.f}, {8, 10.f}});            // 1: gap 10, too big
    step(5, {{5, 10.f}, {9, 8.5f}, {6, 8.f}});  // 2: gap 1.5, the alternative is 9
    step(4, {{4, 3.f}});                         // 3: no alternative
    step(5, {{6, 10.f}, {5, 9.9f}});            // 4: picked is the second kept token: gap -0.1
    step(99, {{99, 5.f}, {1, 4.9f}});           // 5: </think> (id 99): the thinking ends here
    step(5, {{5, 10.f}, {6, 9.9f}});            // 6: after it
    auto c = find_candidates(t, 2.f, 99, 40);
    check(c.size() == 3 && c[0].step == 4 && c[0].alt == 6 && c[1].step == 0 && c[1].alt == 6 && c[2].step == 2 && c[2].alt == 9,
          "find: close calls before </think>, the smallest gap first, the likeliest other token");
    check(std::fabs(c[2].gap - 1.5f) < 1e-5f && std::fabs(c[0].gap + 0.1f) < 1e-5f, "find: the gap is picked minus alternative");
    c = find_candidates(t, 2.f, 99, 2);
    check(c.size() == 2 && c[1].step == 0, "find: capped at max_steps");
    check(find_candidates(t, 2.f, 99, 40, 1, 3).size() == 1 && find_candidates(t, 2.f, 99, 40, 1, 3)[0].step == 2, "find: --from and --to");
    {
        // tokens 5 and 6 are plain (white space, punctuation), 9 is a word: step 0 (5/6) and step 4 (6/5) go, step 2 (5/9) goes with 5
        const auto skip = [](int32_t id) { return id == 5 || id == 6; };
        check(find_candidates(t, 2.f, 99, 40, 0, (size_t) -1, skip).empty(), "find: a plain picked or tried token leaves the step out");
        const auto skip9 = [](int32_t id) { return id == 9; };
        const auto k = find_candidates(t, 2.f, 99, 40, 0, (size_t) -1, skip9);
        check(k.size() == 2 && k[0].step == 4 && k[1].step == 0, "find: a skipped alternative leaves the step out, others stay");
        check(plain_token("") && plain_token(" \n\n") && plain_token(".,;") && plain_token("</>") && !plain_token(" So") && !plain_token("3")
                  && !plain_token("\xc3\xa9"),
              "find: plain_token is white space and punctuation only");
    }
    check(find_candidates(t, 0.2f, 99, 40).size() == 1 && find_candidates(t, 2.f, -1, 40).size() == 5, "find: the gap limit, and every step without a think id");
    check(answer_of("abc</think>\n\n 3 sisters. \n") == "3 sisters." && answer_of("no end of thinking").empty() && answer_of("x</think>\n\n").empty(),
          "find: the answer after </think>, trimmed");
    {
        // --trials: the picks, then "STEP ALT" lines sorted by step; bad lines refused
        const TrialPlan p = parse_trials("5,6,7,8\n3 9\n1 4\n3 2\n");
        check(p.picks.size() == 4 && p.picks[2] == 7 && p.trials.size() == 3 && p.trials[0].step == 1 &&
                  p.trials[0].alt == 4 && p.trials[1].step == 3 && p.trials[1].alt == 9 && p.trials[2].alt == 2,
              "trials: the picks, and the trials sorted by step with equal steps in file order");
        bool refused = false;
        try { parse_trials("1,2\n2 3\n"); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "trials: a step outside the picks is refused");
        refused = false;
        try { parse_trials("1,2\n0 x\n"); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "trials: a line that is not STEP ALT is refused");
        refused = false;
        try { parse_trials("1,-2\n"); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "trials: a negative pick is refused");
    }
    check(shell_quote("it's a \"test\" $x") == "'it'\\''s a \"test\" $x'", "find: shell quoting");
}

void test_judge() {
    check(throws([] { Judge("", ""); }), "judge: nothing to judge with is refused");
    check(throws([] { Judge("(", ""); }), "judge: a broken regular expression is refused");
    const Judge re("\\b42\\b", "");
    check(re("The answer is 42.").pass && !re("It is 421.").pass && !re("").pass, "judge: a regular expression");
    check(re.describe() == "/\\b42\\b/", "judge: describe the regex");
    check(!re("").pass && re("").message.find("did not close") != std::string::npos, "judge: no answer fails without running");
    const Judge cmd("", "grep -q 42");
    check(cmd("x 42 y").pass && !cmd("x 41 y").pass && !cmd("x 41 y").error, "judge: a command reads the answer on stdin");
    const Judge says("", "echo \"wrong: $(cat)\"; exit 1");
    const Verdict v = says("seven");
    check(!v.pass && !v.error && v.status == 1 && v.message == "wrong: seven", "judge: what a failing command prints is the reason");
    const Judge file("", "test \"$(cat \"$JASOSA_ANSWER\")\" = 'a b'");
    check(file("a b").pass && !file("a c").pass, "judge: the answer is also in $JASOSA_ANSWER");
    const Judge broken("", "exit 3");
    check(broken("x").error && !broken("x").pass && broken("x").status == 3, "judge: another exit status is a broken judge");
    const Judge missing("", "no_such_program_jasosa_x");
    check(missing("x").error && missing("x").status == 127, "judge: a missing program is a broken judge, not a fail");
    const Judge both("\\d", "grep -q 7");
    check(both("7").pass && !both("8").pass && !both("seven").pass, "judge: both must pass");
    check(both.describe() == "/\\d/ and `grep -q 7`", "judge: describe both");
    check(first_line("ab\ncd") == "ab" && first_line("abcdef", 3) == "abc...", "judge: first_line");
}

void test_learn_parts() {
    const auto t = parse_trial_lines("noise\nTRIAL 7 42 answer 3 12.5 42 10 11\nTRIAL 9 5 loop 0 1.0 -\nTRIAL 7 43 eos 1 2.0 43\n");
    check(t.size() == 2 && t.at(7).alt == 43 && t.at(7).ids == std::vector<int32_t>{43} && t.at(9).ids.empty() &&
              t.at(9).end == "loop",
          "learn: TRIAL lines are read by step, a later line wins, '-' is no tokens");
    check(throws([] { (void) parse_trial_lines("TRIAL x"); }) && throws([] { (void) parse_trial_lines("TRIAL 1 2 cap 2 1.0 5"); }),
          "learn: a TRIAL line it cannot read or with a wrong count throws");
    check(printed_text("a\n--- the answer as text ---\nhello\nthere\n--- end ---\nz") == std::optional<std::string>("hello\nthere") &&
              !printed_text("nothing").has_value(),
          "learn: the printed answer text");
    check(prompt_safe("a\xc3\xa9<|im_end|><think>x</think>\x01") == "a??< |im_end|>< think>x</ think> ", "learn: prompt_safe");
    check(tail_of("abcdef", 10) == "abcdef" && tail_of("one two three four", 9) == "...four" && head_of("abcdef", 3) == "abc...",
          "learn: tail_of and head_of");
    NotePromptParts parts{"Add 2 and 3.", "We need 2 plus 3, which is", " 6", " 5", "6", "expected 5", "5"};
    const std::string np = note_prompt(parts);
    check(np.find("Task:\nAdd 2 and 3.") != std::string::npos && np.find("you wrote \" 6\". Writing \" 5\"") != std::string::npos &&
              np.find("checker said about it:\nexpected 5") != std::string::npos && np.find("Reply with the sentence only.") != std::string::npos,
          "learn: the note prompt holds the task, the moment, the checker's words and the ask");
    parts.judge_message.clear();
    check(note_prompt(parts).find("checker") == std::string::npos, "learn: no checker part when the judge said nothing");

    check(clean_note("Add the units before you compare.") == "Add the units before you compare.", "learn: a plain sentence");
    check(clean_note("<think>\nhmm\n</think>\n\n  \n\"Note: Count each friend once.\"\nmore") == "Count each friend once.",
          "learn: after </think>, first line with a letter, quotes and Note: gone");
    check(clean_note("- **Check the sign of x first.**") == "Check the sign of x first.", "learn: a list mark and bold gone");
    check(clean_note("Use caf\xc3\xa9   rules <|im_end|>") == "Use caf rules", "learn: non-ASCII and special text gone, spaces folded");
    std::string longer;
    for (int i = 0; i < 120; ++i) longer += "word ";
    const std::string cut = clean_note(longer);
    check(cut.size() <= kMaxNoteBytes && cut.back() == 'd' && check_note(cut).empty(), "learn: a long reply is cut at a word");
    check(throws([] { (void) clean_note("\n\n123 ...\n"); }) && throws([] { (void) clean_note(""); }),
          "learn: a reply with no sentence throws");
}

void test_steplog() {
    check(json_escape("a\"b\\c\n\t\x01\xc3") == "a\\\"b\\\\c\\n\\t\\u0001\\u00c3", "steplog: escaping");
    LogStep s;
    s.step = 7;
    s.pos = 107;
    s.token = 12;
    s.top = {{12, 20.5f}, {13, 19.25f}};
    s.scores = {0.5f, 0.9984f};
    s.fires = {{1, 0.9984f, 0.98f}};
    s.guard = {true, true, false, 1, 0, 2};
    const auto text = [](int32_t id) { return id == 12 ? std::string("a \"q\"\n") : std::string("t") + std::to_string(id); };
    const std::string line = step_line(s, text);
    const LoggedStep r = parse_step_line(line);
    check(r.step == 7 && r.pos == 107 && r.token == 12 && r.text == "a \"q\"\n" && r.top.size() == 2 && r.top[1].token == 13 &&
              std::fabs(r.top[1].logit - 19.25f) < 1e-3f && r.n_fires == 1 && r.scores.size() == 2 && r.guard == "armed",
          "steplog: a line is read back");
    check(line.find('\n') == std::string::npos && line.find("\"guard\"") != std::string::npos, "steplog: one line, with the guard");
    LogStep none = s;
    none.guard = {};
    check(step_line(none, nullptr).find("guard") == std::string::npos && step_line(none, nullptr).find("text") == std::string::npos,
          "steplog: no guard and no text when there are none");
    check(throws([&] { (void) parse_step_line("{\"step\":1"); }) && throws([&] { (void) parse_step_line("{}"); }), "steplog: a bad line is refused");
    // diff
    const auto mk = [&](int64_t step, int32_t tok) {
        LoggedStep l;
        l.step = step;
        l.token = tok;
        l.text = "t" + std::to_string(tok);
        l.top = {{tok, 10.f}, {99, 9.f}};
        return l;
    };
    std::vector<LoggedStep> a, b;
    for (int i = 0; i < 6; ++i) a.push_back(mk(100 + i, i));
    b = a;
    check(diff_runs(a, b).find("same tokens") != std::string::npos, "diff: equal runs");
    b[3].token = 50;
    b[3].text = "t50";
    b[3].n_fires = 1;
    const std::string d = diff_runs(a, b, 2, 2);
    check(d.find("first different step: 103") != std::string::npos && d.find("t3") != std::string::npos && d.find("t50") != std::string::npos &&
              d.find("SPY") != std::string::npos && d.find("    101 |") != std::string::npos && d.find("    100 |") == std::string::npos,
          "diff: starts at the first different step, with the context and the rows asked for");
    std::vector<LoggedStep> shorter(a.begin(), a.begin() + 4);   // B stops early: the first step it lacks differs
    check(diff_runs(a, shorter).find("first different step: 104") != std::string::npos, "diff: a run that stops early differs where it stops");
}

int main() {
    test_model_id();
    test_keys();
    test_fingerprint_file();
    test_note_format();
    test_fact_format();
    test_trace();
    test_spy();
    test_spy_index();
    test_calibrate();
    test_hook();
    test_notes();
    test_hook_notes();
    test_hook_facts();
    test_capture();
    test_plan_fact();
    test_hook_files();
    test_serve_line();
    test_loop();
    test_resume();
    test_answer_stop();
    test_find();
    test_steplog();
    test_judge();
    test_learn_parts();
    std::printf("jasosa_test: %d checks passed\n", checks);
    return 0;
}
