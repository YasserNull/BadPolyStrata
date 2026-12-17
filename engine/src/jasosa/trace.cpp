// src/jasosa/trace.cpp - recording the path, the .jstr trace file, and mark().
#include "trace.hpp"

#include "io.hpp"
#include "key.hpp"
#include "spy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace strata::poly::jasosa {

TraceRecorder::TraceRecorder(const Header& h, TraceConfig c) : cfg_(std::move(c)) {
    if (h.n_embd == 0 || h.n_vocab == 0) throw std::invalid_argument("jasosa: a trace needs the model's dimensions");
    if (cfg_.layers.empty()) throw std::invalid_argument("jasosa: a trace needs at least one layer");
    if (cfg_.top_k < 0) throw std::invalid_argument("jasosa: top_k below 0");
    trace_.header = h;
}

bool TraceRecorder::wants_layer(int il) const {
    return std::find(cfg_.layers.begin(), cfg_.layers.end(), il) != cfg_.layers.end();
}

Step& TraceRecorder::at(int64_t pos) {
    auto& s = trace_.steps;
    if (!s.empty() && s.back().pos == pos) return s.back();
    if (!s.empty() && s.back().pos > pos)
        throw std::logic_error("jasosa: the trace went back to position " + std::to_string(pos) + " without on_rewind");
    s.push_back(Step{});
    s.back().pos = pos;
    return s.back();
}

void TraceRecorder::on_hidden(int il, int64_t pos, const float* h, int n_embd) {
    if (!wants_layer(il)) return;
    if ((uint32_t) n_embd != trace_.header.n_embd) throw std::invalid_argument("jasosa: a row of another width");
    Step& s = at(pos);
    Key k = quantize(h, n_embd, (uint16_t) il);
    auto same = std::find_if(s.keys.begin(), s.keys.end(), [&](const Key& x) { return x.layer == k.layer; });
    if (same != s.keys.end()) *same = std::move(k);
    else s.keys.push_back(std::move(k));
}

void TraceRecorder::on_route(int il, int64_t pos, const int32_t* experts, int k) {
    if (!cfg_.routes) return;
    Step& s = at(pos);
    for (int i = 0; i < k; ++i) {
        const Route r{(uint16_t) il, experts[i]};
        if (std::find(s.route.begin(), s.route.end(), r) == s.route.end()) s.route.push_back(r);
    }
}

void TraceRecorder::on_logits(int64_t pos, float* logits, int n_vocab) {
    Step& s = at(pos);
    s.top.clear();
    const int k = std::min(cfg_.top_k, n_vocab);
    if (k <= 0) return;
    std::vector<Candidate> all;
    all.reserve((size_t) n_vocab);
    for (int i = 0; i < n_vocab; ++i)
        if (std::isfinite(logits[i])) all.push_back({i, logits[i]});
    const auto more = [](const Candidate& a, const Candidate& b) {
        return a.logit != b.logit ? a.logit > b.logit : a.token < b.token;
    };
    const size_t kk = std::min((size_t) k, all.size());
    std::partial_sort(all.begin(), all.begin() + (ptrdiff_t) kk, all.end(), more);
    s.top.assign(all.begin(), all.begin() + (ptrdiff_t) kk);
}

void TraceRecorder::on_picked(int64_t pos, int32_t token) { at(pos).picked = token; }

void TraceRecorder::on_rewind(int64_t pos) {
    auto& s = trace_.steps;
    s.erase(std::find_if(s.begin(), s.end(), [&](const Step& x) { return x.pos >= pos; }), s.end());
}

Record mark(const Step& s, const MarkOptions& o, MarkReport* report) {
    if (s.picked < 0) throw std::invalid_argument("jasosa: the step has no picked token to mark");
    if (report) *report = MarkReport{};
    Record r;
    r.bad_token = s.picked;
    r.threshold = o.threshold;
    r.strength = o.strength;
    for (const Key& k : s.keys)
        if (o.layers.empty() || std::find(o.layers.begin(), o.layers.end(), (int) k.layer) != o.layers.end())
            r.keys.push_back(k);
    if (r.keys.empty()) throw std::invalid_argument("jasosa: the step has none of the asked layers");
    if (o.alt == MarkOptions::kAutoAlt) {
        for (const Candidate& c : s.top)
            if (c.token != s.picked) {
                r.alt_token = c.token;
                break;
            }
    } else {
        r.alt_token = o.alt;
    }
    if (o.alt >= 0 && !o.strength_set) {
        const auto find = [&](int32_t t) { return std::find_if(s.top.begin(), s.top.end(), [&](const Candidate& c) { return c.token == t; }); };
        const auto a = find(o.alt), b = find(s.picked);
        if (a == s.top.end() || b == s.top.end())
            throw std::invalid_argument("jasosa: the alternative (or the bad token) is not among the kept top tokens of "
                                        "this step; give --strength");
        const float g = SpyConfig{}.alt_gain;
        float other = -std::numeric_limits<float>::infinity();
        for (const Candidate& c : s.top)
            if (c.token != o.alt && c.token != s.picked) other = std::max(other, c.logit);
        const bool has_other = std::isfinite(other);
        // the alternative ends at alt + g*S and the bad token at bad - S
        const float need_other = has_other ? (other - a->logit + o.margin) / g : -1e30f;
        const float need_bad = (b->logit - a->logit + o.margin) / (1.f + g);
        float S = std::max(need_other, need_bad);
        const char* term = need_other >= need_bad ? "other token" : "bad token";
        bool capped = false;
        if (S < o.strength_min) { S = o.strength_min; term = "minimum"; }
        if (S > o.strength_max) { S = o.strength_max; term = "maximum"; capped = true; }
        r.strength = S;
        if (report) {
            report->automatic = true;
            report->strength = S;
            report->term = term;
            report->has_other = has_other;
            report->over_other = has_other ? a->logit + g * S - other : 0.f;
            report->over_bad = a->logit + g * S - (b->logit - S);
            report->capped = capped && (S < std::max(need_other, need_bad));
        }
    }
    if (o.with_route) r.route = s.route;
    return r;
}

namespace {

void put_key(io::Writer& w, const Key& k) {
    w.put<uint16_t>(k.layer);
    w.put<uint16_t>(0);
    w.put<float>(k.scale);
    w.put_bytes(k.q.data(), k.q.size());
}

}  // namespace

std::vector<uint8_t> encode(const Trace& t) {
    io::Writer w;
    w.put_bytes(kTraceMagic, 4);
    w.put<uint16_t>(kTraceVersion);
    w.put<uint16_t>(0);
    w.put<uint64_t>(t.header.model_id);
    w.put<uint32_t>(t.header.n_embd);
    w.put<uint32_t>(t.header.n_vocab);
    w.put<uint32_t>((uint32_t) t.steps.size());
    for (const Step& s : t.steps) {
        if (s.keys.size() > 0xFFFF || s.route.size() > 0xFFFF || s.top.size() > 0xFFFF)
            throw std::invalid_argument("jasosa: a step too large for a trace");
        w.put<int64_t>(s.pos);
        w.put<int32_t>(s.picked);
        w.put<uint16_t>((uint16_t) s.keys.size());
        w.put<uint16_t>((uint16_t) s.route.size());
        w.put<uint16_t>((uint16_t) s.top.size());
        w.put<uint16_t>(0);
        for (const Key& k : s.keys) {
            if (k.q.size() != t.header.n_embd) throw std::invalid_argument("jasosa: a trace key of another width");
            put_key(w, k);
        }
        for (const Route& r : s.route) {
            w.put<uint16_t>(r.layer);
            w.put<uint16_t>(0);
            w.put<int32_t>(r.expert);
        }
        for (const Candidate& c : s.top) {
            w.put<int32_t>(c.token);
            w.put<float>(c.logit);
        }
    }
    w.seal();
    return std::move(w.bytes);
}

Trace decode_trace(const std::vector<uint8_t>& bytes) {
    io::Reader rd(bytes, "trace file");
    rd.check_seal();
    char magic[4];
    rd.get_bytes(magic, 4);
    if (std::memcmp(magic, kTraceMagic, 4) != 0) rd.fail("is not one (no JSTR at its start)");
    const auto version = rd.get<uint16_t>();
    if (version != kTraceVersion) rd.fail("has version " + std::to_string(version) + ", this build reads 1");
    (void) rd.get<uint16_t>();
    Trace t;
    t.header.model_id = rd.get<uint64_t>();
    t.header.n_embd = rd.get<uint32_t>();
    t.header.n_vocab = rd.get<uint32_t>();
    if (t.header.n_embd == 0 || t.header.n_vocab == 0) rd.fail("has no dimensions");
    const auto n = rd.get<uint32_t>();
    for (uint32_t i = 0; i < n; ++i) {
        Step s;
        s.pos = rd.get<int64_t>();
        s.picked = rd.get<int32_t>();
        const auto nk = rd.get<uint16_t>();
        const auto nr = rd.get<uint16_t>();
        const auto nt = rd.get<uint16_t>();
        (void) rd.get<uint16_t>();
        s.keys.resize(nk);
        for (Key& k : s.keys) {
            k.layer = rd.get<uint16_t>();
            (void) rd.get<uint16_t>();
            k.scale = rd.get<float>();
            k.q.resize(t.header.n_embd);
            rd.get_bytes(k.q.data(), k.q.size());
        }
        s.route.resize(nr);
        for (Route& r : s.route) {
            r.layer = rd.get<uint16_t>();
            (void) rd.get<uint16_t>();
            r.expert = rd.get<int32_t>();
        }
        s.top.resize(nt);
        for (Candidate& c : s.top) {
            c.token = rd.get<int32_t>();
            c.logit = rd.get<float>();
        }
        if (!t.steps.empty() && s.pos <= t.steps.back().pos) rd.fail("has its steps out of order");
        t.steps.push_back(std::move(s));
    }
    if (!rd.done()) rd.fail("has bytes after its last step");
    return t;
}

void save(const std::string& path, const Trace& t) { io::write_file(path, encode(t)); }

Trace load_trace(const std::string& path) { return decode_trace(io::read_file(path)); }

}  // namespace strata::poly::jasosa
