// src/jasosa/spy.cpp - the runtime spy: its index over the records, and the penalty neurons.
#include "spy.hpp"

#include "key.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace strata::poly::jasosa {

namespace {

std::vector<float> unit(const Key& k) {
    std::vector<float> v(k.q.size());
    double n = 0.0;
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = (float) k.q[i];
        n += (double) v[i] * v[i];
    }
    if (n > 0.0)
        for (float& x : v) x = (float) (x / std::sqrt(n));
    return v;
}

float dot(const std::vector<float>& a, const float* b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += (double) a[i] * b[i];
    return (float) s;
}

void normalize(std::vector<float>& v) {
    double n = 0.0;
    for (float x : v) n += (double) x * x;
    if (n > 0.0)
        for (float& x : v) x = (float) (x / std::sqrt(n));
}

}  // namespace

Spy::Spy(Fingerprints f, SpyConfig c) : f_(std::move(f)), cfg_(c) {
    if (cfg_.probe < 1 || cfg_.max_fire < 1 || !(cfg_.alt_gain >= 0.f) || !(cfg_.min_route_overlap >= 0.f) ||
        cfg_.min_route_overlap > 1.f)
        throw std::invalid_argument("jasosa: a spy config out of range");
    for (size_t i = 0; i < f_.records.size(); ++i) {
        const Record& r = f_.records[i];
        validate(f_.header, r);
        if (r.where != kWhereStep) continue;   // a fact record is the prompt's (facts.hpp), never a step's
        groups_[r.keys[0].layer].members.push_back(i);
        for (const Key& k : r.keys) layers_.push_back(k.layer);
        if (!r.route.empty()) wants_routes_ = true;
    }
    std::sort(layers_.begin(), layers_.end());
    layers_.erase(std::unique(layers_.begin(), layers_.end()), layers_.end());
    for (auto& [layer, g] : groups_) build(g);
}

// k-means on the unit first keys, k = sqrt(n), from evenly spread records, ten rounds: deterministic, so a file
// loads to the same index every time.
void Spy::build(Group& g) {
    const size_t n = g.members.size();
    if (n <= cfg_.brute_below) return;
    std::vector<std::vector<float>> vecs;
    vecs.reserve(n);
    for (size_t m : g.members) vecs.push_back(unit(f_.records[m].keys[0]));
    const size_t k = std::max<size_t>(1, (size_t) std::lround(std::sqrt((double) n)));
    g.centroids.clear();
    for (size_t c = 0; c < k; ++c) g.centroids.push_back(vecs[c * n / k]);
    std::vector<size_t> owner(n, 0);
    const size_t dim = vecs[0].size();
    for (int round = 0; round < 10; ++round) {
        bool moved = false;
        for (size_t i = 0; i < n; ++i) {
            size_t best = 0;
            float bs = -2.f;
            for (size_t c = 0; c < k; ++c) {
                const float s = dot(g.centroids[c], vecs[i].data());
                if (s > bs) bs = s, best = c;
            }
            if (round == 0 || owner[i] != best) moved = true;
            owner[i] = best;
        }
        if (!moved) break;
        std::vector<std::vector<float>> sum(k, std::vector<float>(dim, 0.f));
        std::vector<size_t> count(k, 0);
        for (size_t i = 0; i < n; ++i) {
            ++count[owner[i]];
            for (size_t d = 0; d < dim; ++d) sum[owner[i]][d] += vecs[i][d];
        }
        for (size_t c = 0; c < k; ++c)
            if (count[c] > 0) {
                normalize(sum[c]);
                g.centroids[c] = std::move(sum[c]);
            }
    }
    g.lists.assign(k, {});
    for (size_t i = 0; i < n; ++i) g.lists[owner[i]].push_back(g.members[i]);
}

bool Spy::wants_layer(int il) const {
    return il >= 0 && il <= 0xFFFF && std::binary_search(layers_.begin(), layers_.end(), (uint16_t) il);
}

void Spy::forget() {
    seen_pos_ = -1;
    seen_.clear();
    seen_route_.clear();
}

void Spy::on_hidden(int il, int64_t pos, const float* h, int n_embd) {
    if (!wants_layer(il)) return;
    if ((uint32_t) n_embd != f_.header.n_embd) throw std::invalid_argument("jasosa: a row of another width");
    if (pos != seen_pos_) forget(), seen_pos_ = pos;
    seen_[(uint16_t) il].assign(h, h + n_embd);
}

void Spy::on_route(int il, int64_t pos, const int32_t* experts, int k) {
    if (!wants_routes_) return;
    if (pos != seen_pos_) forget(), seen_pos_ = pos;
    for (int i = 0; i < k; ++i) seen_route_.push_back({(uint16_t) il, experts[i]});
}

std::vector<size_t> Spy::candidates(uint16_t layer, const float* h) const {
    auto it = groups_.find(layer);
    if (it == groups_.end()) return {};
    const Group& g = it->second;
    if (g.centroids.empty()) return g.members;
    std::vector<std::pair<float, size_t>> near;
    near.reserve(g.centroids.size());
    for (size_t c = 0; c < g.centroids.size(); ++c) near.push_back({dot(g.centroids[c], h), c});
    const size_t p = std::min(near.size(), (size_t) cfg_.probe);
    std::partial_sort(near.begin(), near.begin() + (ptrdiff_t) p, near.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    std::vector<size_t> out;
    for (size_t i = 0; i < p; ++i) out.insert(out.end(), g.lists[near[i].second].begin(), g.lists[near[i].second].end());
    return out;
}

// The mean cosine over the record's keys; NaN when a layer it needs was not seen, so it cannot fire on half a path.
// NaN for a prompt record: it is not scored at a step.
float Spy::score(const Record& r) const {
    if (r.where != kWhereStep) return NAN;
    double s = 0.0;
    for (const Key& k : r.keys) {
        auto it = seen_.find(k.layer);
        if (it == seen_.end()) return NAN;
        s += cosine(k, it->second.data(), (int) it->second.size());
    }
    return (float) (s / (double) r.keys.size());
}

bool Spy::route_ok(const Record& r) const {
    if (r.route.empty()) return true;
    size_t on = 0;
    for (const Route& x : r.route)
        if (std::find(seen_route_.begin(), seen_route_.end(), x) != seen_route_.end()) ++on;
    return (float) on >= cfg_.min_route_overlap * (float) r.route.size();
}

void Spy::on_logits(int64_t pos, float* logits, int n_vocab) {
    fires_.clear();
    scores_.clear();
    if (f_.records.empty() || pos != seen_pos_) {
        forget();
        return;
    }
    if ((uint32_t) n_vocab < f_.header.n_vocab) throw std::invalid_argument("jasosa: fewer logits than the vocabulary");
    if (cfg_.keep_scores)
        for (const Record& r : f_.records) scores_.push_back(score(r));
    std::vector<size_t> look;
    for (const auto& [layer, g] : groups_) {
        auto it = seen_.find(layer);
        if (it == seen_.end()) continue;
        std::vector<float> h = it->second;
        normalize(h);
        const auto c = candidates(layer, h.data());
        look.insert(look.end(), c.begin(), c.end());
    }
    for (size_t i : look) {
        const Record& r = f_.records[i];
        const float s = score(r);
        if (!(s > r.threshold) || !route_ok(r)) continue;
        fires_.push_back({i, s, std::min(1.f, (s - r.threshold) / (1.f - r.threshold))});
    }
    std::sort(fires_.begin(), fires_.end(), [](const Fire& a, const Fire& b) {
        return a.gate != b.gate ? a.gate > b.gate : a.record < b.record;
    });
    if (fires_.size() > (size_t) cfg_.max_fire) fires_.resize((size_t) cfg_.max_fire);
    for (const Fire& x : fires_) {
        const Record& r = f_.records[x.record];
        if ((r.action & kActPenalty) == 0) continue;   // a note record changes no logits: the hook writes its note
        const float d = r.strength * x.gate;
        logits[r.bad_token] -= d;
        if (r.alt_token >= 0) logits[r.alt_token] += d * cfg_.alt_gain;
    }
    forget();
}

}  // namespace strata::poly::jasosa
