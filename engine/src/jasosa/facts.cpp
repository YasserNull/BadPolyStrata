// src/jasosa/facts.cpp - see facts.hpp.
#include "facts.hpp"

#include "key.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::poly::jasosa {

PromptSpy::PromptSpy(const Fingerprints& f) : n_embd_(f.header.n_embd) {
    for (size_t i = 0; i < f.records.size(); ++i) {
        const Record& r = f.records[i];
        validate(f.header, r);
        if (r.where != kWherePrompt) continue;
        items_.push_back({i, r.threshold, r.keys, -2.f, -1});
        for (const Key& k : r.keys) layers_.push_back((int) k.layer);
    }
    std::sort(layers_.begin(), layers_.end());
    layers_.erase(std::unique(layers_.begin(), layers_.end()), layers_.end());
}

void PromptSpy::begin() {
    for (Item& it : items_) it.best = -2.f, it.pos = -1;
    rows_ = 0;
}

void PromptSpy::on_row(int il, int64_t pos, const float* h, int n_embd) {
    if ((uint32_t) n_embd != n_embd_) throw std::invalid_argument("jasosa: a prompt row of another width");
    ++rows_;
    for (Item& it : items_)
        for (const Key& k : it.keys) {
            if ((int) k.layer != il) continue;
            const float c = cosine(k, h, n_embd);
            if (c > it.best) it.best = c, it.pos = pos;
        }
}

std::vector<Fire> PromptSpy::fires() const {
    std::vector<Fire> out;
    for (const Item& it : items_)
        if (it.pos >= 0 && it.best > it.threshold)
            out.push_back({it.record, it.best, std::min(1.f, (it.best - it.threshold) / (1.f - it.threshold))});
    std::sort(out.begin(), out.end(), [](const Fire& a, const Fire& b) {
        return a.gate != b.gate ? a.gate > b.gate : a.record < b.record;
    });
    return out;
}

float PromptSpy::best(size_t record) const {
    for (const Item& it : items_)
        if (it.record == record) return it.pos >= 0 ? it.best : NAN;
    return NAN;
}

int64_t PromptSpy::best_pos(size_t record) const {
    for (const Item& it : items_)
        if (it.record == record) return it.pos;
    return -1;
}

std::vector<size_t> PromptSpy::records() const {
    std::vector<size_t> out;
    for (const Item& it : items_) out.push_back(it.record);
    return out;
}

namespace {

const Key* key_at(const std::vector<Key>& p, int layer) {
    for (const Key& k : p)
        if ((int) k.layer == layer) return &k;
    return nullptr;
}

}  // namespace

FactPlan plan_fact(const std::vector<std::vector<Key>>& fire, const std::vector<std::vector<Key>>& quiet,
                   std::vector<int> layers, float floor, float margin) {
    if (fire.empty()) throw std::invalid_argument("jasosa: a fact needs at least one wording that must fire");
    if (layers.empty())
        for (const Key& k : fire[0])
            if (k.layer != kOutputLayer) layers.push_back((int) k.layer);
    std::sort(layers.begin(), layers.end());
    layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
    FactPlan plan;
    float best_gap = -3.f;
    for (int il : layers) {
        FactLayer fl;
        fl.layer = il;
        std::vector<const Key*> fk;
        for (const auto& p : fire)
            if (const Key* k = key_at(p, il)) fk.push_back(k);
        std::vector<const Key*> qk;
        for (const auto& p : quiet)
            if (const Key* k = key_at(p, il)) qk.push_back(k);
        fl.fire = fk.size();
        fl.quiet = qk.size();
        const bool whole = fk.size() == fire.size() && qk.size() == quiet.size();
        if (fk.size() >= 2) {
            fl.lowest_fire = 2.f;
            for (size_t i = 0; i < fk.size(); ++i) {
                float b = -2.f;
                for (size_t j = 0; j < fk.size(); ++j)
                    if (j != i) b = std::max(b, cosine(*fk[i], *fk[j]));
                fl.lowest_fire = std::min(fl.lowest_fire, b);
            }
        }
        for (const Key* q : qk)
            for (const Key* k : fk) fl.highest_quiet = std::max(fl.highest_quiet, cosine(*q, *k));
        fl.ok = whole && !fk.empty() && fl.lowest_fire > fl.highest_quiet;
        if (fl.ok) {
            fl.threshold = qk.empty() ? std::max(floor, fl.lowest_fire - margin) : (fl.lowest_fire + fl.highest_quiet) / 2.f;
            fl.threshold = std::min(fl.threshold, 0.999f);
            const float gap = fl.lowest_fire - fl.highest_quiet;
            if (gap > best_gap) {
                best_gap = gap;
                plan.ok = true;
                plan.layer = il;
                plan.threshold = fl.threshold;
            }
        }
        plan.layers.push_back(fl);
    }
    return plan;
}

Record fact_record(const std::vector<std::vector<Key>>& fire, const FactPlan& plan, const std::string& note) {
    if (!plan.ok) throw std::invalid_argument("jasosa: no layer tells the wordings from the quiet names");
    if (const std::string why = check_note(note); !why.empty()) throw std::invalid_argument("jasosa: the fact's note " + why);
    Record r;
    r.action = kActNote;
    r.where = kWherePrompt;
    r.threshold = plan.threshold;
    r.strength = 0.f;
    r.note = note;
    for (const auto& p : fire)
        if (const Key* k = key_at(p, plan.layer)) r.keys.push_back(*k);
    return r;
}

}  // namespace strata::poly::jasosa
