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

}  // namespace strata::poly::jasosa
