// src/jasosa/facts.hpp - fact records (FACTS.md): records that listen to the prompt.  The engine hands the spy the
// residual rows of the prompt's new tokens at the layers the records have keys at; a record's score is the best
// cosine of any of its keys with any of those rows, and a record above its threshold fires once for the prompt.  What
// a fired record does (its note right after <think>) is the note injector's (NoteInjector::arm).
#pragma once

#include "fingerprint.hpp"
#include "spy.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly::jasosa {

class PromptSpy {
public:
    /// Keeps the keys of the prompt records of `f` (kWherePrompt); the others are the step spy's.  Record numbers are
    /// the file's.  Throws std::invalid_argument on a record validate() refuses.
    explicit PromptSpy(const Fingerprints& f);

    bool empty() const { return items_.empty(); }
    /// Every layer a prompt record has a key at, rising.
    const std::vector<int>& layers() const { return layers_; }
    /// A new prompt: every score and count back to nothing.
    void begin();
    /// One prompt token's row at layer `il`.  Throws std::invalid_argument on a row of another width.
    void on_row(int il, int64_t pos, const float* h, int n_embd);
    /// The records above their threshold, the strongest first (gate as the step spy counts it).
    std::vector<Fire> fires() const;
    /// The record's best score so far, NaN when no row of its layers came (or it is not a prompt record).
    float best(size_t record) const;
    /// The position of that best row (-1 without one).
    int64_t best_pos(size_t record) const;
    /// Rows seen since begin(), all layers together.
    long long rows() const { return rows_; }
    /// The prompt records' numbers, rising.
    std::vector<size_t> records() const;

private:
    struct Item {
        size_t record = 0;
        float threshold = 0.f;
        std::vector<Key> keys;
        float best = -2.f;
        int64_t pos = -1;
    };
    uint32_t n_embd_ = 0;
    std::vector<Item> items_;
    std::vector<int> layers_;
    long long rows_ = 0;
};

}  // namespace strata::poly::jasosa
