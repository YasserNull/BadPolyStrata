// src/jasosa/facts.hpp - fact records (FACTS.md): records that listen to the prompt.  The engine hands the spy the
// residual rows of the prompt's new tokens at the layers the records have keys at; a record's score is the best
// cosine of any of its keys with any of those rows, and a record above its threshold fires once for the prompt.  What
// a fired record does (its note right after <think>) is the note injector's (NoteInjector::arm).
#pragma once

#include "fingerprint.hpp"
#include "spy.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

/// One layer's numbers when a fact record is planned from captures (jasosa_tool fact).
struct FactLayer {
    int layer = 0;
    size_t fire = 0, quiet = 0;   ///< how many examples had a key there
    float lowest_fire = 1.f;      ///< each wording against the others (leave one out); 1 with one wording
    float highest_quiet = -1.f;   ///< each name that must stay quiet: its best cosine with any wording's key
    bool ok = false;              ///< every example has a key here and lowest_fire > highest_quiet
    float threshold = 0.f;        ///< when ok: halfway, or with no quiet name `margin` under lowest_fire (never under floor)
};

struct FactPlan {
    bool ok = false;   ///< a layer tells the wordings from the quiet names
    int layer = -1;    ///< the ok layer with the widest gap (lowest_fire - highest_quiet); the lower one on a tie
    float threshold = 0.f;
    std::vector<FactLayer> layers;   ///< every layer looked at, rising
};

/// `fire`: the subject's last token in each wording that must fire, one path (a key per layer) each; `quiet`: the last
/// token of each name that must not.  `layers`: the layers to look at (empty: every middle layer the first wording
/// has).  Throws std::invalid_argument with no wording.
FactPlan plan_fact(const std::vector<std::vector<Key>>& fire, const std::vector<std::vector<Key>>& quiet,
                   std::vector<int> layers = {}, float floor = 0.5f, float margin = 0.05f);

/// The fact record of a plan: every wording's key at the plan's layer, its threshold, the note.  Throws
/// std::invalid_argument when the plan is not ok or the note is one check_note() refuses.
Record fact_record(const std::vector<std::vector<Key>>& fire, const FactPlan& plan, const std::string& note);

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
