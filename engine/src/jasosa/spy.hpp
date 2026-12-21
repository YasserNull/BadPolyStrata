// src/jasosa/spy.hpp - runtime mode: the spy that loads the fingerprints and, at each token, fires the penalty
// neurons whose path matches the model's.  A token whose path matches none keeps its logits bit for bit.
#pragma once

#include "fingerprint.hpp"

#include <cstddef>
#include <map>
#include <vector>

namespace strata::poly::jasosa {

struct SpyConfig {
    int probe = 4;                    ///< groups of the index looked into per token
    size_t brute_below = 256;         ///< groups with this many records or fewer are not indexed: all are checked
    float min_route_overlap = 0.5f;   ///< a record with a route fires only when this share of its experts is on the path
    float alt_gain = 0.5f;            ///< the alternative is raised by alt_gain times what the bad token is lowered by
    int max_fire = 4;                 ///< the most neurons that act on one token, the strongest first
    bool keep_scores = false;         ///< keep every record's score at each token (last_scores(), for the step log)
};

/// One neuron that acted on a token.  A record without the penalty bit fires too (it is in last_fires()), and leaves the
/// logits as they are.
struct Fire {
    size_t record = 0;
    float score = 0.f;   ///< the path's mean cosine with the record's keys
    float gate = 0.f;    ///< (score - threshold) / (1 - threshold), in (0, 1]
};

class Spy final : public Tap {
public:
    /// Throws std::invalid_argument on a record the header refuses (validate()) or a config out of range.
    explicit Spy(Fingerprints f, SpyConfig c = {});

    bool wants_layer(int il) const override;
    bool wants_routes() const override { return wants_routes_; }
    void on_hidden(int il, int64_t pos, const float* h, int n_embd) override;
    void on_route(int il, int64_t pos, const int32_t* experts, int k) override;
    /// Fires the neurons that match what was seen at `pos`, and forgets it.
    void on_logits(int64_t pos, float* logits, int n_vocab) override;
    void on_picked(int64_t, int32_t) override {}
    void on_rewind(int64_t) override { forget(); }

    size_t records() const { return f_.records.size(); }
    const Record& record(size_t i) const { return f_.records.at(i); }
    const Fingerprints& fingerprints() const { return f_; }
    /// Every layer a step record has a key at, rising (prompt records are not the spy's: facts.hpp).
    const std::vector<uint16_t>& layers() const { return layers_; }
    /// The neurons that acted on the last on_logits(), the strongest first.
    const std::vector<Fire>& last_fires() const { return fires_; }
    /// With keep_scores: every record's score at the last on_logits() (NaN when a layer it needs was not seen).
    const std::vector<float>& last_scores() const { return scores_; }
    /// The records the index would look at for this row at `layer` (all of them below brute_below).  For tests and
    /// for measuring how much the index skips.
    std::vector<size_t> candidates(uint16_t layer, const float* h) const;

private:
    struct Group {
        std::vector<size_t> members;                 ///< records whose first key is at this layer
        std::vector<std::vector<float>> centroids;   ///< unit vectors; empty: not indexed
        std::vector<std::vector<size_t>> lists;      ///< members of each centroid
    };
    void build(Group& g);
    void forget();
    float score(const Record& r) const;
    bool route_ok(const Record& r) const;

    Fingerprints f_;
    SpyConfig cfg_;
    std::map<uint16_t, Group> groups_;
    std::vector<uint16_t> layers_;   ///< every layer a key is at
    bool wants_routes_ = false;
    int64_t seen_pos_ = -1;
    std::map<uint16_t, std::vector<float>> seen_;   ///< this position's rows
    std::vector<Route> seen_route_;
    std::vector<Fire> fires_;
    std::vector<float> scores_;
};

}  // namespace strata::poly::jasosa
