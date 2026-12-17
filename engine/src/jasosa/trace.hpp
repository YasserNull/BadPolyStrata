// src/jasosa/trace.hpp - training mode: the path of every token, recorded while a person watches, saved as a
// .jstr trace, and mark(): the step where the wrong reasoning started, made into a fingerprint record.
#pragma once

#include "jasosa.hpp"

#include <string>
#include <vector>

namespace strata::poly::jasosa {

inline constexpr char kTraceMagic[4] = {'J', 'S', 'T', 'R'};
inline constexpr uint16_t kTraceVersion = 1;

struct TraceConfig {
    std::vector<int> layers{kOutputLayer};   ///< the layers whose rows are kept (kOutputLayer: the output row)
    bool routes = true;                      ///< keep the routed experts
    int top_k = 8;                           ///< the most likely tokens kept per step, to offer as alternatives
};

struct Candidate {
    int32_t token = -1;
    float logit = 0.f;
};

/// What the model saw and did at one position: its path, and the token picked after it.
struct Step {
    int64_t pos = 0;
    int32_t picked = -1;              ///< -1: none picked yet
    std::vector<Key> keys;            ///< one per kept layer, in the order the engine gave them
    std::vector<Route> route;
    std::vector<Candidate> top;       ///< most likely first
};

struct Trace {
    Header header;
    std::vector<Step> steps;          ///< by position, rising
};

class TraceRecorder final : public Tap {
public:
    /// Throws std::invalid_argument on a header without dimensions or a config with no layer or top_k < 0.
    TraceRecorder(const Header& h, TraceConfig c);

    bool wants_layer(int il) const override;
    bool wants_routes() const override { return cfg_.routes; }
    void on_hidden(int il, int64_t pos, const float* h, int n_embd) override;
    void on_route(int il, int64_t pos, const int32_t* experts, int k) override;
    /// Reads the logits and leaves them as they are.
    void on_logits(int64_t pos, float* logits, int n_vocab) override;
    void on_picked(int64_t pos, int32_t token) override;
    void on_rewind(int64_t pos) override;

    const Trace& trace() const { return trace_; }

private:
    Step& at(int64_t pos);
    TraceConfig cfg_;
    Trace trace_;
};

struct MarkOptions {
    static constexpr int32_t kAutoAlt = -2;
    int32_t alt = kAutoAlt;      ///< kAutoAlt: the likeliest kept token that is not the bad one; -1: no alternative
    float threshold = 0.9f;
    float strength = 8.f;
    bool strength_set = false;   ///< true: use `strength` as given, never the automatic one
    float margin = 1.f;          ///< automatic strength: how far the alternative should end above every other token
    float strength_min = 8.f;    ///< automatic strength: never below this
    float strength_max = 16.f;   ///< automatic strength: never above this
    bool with_route = true;
    std::vector<int> layers;     ///< the step's keys to use; empty: all of them
};

/// What mark chose, when it chose the strength (an alternative was given and no strength was set).
struct MarkReport {
    bool automatic = false;
    float strength = 0.f;
    const char* term = "";        ///< "other token", "bad token", "minimum" or "maximum": what set the strength
    bool has_other = false;       ///< there is a kept token that is neither the bad one nor the alternative
    float over_other = 0.f;       ///< predicted: the alternative's logit minus the best other token's, at this step
    float over_bad = 0.f;         ///< predicted: the alternative's logit minus the bad token's, at this step
    bool capped = false;          ///< the margin could not be reached within strength_max
};

/// The record that fires at this step's path and lowers the token picked there.  Throws std::invalid_argument when
/// the step has no picked token or none of the asked layers.  With an alternative (o.alt >= 0) and no o.strength_set,
/// the strength is the smallest in [strength_min, strength_max] that puts the alternative o.margin above the best other
/// kept token at this step (the spy raises it by alt_gain times what it lowers the bad token by); throws when the
/// alternative is not among the kept tokens.  `report`, if given, says what was chosen.
Record mark(const Step& s, const MarkOptions& o, MarkReport* report = nullptr);

std::vector<uint8_t> encode(const Trace& t);
Trace decode_trace(const std::vector<uint8_t>& bytes);
void save(const std::string& path, const Trace& t);
Trace load_trace(const std::string& path);

}  // namespace strata::poly::jasosa
