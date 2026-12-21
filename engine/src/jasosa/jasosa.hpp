// src/jasosa/jasosa.hpp - the penalty spy's types: a record's keys, route and tokens, and the Tap the engine
// calls with what each token's pass saw.  README.md in this folder says how the parts fit.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

static_assert(std::endian::native == std::endian::little, "jasosa's files are little-endian and read as they lie");

namespace strata::poly::jasosa {

/// The layer number of the output row: the normed row the model's head reads its logits from.
inline constexpr uint16_t kOutputLayer = 0xFFFF;

/// A hidden state, int8: value i is q[i] * scale.  Symmetric, one scale for the row.
struct Key {
    uint16_t layer = kOutputLayer;
    float scale = 0.f;
    std::vector<int8_t> q;
};

/// One expert the token was routed to at a layer.
struct Route {
    uint16_t layer = 0;
    int32_t expert = 0;
    bool operator==(const Route&) const = default;
};

/// What a record does when it fires (NOTES.md): lower the bad token (and raise the alternative), put its note into the
/// thinking, or both.  Bits of Record::action.
inline constexpr uint8_t kActPenalty = 1;
inline constexpr uint8_t kActNote = 2;
inline constexpr uint8_t kActBoth = kActPenalty | kActNote;

/// Where a record listens (FACTS.md): the model's own steps (every record before version 3), or the rows of the prompt's
/// new tokens at a middle layer (a fact record).
inline constexpr uint8_t kWhereStep = 0;
inline constexpr uint8_t kWherePrompt = 1;

/// The longest note, in bytes.
inline constexpr size_t kMaxNoteBytes = 400;

/// One penalty neuron: where it fires (keys, route), how much (threshold, strength), and on what (bad, alt).  A record
/// with the note bit also carries a short text the engine writes into the model's thinking when it fires.
struct Record {
    int32_t bad_token = -1;      ///< -1 only for a record without the penalty bit
    int32_t alt_token = -1;      ///< -1: none, only the bad token is lowered
    float threshold = 0.9f;      ///< cosine at or below it: the neuron gives exactly nothing
    float strength = 8.f;        ///< logits taken off the bad token at a perfect match
    std::vector<Key> keys;       ///< at least one; one per layer
    std::vector<Route> route;    ///< may be empty: then the route is not looked at
    uint8_t action = kActPenalty;   ///< kActPenalty, kActNote or kActBoth
    std::string note;            ///< with kActNote: printable ASCII and newlines, 1 to kMaxNoteBytes bytes; else empty
    uint8_t where = kWhereStep;  ///< kWherePrompt: a fact record, scored on the prompt's rows (the best of its keys)
};

/// What a fingerprint file belongs to.
struct Header {
    uint64_t model_id = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
};

/// FNV-1a over what tells one model from another.  A file is refused for a model with another id.
uint64_t model_id(std::string_view arch, int n_layer, int n_embd, int n_vocab, uint64_t file_bytes);

/// What the engine shows the spy, one position at a time.  For a position `pos` the calls come in this order: the
/// hidden states of the layers wants_layer() said yes to, the routes, then on_logits() with the scores of the token
/// after it (which the Tap may change in place), then on_picked() with the token the sampler chose.  A Tap serves one
/// sequence and is not shared between threads.
class Tap {
public:
    virtual ~Tap() = default;
    /// Whether the engine should copy layer `il`'s row (kOutputLayer: the output row) for this Tap.  The engine asks
    /// once after the Tap is set, and copies nothing more.
    virtual bool wants_layer(int il) const = 0;
    /// Whether the engine should report the routed experts.
    virtual bool wants_routes() const = 0;
    virtual void on_hidden(int il, int64_t pos, const float* h, int n_embd) = 0;
    virtual void on_route(int il, int64_t pos, const int32_t* experts, int k) = 0;
    virtual void on_logits(int64_t pos, float* logits, int n_vocab) = 0;
    virtual void on_picked(int64_t pos, int32_t token) = 0;
    /// The sequence was forgotten or moved back: what was seen at positions from `pos` on is no longer true.
    virtual void on_rewind(int64_t pos) = 0;
};

}  // namespace strata::poly::jasosa
