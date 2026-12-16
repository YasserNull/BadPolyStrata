// win_cands.hpp - the best scores of a few rows of logits, on the card (win_cands.cu).
//
// A window whose picks the host makes (sampling, a penalty or a logit bias: Sampler::greedy() false) copied every
// row's whole logits to the host, 248,320 floats (1 MB) a row for Qwen3.6, and the host read them all.  The sampler
// only ever keeps the top_k best (20 by default) after its penalties, and the penalties only lower a score: so the
// 64 best scores of a row, exact, with their ids, settle the pick whenever the top_k-th best of them after the
// penalties still beats the 64th (Sampler::pick_cands()).  Otherwise the host asks for the row (Engine::logits_of()).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::win_cands {

constexpr int kCands = 64;   ///< scores kept a row

/// Scratch bytes for `rows` rows of `n` scores.
size_t scratch_bytes(int rows, int n);

/// For each of `rows` rows of `n` scores (logits[r * n ...]): its kCands best, best first, of equals the lower id,
/// into val[r * kCands ...] and tok[r * kCands ...].  Device pointers; `n` >= kCands.
void topk(const float* logits, int n, int rows, void* scratch, float* val, int32_t* tok, void* stream);

}  // namespace strata::poly::win_cands
