// src/poly/jasosa/jasosa.cpp - the model id a fingerprint file is bound to.
#include "jasosa.hpp"

namespace strata::poly::jasosa {

namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

uint64_t fnv(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * kFnvPrime;
    return h;
}

}  // namespace

uint64_t model_id(std::string_view arch, int n_layer, int n_embd, int n_vocab, uint64_t file_bytes) {
    uint64_t h = fnv(kFnvOffset, arch.data(), arch.size());
    const int64_t nums[4] = {n_layer, n_embd, n_vocab, (int64_t) file_bytes};
    return fnv(h, nums, sizeof(nums));
}

}  // namespace strata::poly::jasosa
