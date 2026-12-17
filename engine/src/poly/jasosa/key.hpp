// src/poly/jasosa/key.hpp - int8 keys: a hidden state kept small, and how close a hidden state is to one.
#pragma once

#include "jasosa.hpp"

namespace strata::poly::jasosa {

/// h[0..n) as int8 with one scale: q[i] = round(h[i] / scale), scale = max |h| / 127.  A row of zeros keeps scale 0.
/// Throws std::invalid_argument on n < 1 or a value that is not finite.
Key quantize(const float* h, int n, uint16_t layer);

/// The values back: out[i] = q[i] * scale.
void dequantize(const Key& k, float* out);

/// Cosine of the key and h[0..n), in [-1, 1]; 0 when either is all zeros.  The scale cancels, so it is not read.
/// Throws std::invalid_argument when n is not the key's length.
float cosine(const Key& k, const float* h, int n);

/// Cosine of two keys of the same length (same rule for zeros).
float cosine(const Key& a, const Key& b);

}  // namespace strata::poly::jasosa
