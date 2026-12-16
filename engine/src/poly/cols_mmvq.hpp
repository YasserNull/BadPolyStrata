// cols_mmvq.hpp - Q4_K / Q6_K products of 2 to 8 tokens with the weights unpacked once (cols_mmvq.cu).
#pragma once

namespace strata::poly::cols_mmvq {

/// On unless STRATA_POLY_COLS_MMVQ=0.
bool enabled();

/// y (n rows of n_out floats) = w x for n tokens' Q8_1 rows back to back (native_quantize_q8_1's layout), when
/// type is Q4_K (12) or Q6_K (14), 2 <= n <= 8 and n_in a multiple of 256 (and of 2048 above 2048).  False:
/// nothing launched, take another path.
bool run(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int n, void* stream);

}  // namespace strata::poly::cols_mmvq
