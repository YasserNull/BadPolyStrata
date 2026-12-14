// src/poly/nvq2_avx2.cpp - nvq2_dot_rows() on AVX2 (built with -mavx2, contraction off; nvq2.cpp calls it only where
// the CPU has AVX2).  A chunk's 16 code bytes become one 32-byte index vector, low nibbles in the low lane and high
// nibbles in the high lane, and two byte shuffles look all 64 weights up in the chunk's book: coordinate 0 gives
// weights 0-15 and 32-47, coordinate 1 weights 16-31 and 48-63.  The int sums are exact, and the float steps are
// nvq2_dot_scalar()'s in the same order, so the bits are the same.
#include <immintrin.h>

#include <cstdint>
#include <cstring>

#include "strata/quant/fp16.hpp"

namespace strata::poly::detail {

namespace {
inline int32_t hsum(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}
}  // namespace

void nvq2_dot_rows_avx2(const uint8_t* books, const uint8_t* row, int cols, int m, const uint8_t* const* act,
                        float* out) {
    const int nch = cols / 64;
    const uint8_t* meta = row + 2;
    const uint8_t* codes = row + 2 + nch;
    const __m128i low4 = _mm_set1_epi8(0x0F);
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int b = 0; b < cols / 256; ++b) {
        __m256i isum[8];
        for (int k = 0; k < m; ++k) isum[k] = _mm256_setzero_si256();
        for (int c = 4 * b; c < 4 * b + 4; ++c) {
            const uint8_t* book = books + 32 * (meta[c] >> 4);
            const __m256i t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) book));
            const __m256i t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (book + 16)));
            const __m128i cb = _mm_loadu_si128((const __m128i*) (codes + 16 * c));
            const __m128i lo = _mm_and_si128(cb, low4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(cb, 4), low4);
            const __m256i idx = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const __m256i w0 = _mm256_shuffle_epi8(t0, idx);   // c0[lo] | c0[hi]: values 0-15 | 32-47
            const __m256i w1 = _mm256_shuffle_epi8(t1, idx);   // c1[lo] | c1[hi]: values 16-31 | 48-63
            const __m256i a0 = _mm256_sign_epi8(w0, w0), a1 = _mm256_sign_epi8(w1, w1);   // |w|, -128 read as 128
            const __m256i s = _mm256_set1_epi16((int16_t) ((meta[c] & 15) + 1));
            for (int k = 0; k < m; ++k) {
                const int8_t* q = (const int8_t*) act[k] + 64 * c;
                const __m256i A = _mm256_loadu_si256((const __m256i*) q);
                const __m256i B = _mm256_loadu_si256((const __m256i*) (q + 32));
                const __m256i x0 = _mm256_permute2x128_si256(A, B, 0x20);   // values 0-15 | 32-47
                const __m256i x1 = _mm256_permute2x128_si256(A, B, 0x31);   // values 16-31 | 48-63
                // |w| * (x with w's sign): two pairs at most 128 * 127 each, under int16's limit
                const __m256i p0 = _mm256_maddubs_epi16(a0, _mm256_sign_epi8(x0, w0));
                const __m256i p1 = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(x1, w1));
                isum[k] = _mm256_add_epi32(isum[k], _mm256_add_epi32(_mm256_madd_epi16(p0, s), _mm256_madd_epi16(p1, s)));
            }
        }
        for (int k = 0; k < m; ++k) {
            float d;
            std::memcpy(&d, act[k] + cols + 4 * (size_t) b, sizeof(float));
            acc[k] += d * (float) hsum(isum[k]);
        }
    }
    uint16_t h;
    std::memcpy(&h, row, 2);
    const float D = strata::quant::fp16_to_fp32(h);
    for (int k = 0; k < m; ++k) out[k] = D * acc[k];
}

}  // namespace strata::poly::detail
