// cols_mmvq.cu - Q4_K and Q6_K products of 2 to 8 tokens (a window that checks guesses), weights unpacked once.
//
// native_mmvq's multi-token kernel unpacks a weight block and then, for each token, reads the token's Q8_1 values
// from global memory and does the whole K-quant dot again.  Here the tokens' Q8_1 rows go into shared memory once a
// block, a warp takes a row at a time over the whole K, and each lane turns its 8 weights of a super-block into int8
// once, then does two dp4a and a scale for each token.  Q4_K's minimum term needs no dot at all: it is the scale's
// minimum times the Q8_1 block's own sum (ds.y).  Same Q8_1 input as native_mmvq; the sums go in another order, so
// the low bits differ (about 1e-6 relative).
#include "cols_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace strata::poly::cols_mmvq {
namespace {

constexpr int kWarps = 8;           // a block's warps
constexpr int kRowsPerWarp = 4;     // rows a warp takes together (each token's values read once for the four)
constexpr int kTileK = 2048;        // values of K staged at a time (a token's 2 KiB of int8 + 256 B of scales)

struct Q81 {
    half2 ds;   // d, d * sum(qs)
    int8_t qs[32];
};
struct Q4K {
    half2 dm;   // d, dmin
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q81) == 36 && sizeof(Q4K) == 144 && sizeof(Q6K) == 210, "block layout");

// dp4a into a float without I2F (a quarter-rate op that limits a few tokens' products on Turing): the sum starts at
// the bits of 2^23 + 2^22, so for |dot| < 2^22 the int's bits are that float plus dot, exactly
constexpr int kMagicI = 0x4B400000;
constexpr float kMagicF = 12582912.f;
__device__ __forceinline__ void q4k_scale_min(int j, const uint8_t* q, int& d, int& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template<int NC>
__device__ __forceinline__ void warp_sum_store(float (&acc)[NC], float* __restrict__ y, int row, int n_out) {
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float v = acc[c];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        acc[c] = v;
    }
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c) y[(size_t) c * n_out + row] = acc[c];
    }
}

// The tokens' Q8_1 values of K [k0, k0 + tile) for q4k_kernel: xs[c][k] int8, and for each 16 values xg[c][k / 16]
// = (d, d * their sum), the sum exact (an int), for the minimum term
template<int NC>
__device__ __forceinline__ void stage16(const Q81* __restrict__ x, int n_in, int k0, int tile, int8_t* xs, float2* xg) {
    const int ng = tile / 16, xb = n_in / 32;
    for (int i = threadIdx.x; i < NC * ng; i += blockDim.x) {   // one 16-value group a thread
        const int c = i / ng, g = i % ng;
        const Q81& q = x[(size_t) c * xb + k0 / 32 + g / 2];
        const int* src = reinterpret_cast<const int*>(q.qs) + (g % 2) * 4;
        int4 v = make_int4(src[0], src[1], src[2], src[3]);
        *reinterpret_cast<int4*>(xs + (size_t) c * tile + g * 16) = v;
        const int sum = __dp4a(v.x, 0x01010101, __dp4a(v.y, 0x01010101, __dp4a(v.z, 0x01010101, __dp4a(v.w, 0x01010101, 0))));
        const float d = __low2float(q.ds);
        xg[c * ng + g] = make_float2(d, d * (float) sum);
    }
}

// Q4_K: a warp takes two super-blocks a step; lane l: super-block l / 16, sub-block (l % 16) / 2 and its 16 values
// 16 (l % 2).., which are the low (even sub-block) or high nibbles of qs bytes 32 (sub / 2) + 16 (l % 2).. (one
// 16-byte load).  For each token: one 16-byte load of its values, one of (d, d sum), four dp4a.
template<int NC>
__global__ void __launch_bounds__(kWarps * 32) q4k_kernel(const Q4K* __restrict__ w, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int smem[];
    const int tile_max = n_in < kTileK ? n_in : kTileK;
    int8_t* xs = reinterpret_cast<int8_t*>(smem);
    float2* xg = reinterpret_cast<float2*>(xs + (size_t) NC * tile_max);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int half_w = lane / 16, j = lane % 16, sub = j / 2, hh = j % 2, nib = (sub % 2) * 4;
    const int row0 = (blockIdx.x * kWarps + warp) * kRowsPerWarp;
    const int nsb = n_in / 256;
    float acc[kRowsPerWarp][NC] = {};
    for (int k0 = 0; k0 < n_in; k0 += kTileK) {
        const int tile = n_in - k0 < kTileK ? n_in - k0 : kTileK;
        __syncthreads();
        stage16<NC>(x, n_in, k0, tile, xs, xg);
        __syncthreads();
        const int sb0 = k0 / 256, sbn = tile / 256, ng = tile / 16;
        // the warp's rows together: each token's 16 values are read once for all of them
#pragma unroll 1
        for (int s = half_w; s < sbn; s += 2) {
            int qv[kRowsPerWarp][4];
            float dsc[kRowsPerWarp], dmm[kRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = min(row0 + r, n_out - 1);   // a row past the end repeats the last, not stored
                const Q4K& b = w[(size_t) row * nsb + sb0 + s];
                const int4 q = *reinterpret_cast<const int4*>(b.qs + 32 * (sub / 2) + 16 * hh);
                qv[r][0] = (q.x >> nib) & 0x0F0F0F0F, qv[r][1] = (q.y >> nib) & 0x0F0F0F0F;
                qv[r][2] = (q.z >> nib) & 0x0F0F0F0F, qv[r][3] = (q.w >> nib) & 0x0F0F0F0F;
                int sc, m;
                q4k_scale_min(sub, b.scales, sc, m);
                const float2 dm = __half22float2(b.dm);
                dsc[r] = dm.x * sc, dmm[r] = dm.y * m;
            }
            const int g = s * 16 + sub * 2 + hh;   // the 16-value group in the tile
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 u = *reinterpret_cast<const int4*>(xs + (size_t) c * tile_max + g * 16);
                const float2 a = xg[c * ng + g];
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    const float dot = __int_as_float(__dp4a(qv[r][3], u.w, __dp4a(qv[r][2], u.z,
                                          __dp4a(qv[r][1], u.y, __dp4a(qv[r][0], u.x, kMagicI))))) - kMagicF;
                    acc[r][c] += a.x * (dsc[r] * dot) - dmm[r] * a.y;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (row0 + r >= n_out) break;
        warp_sum_store<NC>(acc[r], y, row0 + r, n_out);
    }
}

// 16 bytes at a 2-byte aligned address, from aligned words (a Q6_K block is 210 bytes)
__device__ __forceinline__ int4 load16_b2(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const int* base = reinterpret_cast<const int*>(a & ~uintptr_t(3));
    const unsigned sh = unsigned(a & 3) * 8;   // 0 or 16
    const int w0 = base[0], w1 = base[1], w2 = base[2], w3 = base[3], w4 = sh ? base[4] : 0;
    return make_int4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh), __funnelshift_r(w2, w3, sh),
                     __funnelshift_r(w3, w4, sh));
}

// Q6_K: a warp takes two super-blocks a step; lane l: super-block l / 16 and its values 16 j.. (j = l % 16): half
// h = j / 8, group g = (j % 8) / 2 (values l, l + 32, l + 64, l + 96 of the half), l0 = 16 (j % 2): ql bytes
// 64 h + 32 (g % 2) + l0.. (high nibbles for g >= 2), qh bytes 32 h + l0.. (bits 2 g), scale j.
template<int NC>
__global__ void __launch_bounds__(kWarps * 32) q6k_kernel(const Q6K* __restrict__ w, const Q81* __restrict__ x,
                                                          float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int smem[];
    const int tile_max = n_in < kTileK ? n_in : kTileK;
    int8_t* xs = reinterpret_cast<int8_t*>(smem);
    float2* xg = reinterpret_cast<float2*>(xs + (size_t) NC * tile_max);
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int half_w = lane / 16, j = lane % 16, h = j / 8, g = (j % 8) / 2, l0 = 16 * (j % 2);
    const int ql_at = 64 * h + 32 * (g % 2) + l0, qh_at = 32 * h + l0, nib = g >= 2 ? 4 : 0, hsh = 2 * g;
    const int row0 = (blockIdx.x * kWarps + warp) * kRowsPerWarp;
    const int nsb = n_in / 256;
    float acc[kRowsPerWarp][NC] = {};
    for (int k0 = 0; k0 < n_in; k0 += kTileK) {
        const int tile = n_in - k0 < kTileK ? n_in - k0 : kTileK;
        __syncthreads();
        stage16<NC>(x, n_in, k0, tile, xs, xg);
        __syncthreads();
        const int sb0 = k0 / 256, sbn = tile / 256, ng = tile / 16;
#pragma unroll 1
        for (int s = half_w; s < sbn; s += 2) {
            int qv[kRowsPerWarp][4];
            float ds[kRowsPerWarp];
#pragma unroll
            for (int r = 0; r < kRowsPerWarp; ++r) {
                const int row = min(row0 + r, n_out - 1);
                const Q6K& b = w[(size_t) row * nsb + sb0 + s];
                const int4 ql = load16_b2(b.ql + ql_at), qh = load16_b2(b.qh + qh_at);
                const int l[4] = {ql.x, ql.y, ql.z, ql.w}, hi[4] = {qh.x, qh.y, qh.z, qh.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    qv[r][i] = __vsubss4(((l[i] >> nib) & 0x0F0F0F0F) | (((hi[i] >> hsh) & 0x03030303) << 4), 0x20202020);
                ds[r] = __half2float(b.d) * b.scales[j];
            }
            const int gi = s * 16 + j;   // the 16-value group in the tile
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 u = *reinterpret_cast<const int4*>(xs + (size_t) c * tile_max + gi * 16);
                const float a = xg[c * ng + gi].x;
#pragma unroll
                for (int r = 0; r < kRowsPerWarp; ++r) {
                    const float dot = __int_as_float(__dp4a(qv[r][3], u.w, __dp4a(qv[r][2], u.z,
                                          __dp4a(qv[r][1], u.y, __dp4a(qv[r][0], u.x, kMagicI))))) - kMagicF;
                    acc[r][c] += a * (ds[r] * dot);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWarp; ++r) {
        if (row0 + r >= n_out) break;
        warp_sum_store<NC>(acc[r], y, row0 + r, n_out);
    }
}

template<int NC>
bool launch(int type, const void* w, const void* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const int tile = n_in < kTileK ? n_in : kTileK;
    const size_t shm = (size_t) NC * tile + (size_t) NC * (tile / 16) * sizeof(float2);
    const unsigned blocks = unsigned((n_out + kWarps * kRowsPerWarp - 1) / (kWarps * kRowsPerWarp));
    if (type == 12)
        q4k_kernel<NC><<<blocks, kWarps * 32, shm, s>>>((const Q4K*) w, (const Q81*) x, y, n_in, n_out);
    else
        q6k_kernel<NC><<<blocks, kWarps * 32, shm, s>>>((const Q6K*) w, (const Q81*) x, y, n_in, n_out);
    return true;
}

}  // namespace

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_POLY_COLS_MMVQ");
        return !(v && v[0] == '0');
    }();
    return on;
}

bool run(int type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int n, void* stream) {
    if ((type != 12 && type != 14) || n < 2 || n > 8 || n_in % 256 || n_in < 256) return false;
    if (n_in > kTileK && n_in % kTileK) return false;
    const auto s = (cudaStream_t) stream;
    switch (n) {
    case 2: return launch<2>(type, w, x_q8_1, y, n_in, n_out, s);
    case 3: return launch<3>(type, w, x_q8_1, y, n_in, n_out, s);
    case 4: return launch<4>(type, w, x_q8_1, y, n_in, n_out, s);
    case 5: return launch<5>(type, w, x_q8_1, y, n_in, n_out, s);
    case 6: return launch<6>(type, w, x_q8_1, y, n_in, n_out, s);
    case 7: return launch<7>(type, w, x_q8_1, y, n_in, n_out, s);
    default: return launch<8>(type, w, x_q8_1, y, n_in, n_out, s);
    }
}

}  // namespace strata::poly::cols_mmvq
