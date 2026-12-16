// win_cands.cu - see win_cands.hpp.
//
// A row's n scores in kParts pieces, a block a piece, kPer scores a thread:
//   1. each thread's largest -> a row's kParts * kThreads maxima (each a score of its own)
//   2. one block a row: T = the kCands-th largest of those maxima (a radix select on the float's ordered bits); at
//      least kCands scores of the row are >= T, and a score >= T belongs to one of the kCands threads (ties aside)
//      whose maximum is >= T: at most kCands * kPer of them
//   3. every score >= T into the row's list (at most kList; more, from ties at T: the row is marked and the host
//      reads the whole row)
//   4. one block a row sorts its list, (value larger, id lower) first, and keeps kCands
#include "win_cands.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cstdint>

namespace strata::poly::win_cands {
namespace {

constexpr int kThreads = 256;
constexpr int kParts = 64;
constexpr int kPer = 16;                   // a piece at most kPer * kThreads = 4096 scores: n <= 262,144
constexpr int kMax = kParts * kThreads;    // maxima a row
constexpr int kList = 2048;                // >= kCands * kPer, a power of two for the sort

__device__ __forceinline__ uint32_t key_of(float f) {   // ascending with the float; NaN as the smallest
    if (f != f) return 0u;
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(kThreads) maxima(const float* __restrict__ logits, int n, int piece, uint32_t* __restrict__ mx) {
    const int row = blockIdx.y, part = blockIdx.x, lo = part * piece, cnt = max(0, min(piece, n - lo));
    const float* src = logits + (size_t) row * n + lo;
    uint32_t best = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int idx = threadIdx.x + j * kThreads;
        if (idx < cnt) best = max(best, key_of(src[idx]));
    }
    mx[(size_t) row * kMax + part * kThreads + threadIdx.x] = best;
}

// T: the kCands-th largest key of the row's maxima, by four 8-bit rounds of a radix select from the top
__global__ void __launch_bounds__(kThreads) threshold(const uint32_t* __restrict__ mx, uint32_t* __restrict__ thr, int* __restrict__ count) {
    const int row = blockIdx.x;
    const uint32_t* m = mx + (size_t) row * kMax;
    __shared__ int hist[256];
    __shared__ uint32_t prefix_s;
    __shared__ int want_s;
    if (threadIdx.x == 0) prefix_s = 0, want_s = kCands, count[row] = 0;
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[threadIdx.x] = 0;
        __syncthreads();
        const uint32_t prefix = prefix_s;
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = threadIdx.x; i < kMax; i += kThreads) {
            const uint32_t k = m[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int want = want_s, b = 255;
            for (; b > 0; --b) {
                if (hist[b] >= want) break;
                want -= hist[b];
            }
            want_s = want;
            prefix_s = prefix | ((uint32_t) b << shift);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) thr[row] = prefix_s;
}

__global__ void __launch_bounds__(kThreads) gather(const float* __restrict__ logits, int n, int piece, const uint32_t* __restrict__ thr,
                                                   int* __restrict__ count, float* __restrict__ lv, int32_t* __restrict__ li) {
    const int row = blockIdx.y, part = blockIdx.x, lo = part * piece, cnt = max(0, min(piece, n - lo));
    const float* src = logits + (size_t) row * n + lo;
    const uint32_t t = thr[row];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int idx = threadIdx.x + j * kThreads;
        if (idx < cnt) {
            const float v = src[idx];
            if (key_of(v) >= t) {
                const int at = atomicAdd(&count[row], 1);
                if (at < kList) lv[(size_t) row * kList + at] = v, li[(size_t) row * kList + at] = lo + idx;
            }
        }
    }
}

__device__ __forceinline__ bool before(float a, int ia, float b, int ib) {   // a goes first
    const uint32_t ka = key_of(a), kb = key_of(b);
    return ka > kb || (ka == kb && ia < ib);
}

__global__ void __launch_bounds__(1024) sort_list(const int* __restrict__ count, const float* __restrict__ lv, const int32_t* __restrict__ li,
                                                  float* __restrict__ val, int32_t* __restrict__ tok) {
    const int row = blockIdx.x, c = count[row];
    __shared__ float sv[kList];
    __shared__ int32_t si[kList];
    const bool over = c > kList;
    const int m = over ? 0 : c;
    for (int i = threadIdx.x; i < kList; i += blockDim.x) {
        const bool in = i < m;
        sv[i] = in ? lv[(size_t) row * kList + i] : -INFINITY;
        si[i] = in ? li[(size_t) row * kList + i] : 0x7fffffff;
    }
    __syncthreads();
    for (int size = 2; size <= kList; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = threadIdx.x; i < kList; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const bool up = (i & size) == 0;   // this run sorted "first first"
                    const bool swap = up ? before(sv[j], si[j], sv[i], si[i]) : before(sv[i], si[i], sv[j], si[j]);
                    if (swap) {
                        const float tv = sv[i];
                        sv[i] = sv[j], sv[j] = tv;
                        const int32_t ti = si[i];
                        si[i] = si[j], si[j] = ti;
                    }
                }
            }
            __syncthreads();
        }
    }
    for (int k = threadIdx.x; k < kCands; k += blockDim.x) {
        const bool ok = !over && k < m;
        val[(size_t) row * kCands + k] = ok ? sv[k] : -INFINITY;
        tok[(size_t) row * kCands + k] = ok ? si[k] : -1;   // -1 in slot 0: no list (ties past kList), read the row
    }
}

}  // namespace

size_t scratch_bytes(int rows, int n) {
    (void) n;
    return (size_t) rows * (kMax * 4 + 4 + 4 + kList * 8) + 256;
}

void topk(const float* logits, int n, int rows, void* scratch, float* val, int32_t* tok, void* stream) {
    if (rows <= 0) return;
    const int piece = (n + kParts - 1) / kParts;
    char* p = static_cast<char*>(scratch);
    uint32_t* mx = reinterpret_cast<uint32_t*>(p);
    p += (size_t) rows * kMax * 4;
    uint32_t* thr = reinterpret_cast<uint32_t*>(p);
    p += (size_t) rows * 4;
    int* count = reinterpret_cast<int*>(p);
    p += (size_t) rows * 4;
    float* lv = reinterpret_cast<float*>(p);
    p += (size_t) rows * kList * 4;
    int32_t* li = reinterpret_cast<int32_t*>(p);
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    maxima<<<dim3(kParts, rows), kThreads, 0, s>>>(logits, n, piece, mx);
    threshold<<<rows, kThreads, 0, s>>>(mx, thr, count);
    gather<<<dim3(kParts, rows), kThreads, 0, s>>>(logits, n, piece, thr, count, lv, li);
    sort_list<<<rows, 1024, 0, s>>>(count, lv, li, val, tok);
}

}  // namespace strata::poly::win_cands
