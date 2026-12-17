// src/poly/jasosa/key.cpp - int8 keys and their cosines.
#include "key.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::poly::jasosa {

Key quantize(const float* h, int n, uint16_t layer) {
    if (n < 1 || !h) throw std::invalid_argument("jasosa: a key needs at least one value");
    float most = 0.f;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(h[i])) throw std::invalid_argument("jasosa: a hidden state with a value that is not finite");
        most = std::max(most, std::fabs(h[i]));
    }
    Key k;
    k.layer = layer;
    k.q.assign((size_t) n, 0);
    if (most == 0.f) return k;
    k.scale = most / 127.f;
    const float inv = 127.f / most;
    for (int i = 0; i < n; ++i) k.q[(size_t) i] = (int8_t) std::clamp((int) std::lround(h[i] * inv), -127, 127);
    return k;
}

void dequantize(const Key& k, float* out) {
    for (size_t i = 0; i < k.q.size(); ++i) out[i] = (float) k.q[i] * k.scale;
}

float cosine(const Key& k, const float* h, int n) {
    if ((size_t) n != k.q.size()) throw std::invalid_argument("jasosa: a key and a hidden state of other lengths");
    double dot = 0.0, kk = 0.0, hh = 0.0;
    for (int i = 0; i < n; ++i) {
        const double q = k.q[(size_t) i];
        dot += q * h[i];
        kk += q * q;
        hh += (double) h[i] * h[i];
    }
    if (kk == 0.0 || hh == 0.0) return 0.f;
    return (float) std::clamp(dot / std::sqrt(kk * hh), -1.0, 1.0);
}

float cosine(const Key& a, const Key& b) {
    if (a.q.size() != b.q.size()) throw std::invalid_argument("jasosa: two keys of other lengths");
    int64_t dot = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.q.size(); ++i) {
        dot += (int64_t) a.q[i] * b.q[i];
        aa += (int64_t) a.q[i] * a.q[i];
        bb += (int64_t) b.q[i] * b.q[i];
    }
    if (aa == 0 || bb == 0) return 0.f;
    return (float) std::clamp((double) dot / std::sqrt((double) aa * (double) bb), -1.0, 1.0);
}

}  // namespace strata::poly::jasosa
