// src/poly/jasosa/jasosa_test.cpp - tests for the penalty spy.  No GPU and no model: hidden states are made up here.
//
//   c++ -std=c++20 -Isrc/poly/jasosa src/poly/jasosa/jasosa_test.cpp src/poly/jasosa/*.cpp -o jasosa_test
//   (leave tool.cpp out) && ./jasosa_test
#include "jasosa.hpp"
#include "key.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly::jasosa;

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

template <class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

std::vector<float> random_row(std::mt19937& rng, int n) {
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> v((size_t) n);
    for (auto& x : v) x = d(rng);
    return v;
}

void test_model_id() {
    const uint64_t a = model_id("qwen35moe", 40, 2048, 248320, 123);
    check(a == model_id("qwen35moe", 40, 2048, 248320, 123), "model id is the same for the same model");
    check(a != model_id("qwen35moe", 40, 2048, 248320, 124), "model id changes with the file size");
    check(a != model_id("qwen4", 40, 2048, 248320, 123), "model id changes with the architecture");
}

void test_keys() {
    std::mt19937 rng(1);
    const int n = 2048;
    const auto h = random_row(rng, n);
    const Key k = quantize(h.data(), n, 7);
    check(k.layer == 7 && k.q.size() == (size_t) n && k.scale > 0.f, "quantize keeps layer, length and a scale");
    check(cosine(k, h.data(), n) > 0.999f, "a key is close to the row it came from");

    std::vector<float> back((size_t) n);
    dequantize(k, back.data());
    float worst = 0.f;
    for (int i = 0; i < n; ++i) worst = std::max(worst, std::fabs(back[(size_t) i] - h[(size_t) i]));
    check(worst <= k.scale * 0.5f + 1e-6f, "dequantize is within half a step");

    const auto other = random_row(rng, n);
    check(std::fabs(cosine(k, other.data(), n)) < 0.1f, "a random row is far from the key");

    std::vector<float> neg(h);
    for (auto& x : neg) x = -x;
    check(cosine(k, neg.data(), n) < -0.999f, "the negated row is opposite");
    check(cosine(k, quantize(neg.data(), n, 7)) < -0.999f, "key against key works the same");

    std::vector<float> zeros((size_t) n, 0.f);
    const Key z = quantize(zeros.data(), n, 0);
    check(z.scale == 0.f && cosine(z, h.data(), n) == 0.f, "a zero row gives a zero key and cosine 0");
    check(cosine(k, zeros.data(), n) == 0.f, "a zero hidden state gives cosine 0");

    check(throws([&] { (void) cosine(k, h.data(), n - 1); }), "lengths must match");
    std::vector<float> bad(h);
    bad[3] = NAN;
    check(throws([&] { (void) quantize(bad.data(), n, 0); }), "NaN is refused");
    check(throws([&] { (void) quantize(h.data(), 0, 0); }), "an empty row is refused");
}

}  // namespace

int main() {
    test_model_id();
    test_keys();
    std::printf("jasosa_test: %d checks passed\n", checks);
    return 0;
}
