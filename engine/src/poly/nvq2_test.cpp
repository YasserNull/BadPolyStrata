// src/poly/nvq2_test.cpp - NVQ2 experts (nvq2.hpp) without a model or a GPU: a file written here from the format's
// definition, read back; the products against floats and AVX2 against scalar; cpu_experts() on NVQ2 experts against
// a plain sequential computation of the same steps; and the files the reader must refuse.
//
//   poly_nvq2_test                      the checks
//   poly_nvq2_test --fixture DIR        compare DIR/fixture.nvq's weights with DIR/expected.bin (a list of
//                                       {u32 layer, u32 which, u32 expert, u32 row, cols float32}), written by
//                                       terminal/tools/nvq2_ref.py from the same format: two readers, written apart
#include "nvq2.hpp"

#include "cpu_experts.hpp"

#include "strata/quant/fp16.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++g_fail;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
        }                                                                   \
    } while (0)

std::string tmp_dir() {
    const char* t = std::getenv("TMPDIR");
    return t && *t ? t : "/tmp";
}

void put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}
void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back((uint8_t) (v >> (8 * i)));
}

// one expert matrix: codebooks over the whole int8 range (-128 included), row scales of either sign, any meta byte
std::vector<uint8_t> make_matrix(int rows, int cols, std::mt19937& rng) {
    std::vector<uint8_t> m(nvq2_matrix_bytes(rows, cols));
    std::uniform_int_distribution<int> byte(0, 255);
    for (size_t i = 0; i < kNvq2BookBytes; ++i) m[i] = (uint8_t) byte(rng);
    std::uniform_real_distribution<float> mag(0.0005f, 0.02f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = m.data() + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(cols);
        const float D = (byte(rng) & 1 ? -1.f : 1.f) * mag(rng);
        const uint16_t h = strata::quant::fp32_to_fp16(D);
        std::memcpy(row, &h, 2);
        for (size_t i = 2; i < nvq2_row_bytes(cols); ++i) row[i] = (uint8_t) byte(rng);
    }
    return m;
}

struct Model {
    int n_layer, n_expert, n_embd, n_ff;
    std::vector<uint8_t> bytes;
};

// The file: header, entries, then each (layer, which)'s experts back to back.
Model make_file(int n_layer, int n_expert, int n_embd, int n_ff, std::mt19937& rng) {
    Model m{n_layer, n_expert, n_embd, n_ff, {}};
    std::vector<uint8_t>& b = m.bytes;
    b.insert(b.end(), {'N', 'V', 'Q', '2'});
    put32(b, 1);
    put32(b, (uint32_t) n_layer);
    put32(b, (uint32_t) n_expert);
    uint64_t at = 16 + (uint64_t) n_layer * 3 * 24;
    std::vector<std::vector<uint8_t>> blobs;
    for (int il = 0; il < n_layer; ++il)
        for (int w = 0; w < 3; ++w) {
            const int rows = w == 2 ? n_embd : n_ff, cols = w == 2 ? n_ff : n_embd;
            const uint64_t per = nvq2_matrix_bytes(rows, cols);
            put32(b, (uint32_t) rows);
            put32(b, (uint32_t) cols);
            put64(b, at);
            put64(b, per);
            std::vector<uint8_t> all;
            for (int e = 0; e < n_expert; ++e) {
                const std::vector<uint8_t> one = make_matrix(rows, cols, rng);
                all.insert(all.end(), one.begin(), one.end());
            }
            at += all.size();
            blobs.push_back(std::move(all));
        }
    for (const auto& x : blobs) b.insert(b.end(), x.begin(), x.end());
    return m;
}

std::string write(const std::string& name, const std::vector<uint8_t>& bytes) {
    const std::string path = tmp_dir() + "/poly_nvq2_test_" + name + ".nvq";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    if (!f) throw std::runtime_error("cannot write " + path);
    return path;
}

bool throws_with(const std::function<void()>& fn, const char* what) {
    try {
        fn();
    } catch (const std::exception& e) {
        if (std::strstr(e.what(), what)) return true;
        std::fprintf(stderr, "  threw \"%s\", expected \"%s\"\n", e.what(), what);
        return false;
    }
    std::fprintf(stderr, "  did not throw, expected \"%s\"\n", what);
    return false;
}

std::vector<float> random_x(int n, std::mt19937& rng, float scale = 1.f) {
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> x((size_t) n);
    for (float& v : x) v = nd(rng);
    return x;
}

void test_type() { CHECK(nvq2_type_free(), "the quant table now has a type %u", kTypeNVQ2); }

void test_file(std::mt19937& rng) {
    const Model m = make_file(2, 3, 512, 256, rng);
    const std::string path = write("ok", m.bytes);
    Nvq2File f(path);
    CHECK(f.n_layer() == 2 && f.n_expert() == 3, "%d layers, %d experts", f.n_layer(), f.n_expert());
    uint64_t at = 16 + 2 * 3 * 24;
    for (int il = 0; il < 2; ++il)
        for (int w = 0; w < 3; ++w) {
            const Nvq2File::Entry e = f.entry(il, w);
            const uint32_t rows = w == 2 ? 512 : 256, cols = w == 2 ? 256 : 512;
            CHECK(e.rows == rows && e.cols == cols, "layer %d/%d is %u x %u", il, w, e.rows, e.cols);
            CHECK(e.offset == at, "layer %d/%d at %llu, expected %llu", il, w, (unsigned long long) e.offset,
                  (unsigned long long) at);
            CHECK(f.data(il, w) == f.base() + at, "data pointer of %d/%d", il, w);
            CHECK(std::memcmp(f.data(il, w), m.bytes.data() + at, 3 * e.expert_bytes) == 0, "bytes of %d/%d", il, w);
            at += 3 * e.expert_bytes;
        }
    f.check_shapes(2, 512, 256);
    f.check_shapes(1, 512, 256);
    CHECK(throws_with([&] { f.check_shapes(3, 512, 256); }, "has experts for 2 layers"), "more layers");
    CHECK(throws_with([&] { f.check_shapes(2, 256, 512); }, "the model needs"), "swapped shapes");
    CHECK(throws_with([&] { f.entry(2, 0); }, "NVQ2 entry"), "entry out of range");
}

void test_bad_files(std::mt19937& rng) {
    const Model good = make_file(1, 2, 256, 256, rng);
    auto bad = [&](const char* name, const std::function<void(std::vector<uint8_t>&)>& edit, const char* what) {
        std::vector<uint8_t> b = good.bytes;
        edit(b);
        const std::string path = write(name, b);
        CHECK(throws_with([&] { Nvq2File f(path); }, what), "%s", name);
    };
    bad("magic", [](std::vector<uint8_t>& b) { b[3] = '3'; }, "not an NVQ2 file");
    bad("version", [](std::vector<uint8_t>& b) { b[4] = 2; }, "NVQ2 version 2");
    bad("short", [](std::vector<uint8_t>& b) { b.resize(10); }, "too short for an NVQ2 header");
    bad("table", [](std::vector<uint8_t>& b) { b.resize(40); }, "layers' entries");
    bad("layers", [](std::vector<uint8_t>& b) { std::memset(b.data() + 8, 0, 4); }, "bad layer count");
    bad("experts", [](std::vector<uint8_t>& b) { std::memset(b.data() + 12, 0, 4); }, "bad expert count");
    bad("cols", [](std::vector<uint8_t>& b) { b[16 + 4] = 64; b[16 + 5] = 0; }, "whole number of 256");
    bad("bytes", [](std::vector<uint8_t>& b) { b[16 + 16] ^= 1; }, "bytes an expert");
    bad("truncated", [](std::vector<uint8_t>& b) { b.resize(b.size() - 1); }, "do not fit the file");
    bad("offset", [](std::vector<uint8_t>& b) { b[16 + 8 + 7] = 0x40; }, "do not fit the file");
    CHECK(throws_with([&] { Nvq2File f(tmp_dir() + "/poly_nvq2_test_missing_file.nvq"); }, "cannot open"),
          "missing file");
}

void test_quantize(std::mt19937& rng) {
    const int n = 512;
    std::vector<float> x = random_x(n, rng, 3.f);
    x[300] = -50.f;   // block 1's largest magnitude, negative
    std::vector<uint8_t> a(nvq2_act_bytes(n));
    nvq2_quantize_act(x.data(), a.data(), n);
    const int8_t* q = (const int8_t*) a.data();
    float d[2];
    std::memcpy(d, a.data() + n, sizeof d);
    CHECK(q[300] == -127, "largest value's code %d", q[300]);
    CHECK(d[1] > 0.f && std::fabs(d[1] - 50.f / 127.f) < 1e-6f, "block 1 scale %g", d[1]);
    for (int i = 0; i < n; ++i) {
        const float back = q[i] * d[i / 256];
        CHECK(std::fabs(back - x[i]) <= 0.5f * std::fabs(d[i / 256]) * 1.0001f, "value %d: %g back %g", i, x[i], back);
    }
    std::vector<float> z((size_t) n, 0.f);
    nvq2_quantize_act(z.data(), a.data(), n);
    std::memcpy(d, a.data() + n, sizeof d);
    CHECK(d[0] == 0.f && d[1] == 0.f && q[0] == 0, "zero block");
}

void test_dot(std::mt19937& rng) {
    for (int cols : {256, 512, 2048}) {
        const int rows = 24;
        const std::vector<uint8_t> mat = make_matrix(rows, cols, rng);
        std::vector<std::vector<uint8_t>> acts(8, std::vector<uint8_t>(nvq2_act_bytes(cols)));
        std::vector<std::vector<float>> xdq(8);
        for (int k = 0; k < 8; ++k) {
            std::vector<float> x = random_x(cols, rng);
            if (k == 3) std::fill(x.begin(), x.begin() + 256, 0.f);   // a block of zeros: scale 0
            nvq2_quantize_act(x.data(), acts[(size_t) k].data(), cols);
            const int8_t* q = (const int8_t*) acts[(size_t) k].data();
            float d[8];
            std::memcpy(d, acts[(size_t) k].data() + cols, (size_t) (cols / 256) * sizeof(float));
            xdq[(size_t) k].resize((size_t) cols);
            for (int i = 0; i < cols; ++i) xdq[(size_t) k][(size_t) i] = q[i] * d[i / 256];
        }
        const uint8_t* ap[8];
        for (int k = 0; k < 8; ++k) ap[k] = acts[(size_t) k].data();
        std::vector<float> w((size_t) cols);
        for (int r = 0; r < rows; ++r) {
            const uint8_t* row = mat.data() + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(cols);
            nvq2_dequant_row(mat.data(), row, cols, w.data());
            for (int k = 0; k < 8; ++k) {
                double ref = 0, mag = 0;
                for (int i = 0; i < cols; ++i) {
                    ref += (double) w[(size_t) i] * xdq[(size_t) k][(size_t) i];
                    mag += std::fabs((double) w[(size_t) i] * xdq[(size_t) k][(size_t) i]);
                }
                const float s = nvq2_dot_scalar(mat.data(), row, cols, ap[k]);
                CHECK(std::fabs(s - ref) <= 1e-5 * mag + 1e-30, "cols %d row %d act %d: %.9g vs %.9g", cols, r, k, s,
                      ref);
            }
            for (int m = 1; m <= 8; ++m) {
                float out[8];
                nvq2_dot_rows(mat.data(), row, cols, m, ap, out);
                for (int k = 0; k < m; ++k) {
                    const float s = nvq2_dot_scalar(mat.data(), row, cols, ap[k]);
                    CHECK(std::memcmp(&s, &out[k], 4) == 0, "%s cols %d row %d m %d act %d: %.9g vs scalar %.9g",
                          nvq2_isa(), cols, r, m, k, out[k], s);
                }
            }
        }
    }
    // the largest int products: every weight -128 (code 0 of a book that is all -128) against activations of 127
    const int cols = 256;
    std::vector<uint8_t> mat(nvq2_matrix_bytes(1, cols), 0);
    std::memset(mat.data(), 0x80, kNvq2BookBytes);
    uint8_t* row = mat.data() + kNvq2BookBytes;
    const uint16_t one = strata::quant::fp32_to_fp16(1.f);
    std::memcpy(row, &one, 2);
    for (int c = 0; c < cols / 64; ++c) row[2 + c] = 0x0F;   // book 0, scale 16
    // the first value is the block's largest and gets -127 (Q8_K's rule), the others the opposite sign, +127
    std::vector<float> x((size_t) cols, -1.f);
    x[0] = 1.f;
    std::vector<uint8_t> a(nvq2_act_bytes(cols));
    nvq2_quantize_act(x.data(), a.data(), cols);
    CHECK(((const int8_t*) a.data())[0] == -127 && ((const int8_t*) a.data())[1] == 127, "activation codes %d %d",
          ((const int8_t*) a.data())[0], ((const int8_t*) a.data())[1]);
    const uint8_t* ap = a.data();
    float out = 0;
    nvq2_dot_rows(mat.data(), row, cols, 1, &ap, &out);
    const float s = nvq2_dot_scalar(mat.data(), row, cols, a.data());
    const double want = -128.0 * 16 * (1.0 - (cols - 1));   // every weight -128 * 16, the values 1 and then -1
    CHECK(std::memcmp(&s, &out, 4) == 0 && std::fabs(s - want) <= 1e-3 * std::fabs(want), "extremes: %s %.9g, scalar %.9g, want %g",
          nvq2_isa(), out, s, want);
}

float act_fn(float g, float u, float limit, bool gelu, float beta, float lb) {
    if (beta > 0.f) {
        if (lb > 0.f) u = lb * std::tanh(u / lb);
        return beta * std::tanh(g / beta) / (1.f + std::exp(-g)) * u;
    }
    if (gelu) return 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * u;
    g = std::min(g, limit);
    u = std::clamp(u, -limit, limit);
    return g / (1.f + std::exp(-g)) * u;
}

// The experts, one use after another, by the same steps cpu_experts() takes for NVQ2.
std::vector<float> sequential(const std::vector<CpuExpert>& ex, int rows, int n_embd, int n_ff, const std::vector<float>& x,
                              float limit, bool gelu, float beta, float lb) {
    std::vector<float> out((size_t) rows * n_embd, 0.f);
    std::vector<uint8_t> a(nvq2_act_bytes(n_embd)), hq(nvq2_act_bytes(n_ff));
    std::vector<float> h((size_t) n_ff);
    std::vector<std::vector<float>> val(ex.size(), std::vector<float>((size_t) n_embd));
    for (size_t j = 0; j < ex.size(); ++j) {
        const CpuExpert& e = ex[j];
        nvq2_quantize_act(x.data() + (size_t) e.row * n_embd, a.data(), n_embd);
        for (int r = 0; r < n_ff; ++r) {
            const float g = nvq2_dot_scalar(e.gate, e.gate + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(n_embd), n_embd,
                                            a.data()) * e.gate_scale;
            const float u = nvq2_dot_scalar(e.up, e.up + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(n_embd), n_embd,
                                            a.data()) * e.up_scale;
            h[(size_t) r] = act_fn(g, u, limit, gelu, beta, lb);
        }
        nvq2_quantize_act(h.data(), hq.data(), n_ff);
        for (int r = 0; r < n_embd; ++r)
            val[j][(size_t) r] =
                nvq2_dot_scalar(e.down, e.down + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(n_ff), n_ff, hq.data());
    }
    for (int r = 0; r < n_embd; ++r) {
        size_t j = 0;
        for (int row = 0; row < rows; ++row) {
            float acc = 0.f;
            for (; j < ex.size() && ex[j].row == row; ++j) acc += ex[j].weight * val[j][(size_t) r];
            out[(size_t) row * n_embd + r] = acc;
        }
    }
    return out;
}

// The experts in floats: the weights dequantized, activations not quantized.  Close to the quantized result, not
// equal: it catches a gate read as an up, a row read from the wrong place, a token's sum in the wrong row.
std::vector<float> in_floats(const std::vector<CpuExpert>& ex, int rows, int n_embd, int n_ff, const std::vector<float>& x) {
    std::vector<float> out((size_t) rows * n_embd, 0.f), w((size_t) std::max(n_embd, n_ff)), h((size_t) n_ff);
    for (const CpuExpert& e : ex) {
        const float* xt = x.data() + (size_t) e.row * n_embd;
        for (int r = 0; r < n_ff; ++r) {
            double g = 0, u = 0;
            nvq2_dequant_row(e.gate, e.gate + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(n_embd), n_embd, w.data());
            for (int i = 0; i < n_embd; ++i) g += (double) w[(size_t) i] * xt[i];
            nvq2_dequant_row(e.up, e.up + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(n_embd), n_embd, w.data());
            for (int i = 0; i < n_embd; ++i) u += (double) w[(size_t) i] * xt[i];
            h[(size_t) r] = (float) (g / (1.0 + std::exp(-g)) * u);
        }
        for (int r = 0; r < n_embd; ++r) {
            double o = 0;
            nvq2_dequant_row(e.down, e.down + kNvq2BookBytes + (size_t) r * nvq2_row_bytes(n_ff), n_ff, w.data());
            for (int i = 0; i < n_ff; ++i) o += (double) w[(size_t) i] * h[(size_t) i];
            out[(size_t) e.row * n_embd + r] += e.weight * (float) o;
        }
    }
    return out;
}

void test_experts(std::mt19937& rng) {
    const int n_layer = 1, n_expert = 5, n_embd = 512, n_ff = 256;
    const Model m = make_file(n_layer, n_expert, n_embd, n_ff, rng);
    const std::string path = write("experts", m.bytes);
    const Nvq2File f(path);
    auto expert = [&](int e, float weight, int row) {
        CpuExpert c{};
        c.gate = f.data(0, 0) + (size_t) e * f.entry(0, 0).expert_bytes;
        c.up = f.data(0, 1) + (size_t) e * f.entry(0, 1).expert_bytes;
        c.down = f.data(0, 2) + (size_t) e * f.entry(0, 2).expert_bytes;
        c.weight = weight;
        c.row = row;
        return c;
    };
    // three tokens; expert 1 is used by all of them, token 2 has three experts, an expert up to 9 times (two calls
    // of the 8-use products)
    std::vector<CpuExpert> ex = {expert(1, 0.5f, 0), expert(3, 0.3f, 0), expert(1, 0.6f, 1), expert(0, 0.2f, 1),
                                 expert(4, 0.4f, 2), expert(1, 0.1f, 2), expert(2, 0.25f, 2)};
    const int rows = 3;
    const std::vector<float> x = random_x(rows * n_embd, rng, 0.5f);
    const float limit = INFINITY;

    for (int threads : {1, 3, 8}) {
        Workers workers(threads);
        for (const bool scalar : {false, true}) {
            nvq2_force_scalar(scalar);
            std::vector<float> out((size_t) rows * n_embd, -7.f);
            cpu_experts(workers, ex.data(), (int) ex.size(), rows, (int) kTypeNVQ2, (int) kTypeNVQ2, (int) kTypeNVQ2,
                        n_embd, n_ff, x.data(), limit, false, out.data());
            const std::vector<float> want = sequential(ex, rows, n_embd, n_ff, x, limit, false, 0.f, 0.f);
            CHECK(std::memcmp(out.data(), want.data(), out.size() * 4) == 0, "threads %d %s: not the sequential bits",
                  threads, scalar ? "scalar" : nvq2_isa());
            const std::vector<float> fl = in_floats(ex, rows, n_embd, n_ff, x);
            double err = 0, mag = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                err += (out[i] - fl[i]) * (double) (out[i] - fl[i]);
                mag += fl[i] * (double) fl[i];
            }
            CHECK(mag > 0 && std::sqrt(err / mag) < 0.03, "threads %d: %.4f relative to the float experts", threads,
                  std::sqrt(err / std::max(mag, 1e-30)));
        }
        nvq2_force_scalar(false);
    }

    // late experts, the call's other work, the activation forms, and a clamp that bites
    Workers workers(4);
    std::vector<uint8_t> late(ex.size(), 0);
    late[1] = late[4] = 1;   // experts 3 and 4
    std::atomic<int> waits{0}, meanwhiles{0};
    std::vector<std::atomic<int>> waited(ex.size());
    const std::function<void(int)> wait = [&](int j) {
        CHECK(late[(size_t) j], "waited for %d, which is not late", j);
        waited[(size_t) j].fetch_add(1);
        waits.fetch_add(1);
    };
    const std::function<void()> meanwhile = [&] { meanwhiles.fetch_add(1); };
    struct Form {
        float limit;
        bool gelu;
        float beta, lb;
    };
    for (const Form& fm : {Form{INFINITY, false, 0.f, 0.f}, Form{0.05f, false, 0.f, 0.f}, Form{INFINITY, true, 0.f, 0.f},
                           Form{INFINITY, false, 1.5f, 0.f}, Form{INFINITY, false, 1.5f, 0.7f}}) {
        waits = 0;
        meanwhiles = 0;
        for (auto& w : waited) w = 0;
        std::vector<float> out((size_t) rows * n_embd, -7.f);
        cpu_experts(workers, ex.data(), (int) ex.size(), rows, (int) kTypeNVQ2, (int) kTypeNVQ2, (int) kTypeNVQ2, n_embd,
                    n_ff, x.data(), fm.limit, fm.gelu, out.data(), &meanwhile, late.data(), &wait, fm.beta, fm.lb);
        const std::vector<float> want = sequential(ex, rows, n_embd, n_ff, x, fm.limit, fm.gelu, fm.beta, fm.lb);
        CHECK(std::memcmp(out.data(), want.data(), out.size() * 4) == 0, "form limit %g gelu %d beta %g lb %g", fm.limit,
              (int) fm.gelu, fm.beta, fm.lb);
        CHECK(meanwhiles.load() == 1, "meanwhile ran %d times", meanwhiles.load());
        CHECK(waited[1].load() > 0 && waited[4].load() > 0, "late experts not waited for");
    }

    // no uses: every row is zero, and the call's other work still runs once
    {
        meanwhiles = 0;
        std::vector<float> out((size_t) rows * n_embd, -7.f);
        cpu_experts(workers, ex.data(), 0, rows, (int) kTypeNVQ2, (int) kTypeNVQ2, (int) kTypeNVQ2, n_embd, n_ff, x.data(),
                    limit, false, out.data(), &meanwhile);
        bool zero = true;
        for (float v : out) zero = zero && v == 0.f;
        CHECK(zero && meanwhiles.load() == 1, "no uses: zero %d, meanwhile %d", (int) zero, meanwhiles.load());
    }
    // NVQ2 with another type is refused
    {
        std::vector<float> out((size_t) rows * n_embd);
        CHECK(throws_with([&] {
                  cpu_experts(workers, ex.data(), (int) ex.size(), rows, (int) kTypeNVQ2, 12, (int) kTypeNVQ2, n_embd,
                              n_ff, x.data(), limit, false, out.data());
              }, "NVQ2"),
              "mixed types");
    }
    std::string err;
    CHECK(cpu_expert_types_ok((int) kTypeNVQ2, (int) kTypeNVQ2, n_embd, n_ff, err), "types refused: %s", err.c_str());
    CHECK(!cpu_expert_types_ok((int) kTypeNVQ2, (int) kTypeNVQ2, 320, n_ff, err), "320 inputs taken");
}

int fixture(const std::string& dir) {
    const Nvq2File f(dir + "/fixture.nvq");
    std::ifstream in(dir + "/expected.bin", std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + dir + "/expected.bin");
    int rows_checked = 0;
    while (true) {
        uint32_t head[4];
        if (!in.read((char*) head, sizeof head)) break;
        const Nvq2File::Entry e = f.entry((int) head[0], (int) head[1]);
        std::vector<float> want(e.cols), got(e.cols);
        if (!in.read((char*) want.data(), (std::streamsize) (want.size() * 4)))
            throw std::runtime_error("expected.bin ends inside a row");
        const uint8_t* blob = f.data((int) head[0], (int) head[1]) + (size_t) head[2] * e.expert_bytes;
        nvq2_dequant_row(blob, blob + kNvq2BookBytes + (size_t) head[3] * nvq2_row_bytes(e.cols), (int) e.cols, got.data());
        CHECK(std::memcmp(want.data(), got.data(), want.size() * 4) == 0, "layer %u which %u expert %u row %u", head[0],
              head[1], head[2], head[3]);
        ++rows_checked;
    }
    std::printf("poly_nvq2_test --fixture: %d rows, %s\n", rows_checked, g_fail ? "FAILED" : "same bits");
    return g_fail || rows_checked == 0 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "--fixture") return fixture(argv[2]);
        std::mt19937 rng(20261214);
        test_type();
        test_file(rng);
        test_bad_files(rng);
        test_quantize(rng);
        test_dot(rng);
        test_experts(rng);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("poly_nvq2_test: %s (products: %s)\n", g_fail ? "FAILED" : "passed", nvq2_isa());
    return g_fail ? 1 : 0;
}
