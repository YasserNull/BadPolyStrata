// src/poly/nvq2.cpp - see the header.  Built with floating-point contraction off (cmake/strata_poly.cmake), as
// nvq2_avx2.cpp is: an FMA in one and not the other would change the last bit of a product.
#include "nvq2.hpp"

#include "cpu_experts.hpp"

#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::poly {

#ifdef STRATA_POLY_HAVE_NVQ2_AVX2
namespace detail {
void nvq2_dot_rows_avx2(const uint8_t* books, const uint8_t* row, int cols, int m, const uint8_t* const* act,
                        float* out);
}  // namespace detail
#endif

namespace {

constexpr uint32_t kMagic = 0x3251564Eu;   // "NVQ2" read as a little-endian u32
constexpr size_t kHeader = 16, kEntry = 24;
constexpr int kMaxUses = 8;                // activation rows one nvq2_dot_rows() call takes
constexpr int kGuRowsPerTask = 32;
constexpr int kDownRowsPerTask = 16;

std::atomic<bool> g_force_scalar{false};

uint32_t rd32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
uint64_t rd64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
float row_scale(const uint8_t* row) {
    uint16_t h;
    std::memcpy(&h, row, 2);
    return quant::fp16_to_fp32(h);
}
bool use_avx2() noexcept {
#ifdef STRATA_POLY_HAVE_NVQ2_AVX2
    static const bool ok = quant::isa_ok(quant::Isa::Avx2);
    return ok && !g_force_scalar.load(std::memory_order_relaxed);
#else
    return false;
#endif
}

}  // namespace

bool nvq2_type_free() noexcept { return quant::type_info((int) kTypeNVQ2) == nullptr; }

Nvq2File::Nvq2File(const std::string& path) : path_(path) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open the NVQ2 experts file " + path);
    file_ = h;
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li)) {
        CloseHandle(h);
        throw std::runtime_error("cannot read the size of " + path);
    }
    size_ = (uint64_t) li.QuadPart;
    if (size_ >= kHeader) {
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) {
            CloseHandle(h);
            throw std::runtime_error("CreateFileMapping failed for " + path);
        }
        map_ = m;
        base_ = (const uint8_t*) MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!base_) {
            CloseHandle(m);
            CloseHandle(h);
            throw std::runtime_error("MapViewOfFile failed for " + path);
        }
    }
#else
    fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("cannot open the NVQ2 experts file " + path);
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
        ::close(fd_);
        throw std::runtime_error("cannot read the size of " + path);
    }
    size_ = (uint64_t) st.st_size;
    if (size_ >= kHeader) {
        void* p = mmap(nullptr, (size_t) size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            throw std::runtime_error("mmap failed for " + path);
        }
        base_ = (const uint8_t*) p;
    }
#endif
    // Every check below throws after the mapping is made: the destructor does not run for a constructor that
    // throws, so the mapping is let go of here first.
    const auto fail = [&](const std::string& what) {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (map_) CloseHandle((HANDLE) map_);
        CloseHandle((HANDLE) file_);
#else
        if (base_) munmap((void*) base_, (size_t) size_);
        ::close(fd_);
#endif
        base_ = nullptr;
        throw std::runtime_error(path + ": " + what);
    };
    if (size_ < kHeader) fail("too short for an NVQ2 header (" + std::to_string(size_) + " bytes)");
    if (rd32(base_) != kMagic) fail("not an NVQ2 file (its first bytes are not \"NVQ2\")");
    const uint32_t version = rd32(base_ + 4), n_layer = rd32(base_ + 8), n_expert = rd32(base_ + 12);
    if (version != 1) fail("NVQ2 version " + std::to_string(version) + ", this reader takes version 1");
    if (n_layer == 0 || n_layer > 4096) fail("bad layer count " + std::to_string(n_layer));
    if (n_expert == 0 || n_expert > 65536) fail("bad expert count " + std::to_string(n_expert));
    const uint64_t table = kHeader + (uint64_t) n_layer * 3 * kEntry;
    if (size_ < table) fail("too short for its " + std::to_string(n_layer) + " layers' entries");
    n_layer_ = (int) n_layer;
    n_expert_ = (int) n_expert;
    entries_ = base_ + kHeader;
    static const char* kWhich[3] = {"gate", "up", "down"};
    for (int il = 0; il < n_layer_; ++il)
        for (int w = 0; w < 3; ++w) {
            const Entry e = entry(il, w);
            const std::string at = "layer " + std::to_string(il) + " " + kWhich[w] + ": ";
            if (e.rows == 0 || e.cols == 0 || e.cols % kNvq2ActBlock != 0)
                fail(at + std::to_string(e.rows) + " x " + std::to_string(e.cols) +
                     " (the inputs must be a whole number of 256)");
            if (e.expert_bytes != nvq2_matrix_bytes(e.rows, e.cols))
                fail(at + std::to_string(e.expert_bytes) + " bytes an expert, the format gives " +
                     std::to_string(nvq2_matrix_bytes(e.rows, e.cols)));
            if (e.offset < table || e.offset > size_ || (size_ - e.offset) / e.expert_bytes < (uint64_t) n_expert)
                fail(at + "its experts at " + std::to_string(e.offset) + " do not fit the file's " +
                     std::to_string(size_) + " bytes");
        }
}

Nvq2File::~Nvq2File() {
#ifdef _WIN32
    if (base_) UnmapViewOfFile(base_);
    if (map_) CloseHandle((HANDLE) map_);
    if (file_) CloseHandle((HANDLE) file_);
#else
    if (base_) munmap((void*) base_, (size_t) size_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

Nvq2File::Entry Nvq2File::entry(int layer, int which) const {
    if (layer < 0 || layer >= n_layer_ || which < 0 || which > 2)
        throw std::out_of_range("NVQ2 entry " + std::to_string(layer) + "/" + std::to_string(which));
    // read byte by byte: an entry's u64s sit 8 bytes into a 24-byte record, not always aligned
    Entry e;
    const uint8_t* p = entries_ + ((size_t) layer * 3 + (size_t) which) * kEntry;
    e.rows = rd32(p);
    e.cols = rd32(p + 4);
    e.offset = rd64(p + 8);
    e.expert_bytes = rd64(p + 16);
    return e;
}

void Nvq2File::check_shapes(int n_layer, int n_embd, int n_ff) const {
    if (n_layer > n_layer_)
        throw std::runtime_error(path_ + " has experts for " + std::to_string(n_layer_) + " layers, the model has " +
                                 std::to_string(n_layer));
    static const char* kWhich[3] = {"gate", "up", "down"};
    for (int il = 0; il < n_layer; ++il)
        for (int w = 0; w < 3; ++w) {
            const Entry e = entry(il, w);
            const uint32_t rows = w == 2 ? (uint32_t) n_embd : (uint32_t) n_ff;
            const uint32_t cols = w == 2 ? (uint32_t) n_ff : (uint32_t) n_embd;
            if (e.rows != rows || e.cols != cols)
                throw std::runtime_error(path_ + ": layer " + std::to_string(il) + " " + kWhich[w] + " is " +
                                         std::to_string(e.rows) + " x " + std::to_string(e.cols) +
                                         ", the model needs " + std::to_string(rows) + " x " + std::to_string(cols));
        }
}

void nvq2_quantize_act(const float* x, uint8_t* y, int cols) {
    int8_t* q = (int8_t*) y;
    float* d = (float*) (void*) (y + cols);
    for (int b = 0; b < cols / kNvq2ActBlock; ++b) {
        const float* xb = x + (size_t) b * kNvq2ActBlock;
        int8_t* qb = q + (size_t) b * kNvq2ActBlock;
        float amax = 0.f, max = 0.f;
        for (int j = 0; j < kNvq2ActBlock; ++j) {
            const float ax = std::fabs(xb[j]);
            if (ax > amax) {
                amax = ax;
                max = xb[j];
            }
        }
        if (amax == 0.f) {
            std::memset(qb, 0, kNvq2ActBlock);
            std::memcpy(d + b, &amax, sizeof(float));
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < kNvq2ActBlock; ++j) {
            const float v = std::nearbyint(iscale * xb[j]);
            qb[j] = (int8_t) std::min(127.f, std::max(-127.f, v));
        }
        const float scale = 1.f / iscale;
        std::memcpy(d + b, &scale, sizeof(float));
    }
}

void nvq2_dequant_row(const uint8_t* books, const uint8_t* row, int cols, float* w) {
    const int nch = cols / kNvq2Chunk;
    const float D = row_scale(row);
    const uint8_t* meta = row + 2;
    const uint8_t* codes = row + 2 + nch;
    for (int c = 0; c < nch; ++c) {
        const float s = (float) ((meta[c] & 15) + 1);
        const int8_t* c0 = (const int8_t*) books + 32 * (meta[c] >> 4);
        const int8_t* c1 = c0 + 16;
        float* wc = w + (size_t) c * kNvq2Chunk;
        for (int j = 0; j < 16; ++j) {
            const int lo = codes[16 * c + j] & 15, hi = codes[16 * c + j] >> 4;
            wc[j] = D * s * (float) c0[lo];
            wc[16 + j] = D * s * (float) c1[lo];
            wc[32 + j] = D * s * (float) c0[hi];
            wc[48 + j] = D * s * (float) c1[hi];
        }
    }
}

float nvq2_dot_scalar(const uint8_t* books, const uint8_t* row, int cols, const uint8_t* act) {
    const int nch = cols / kNvq2Chunk;
    const uint8_t* meta = row + 2;
    const uint8_t* codes = row + 2 + nch;
    const int8_t* q = (const int8_t*) act;
    const uint8_t* dp = act + cols;
    float acc = 0.f;
    for (int b = 0; b < cols / kNvq2ActBlock; ++b) {
        int32_t isum = 0;
        for (int c = 4 * b; c < 4 * b + 4; ++c) {
            const int s = (meta[c] & 15) + 1;
            const int8_t* c0 = (const int8_t*) books + 32 * (meta[c] >> 4);
            const int8_t* c1 = c0 + 16;
            const int8_t* qc = q + (size_t) c * kNvq2Chunk;
            int32_t csum = 0;
            for (int j = 0; j < 16; ++j) {
                const int lo = codes[16 * c + j] & 15, hi = codes[16 * c + j] >> 4;
                csum += c0[lo] * qc[j] + c1[lo] * qc[16 + j] + c0[hi] * qc[32 + j] + c1[hi] * qc[48 + j];
            }
            isum += s * csum;
        }
        float d;
        std::memcpy(&d, dp + 4 * (size_t) b, sizeof(float));
        acc += d * (float) isum;
    }
    return row_scale(row) * acc;
}

void nvq2_dot_rows(const uint8_t* books, const uint8_t* row, int cols, int m, const uint8_t* const* act, float* out) {
    if (m < 1 || m > kMaxUses) throw std::invalid_argument("nvq2_dot_rows: 1 to 8 activation rows");
#ifdef STRATA_POLY_HAVE_NVQ2_AVX2
    if (use_avx2()) {
        detail::nvq2_dot_rows_avx2(books, row, cols, m, act, out);
        return;
    }
#endif
    for (int k = 0; k < m; ++k) out[k] = nvq2_dot_scalar(books, row, cols, act[k]);
}

const char* nvq2_isa() noexcept { return use_avx2() ? "avx2" : "scalar"; }

void nvq2_force_scalar(bool on) noexcept { g_force_scalar.store(on, std::memory_order_relaxed); }

void nvq2_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int n_embd, int n_ff, const float* x,
                  float limit, bool gelu, float* out, const std::function<void()>* meanwhile, const uint8_t* late,
                  const std::function<void(int)>* wait, float situ_beta, float situ_lb) {
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kNvq2ActBlock != 0 || n_ff % kNvq2ActBlock != 0)
        throw std::runtime_error("NVQ2 experts need n_embd and n_ff in whole 256s, not " + std::to_string(n_embd) +
                                 " and " + std::to_string(n_ff));
    if (late && !wait) throw std::invalid_argument("nvq2_experts: late experts without a wait");
    const size_t gu_row = nvq2_row_bytes(n_embd), d_row = nvq2_row_bytes(n_ff);
    const size_t a_bytes = nvq2_act_bytes(n_embd), h_bytes = nvq2_act_bytes(n_ff);

    // the caller's buffers, which the workers reach through the pointers below
    static thread_local std::vector<uint8_t> act, hq;
    static thread_local std::vector<float> h;
    static thread_local std::vector<int> by, run, order;
    act.resize((size_t) rows * a_bytes);
    hq.resize((size_t) n * h_bytes);
    h.resize((size_t) n * n_ff);
    for (int t = 0; t < rows; ++t) nvq2_quantize_act(x + (size_t) t * n_embd, act.data() + (size_t) t * a_bytes, n_embd);

    // an expert's uses next to each other (by), where each one's run starts (run), late experts' runs last (order)
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    const uint8_t* actp = act.data();
    uint8_t* hqp = hq.data();
    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    const int gu_tasks = n_ff / kGuRowsPerTask;
    std::vector<std::atomic<int>> left((size_t) std::max(n_run, 1));
    for (int u = 0; u < n_run; ++u) left[(size_t) u].store(gu_tasks, std::memory_order_relaxed);
    const int first = meanwhile ? 1 : 0;

    workers.run(first + n_run * gu_tasks, [&](int t) {
        if (t < first) {
            (*meanwhile)();
            return;
        }
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * kGuRowsPerTask, r1 = r0 + kGuRowsPerTask;
        const uint8_t* g_rows = e.gate + kNvq2BookBytes;
        const uint8_t* u_rows = e.up + kNvq2BookBytes;
        for (int i = i0; i < i1; i += kMaxUses) {
            const int m = std::min(kMaxUses, i1 - i);
            const uint8_t* a[kMaxUses];
            for (int k = 0; k < m; ++k) a[k] = actp + (size_t) experts[byp[i + k]].row * a_bytes;
            for (int r = r0; r < r1; ++r) {
                float g[kMaxUses], uv[kMaxUses];
                nvq2_dot_rows(e.gate, g_rows + (size_t) r * gu_row, n_embd, m, a, g);
                nvq2_dot_rows(e.up, u_rows + (size_t) r * gu_row, n_embd, m, a, uv);
                for (int k = 0; k < m; ++k) {
                    float gk = g[k] * e.gate_scale, uk = uv[k] * e.up_scale;
                    float& dst = hp[(size_t) byp[i + k] * n_ff + r];
                    if (situ_beta > 0.f) {
                        if (situ_lb > 0.f) uk = situ_lb * std::tanh(uk / situ_lb);
                        dst = situ_beta * std::tanh(gk / situ_beta) / (1.f + std::exp(-gk)) * uk;
                    } else if (gelu) {
                        dst = 0.5f * gk * (1.f + std::tanh(0.7978845608f * gk * (1.f + 0.044715f * gk * gk))) * uk;
                    } else {
                        gk = std::min(gk, limit);
                        uk = std::clamp(uk, -limit, limit);
                        dst = gk / (1.f + std::exp(-gk)) * uk;
                    }
                }
            }
        }
        // the last task of the run sees the others' rows (release by each, acquire by the last) and quantizes them
        if (left[(size_t) u].fetch_sub(1, std::memory_order_acq_rel) == 1)
            for (int i = i0; i < i1; ++i)
                nvq2_quantize_act(hp + (size_t) byp[i] * n_ff, hqp + (size_t) byp[i] * h_bytes, n_ff);
    });

    const int d_tasks = n_embd / kDownRowsPerTask;
    workers.run(d_tasks, [&](int t) {
        const int r0 = t * kDownRowsPerTask, r1 = r0 + kDownRowsPerTask;
        static thread_local std::vector<float> one;   // an output value of every use across this task's rows
        one.resize((size_t) kDownRowsPerTask * (size_t) std::max(n, 1));
        for (int u = 0; u < n_run; ++u) {
            const int i0 = runp[u], i1 = runp[u + 1];
            const CpuExpert& e = experts[byp[i0]];
            const uint8_t* d_rows = e.down + kNvq2BookBytes;
            for (int i = i0; i < i1; i += kMaxUses) {
                const int m = std::min(kMaxUses, i1 - i);
                const uint8_t* a[kMaxUses];
                for (int k = 0; k < m; ++k) a[k] = hqp + (size_t) byp[i + k] * h_bytes;
                for (int r = r0; r < r1; ++r) {
                    float o[kMaxUses];
                    nvq2_dot_rows(e.down, d_rows + (size_t) r * d_row, n_ff, m, a, o);
                    for (int k = 0; k < m; ++k) one[(size_t) (r - r0) * n + (size_t) byp[i + k]] = o[k];
                }
            }
        }
        // a token's sum in the order its experts were given: the order it has in a call of its own
        for (int q = 0; q < r1 - r0; ++q) {
            const float* s = one.data() + (size_t) q * n;
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r0 + q] = acc;
            }
        }
    });
}

}  // namespace strata::poly
