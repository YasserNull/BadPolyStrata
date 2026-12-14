// src/poly/nvq2.hpp - NVQ2 routed experts: the 2-bit vector-quantized expert file of the qwen4-phone model pack
// (https://github.com/off-grid-ai/qwen4-phone, file qwen4-experts-nvq2-v3hi.nvq), read and computed on the CPU.
//
// The file, little endian (written here from the format the pack documents; no code of that project is used):
//   char magic[4] = "NVQ2"; u32 version = 1; u32 n_layer; u32 n_expert;
//   n_layer * 3 entries (gate, up, down of each layer): u32 rows; u32 cols; u64 offset; u64 bytes_per_expert
//   at offset: n_expert expert blobs back to back, each = 512 bytes of codebooks + rows rows
//     codebooks: 16 books of [16 int8 coordinate 0][16 int8 coordinate 1]
//     a row, 2 + cols/64 + cols/4 bytes: fp16 D | cols/64 meta bytes (low nibble s, high nibble book) | cols/4 codes
//   weight of 64-chunk c of a row, its code byte j (0..15), book b and scale s (meta byte c):
//     lo = code & 15:  w[64c + j]      = D (s+1) book[b].c0[lo],  w[64c + 16 + j] = D (s+1) book[b].c1[lo]
//     hi = code >> 4:  w[64c + 32 + j] = D (s+1) book[b].c0[hi],  w[64c + 48 + j] = D (s+1) book[b].c1[hi]
//
// The products take activations quantized as ggml's Q8_K does (a scale a 256 values, int8 values); the int sums of
// a 256-value block are exact, so the scalar and the AVX2 products give the same bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace strata::poly {

class Workers;
struct CpuExpert;

/// The engine's type number for an NVQ2 expert matrix.  No GGUF tensor has it: the strata quant table has none
/// (nvq2_type_free() checks), and the loader sets it only for experts read from a .nvq file.
constexpr uint32_t kTypeNVQ2 = 250;
constexpr size_t kNvq2BookBytes = 512;   ///< an expert matrix's 16 codebooks, ahead of its rows
constexpr int kNvq2Chunk = 64;           ///< values a meta byte covers
constexpr int kNvq2ActBlock = 256;       ///< values an activation scale covers

/// Bytes of one row of `cols` inputs.
constexpr size_t nvq2_row_bytes(int64_t cols) { return 2 + (size_t) (cols / 64) + (size_t) (cols / 4); }
/// Bytes of one expert matrix of `rows` x `cols`: its codebooks and its rows.
constexpr size_t nvq2_matrix_bytes(int64_t rows, int64_t cols) {
    return kNvq2BookBytes + (size_t) rows * nvq2_row_bytes(cols);
}
/// Bytes of one quantized activation row of `cols` values: cols int8 values, then cols/256 float scales.
constexpr size_t nvq2_act_bytes(int64_t cols) { return (size_t) cols + (size_t) (cols / 256) * sizeof(float); }

/// True while the strata quant table has no type of kTypeNVQ2's number.
bool nvq2_type_free() noexcept;

/// An .nvq file, mapped read-only for as long as the object lives.  The constructor checks the header and every
/// entry against the file's size and throws std::runtime_error naming what is wrong.
class Nvq2File {
public:
    struct Entry {
        uint32_t rows = 0, cols = 0;
        uint64_t offset = 0, expert_bytes = 0;
    };

    explicit Nvq2File(const std::string& path);
    ~Nvq2File();
    Nvq2File(const Nvq2File&) = delete;
    Nvq2File& operator=(const Nvq2File&) = delete;

    int n_layer() const { return n_layer_; }
    int n_expert() const { return n_expert_; }
    /// which: 0 gate, 1 up, 2 down
    Entry entry(int layer, int which) const;
    /// The first expert's blob of a layer's gate, up or down; the next ones follow it, entry().expert_bytes apart.
    const uint8_t* data(int layer, int which) const { return base_ + entry(layer, which).offset; }
    const uint8_t* base() const { return base_; }
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }
    /// Throws unless every layer's gate and up are n_ff x n_embd and its down n_embd x n_ff.
    void check_shapes(int n_layer, int n_embd, int n_ff) const;

private:
    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    int n_layer_ = 0, n_expert_ = 0;
    const uint8_t* entries_ = nullptr;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
};

/// x (cols values, cols a multiple of 256) quantized into nvq2_act_bytes(cols) bytes at y, as ggml's Q8_K is: each
/// 256 values get d = max / -127 of the value of largest magnitude, and q = round(x / d), ties to even.
void nvq2_quantize_act(const float* x, uint8_t* y, int cols);

/// The weights of a row, as floats (the format's own definition, for tests).
void nvq2_dequant_row(const uint8_t* books, const uint8_t* row, int cols, float* w);

/// One weight row (`row`, of an expert matrix whose codebooks are at `books`) times a quantized activation row.
/// The scalar form is the definition: for each 256-value block, isum = sum over its four chunks of (s+1) times the
/// chunk's int products; acc += scale(block) * isum, block after block; the result is fp16 D * acc.
float nvq2_dot_scalar(const uint8_t* books, const uint8_t* row, int cols, const uint8_t* act);
/// The same row times m activation rows (m <= 8); out[k] has the bits of nvq2_dot_scalar() for act[k].
void nvq2_dot_rows(const uint8_t* books, const uint8_t* row, int cols, int m, const uint8_t* const* act, float* out);
/// Which implementation nvq2_dot_rows() runs: "avx2" or "scalar".
const char* nvq2_isa() noexcept;
/// Tests: 1 forces the scalar products, 0 lets the CPU decide (the default).
void nvq2_force_scalar(bool on) noexcept;

/// cpu_experts() for experts whose gate, up and down are all NVQ2: the same contract (cpu_experts.hpp), each
/// CpuExpert's gate, up and down pointing at its blobs.  Throws if n_embd or n_ff is not a multiple of 256.
void nvq2_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int n_embd, int n_ff, const float* x,
                  float limit, bool gelu, float* out, const std::function<void()>* meanwhile, const uint8_t* late,
                  const std::function<void(int)>* wait, float situ_beta, float situ_lb);

}  // namespace strata::poly
