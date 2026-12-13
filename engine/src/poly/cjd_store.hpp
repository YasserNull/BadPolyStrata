// src/poly/cjd_store.hpp - opt-in cross-chat guess store (--cjd-store FILE).
//
// Tokens the model wrote and the target kept, from earlier requests of this run and (through FILE) earlier runs.
// When the in-chat lookup has nothing, the store proposes what followed the longest earlier match of the live
// sequence's last tokens (at least `min_match` of them).  Its guesses go through the normal verify window, so the
// output is the same as without it; only the number of rounds can change.  No GPU, no allocation per proposal.
//
// FILE: "SCJD", u32 version (1), u32 n_vocab, u32 0, u64 token count, u64 FNV-1a of the token bytes, int32 tokens.
// -1 separates requests.  A file that does not match (magic, version, vocabulary, size, checksum) is ignored with a
// message and the store starts empty.  Saved through FILE.tmp and rename, so a failed write keeps the old file.
// FILE holds the token ids of the model's own replies: it is chat content, kept where the user puts it.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace strata::poly {

class CjdStore {
public:
    static constexpr int kWays = 4;
    static constexpr uint32_t kVersion = 1;

    CjdStore(int min_match, size_t max_tokens) : min_match_(min_match < 3 ? 3 : min_match), max_(max_tokens) {}

    size_t size() const { return hist_.size(); }
    bool dirty() const { return dirty_; }

    /// Learn a request's kept output.  Tokens < 0 are dropped.
    void add(const int32_t* t, size_t n) {
        if (n < (size_t) min_match_ + 1) return;
        if (hist_.size() + n + 1 > max_) trim(n + 1);
        push(-1);
        for (size_t i = 0; i < n; ++i)
            if (t[i] >= 0) push(t[i]);
        dirty_ = true;
    }

    /// Up to max_k guesses for what follows ctx[0..n); `match` gets the match length (0: none).
    int propose(const int32_t* ctx, size_t n, int max_k, int32_t* out, int& match) const {
        match = 0;
        if (n < 3 || max_k <= 0 || hist_.size() < 4) return 0;
        const auto it = ix_.find(key(ctx[n - 3], ctx[n - 2], ctx[n - 1]));
        if (it == ix_.end()) return 0;
        size_t best = 0;
        int best_len = 0;
        for (int w = 0; w < it->second.n; ++w) {
            const size_t p = it->second.pos[w];
            int len = 0;
            while (len < kMaxMatch && (size_t) len <= p && (size_t) len < n && hist_[p - len] >= 0 &&
                   hist_[p - len] == ctx[n - 1 - (size_t) len])
                ++len;
            if (len > best_len) best_len = len, best = p;
        }
        if (best_len < min_match_) return 0;
        int k = 0;
        for (size_t q = best + 1; q < hist_.size() && k < max_k && hist_[q] >= 0; ++q) out[k++] = hist_[q];
        if (k > 0) match = best_len;
        return k;
    }

    /// Load FILE.  Missing: empty, true.  Bad: empty, false, `why` set.
    bool load(const std::string& path, uint32_t n_vocab, std::string& why) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) return true;
        struct Head { char magic[4]; uint32_t version, vocab, zero; uint64_t n, sum; } h{};
        std::vector<int32_t> tok;
        bool ok = std::fread(&h, sizeof h, 1, f) == 1;
        if (!ok || std::string(h.magic, 4) != "SCJD") why = "not a CJD store";
        else if (h.version != kVersion) why = "version " + std::to_string(h.version) + " (this engine reads 1)";
        else if (h.vocab != n_vocab) why = "made for a vocabulary of " + std::to_string(h.vocab) + " tokens, not " + std::to_string(n_vocab);
        else if (h.n > max_) why = "larger than the store's limit";
        else {
            tok.resize((size_t) h.n);
            if (h.n && std::fread(tok.data(), sizeof(int32_t), (size_t) h.n, f) != (size_t) h.n) why = "truncated";
            else if (fnv(tok.data(), tok.size()) != h.sum) why = "checksum mismatch";
        }
        std::fclose(f);
        if (!why.empty()) return false;
        for (int32_t t : tok)
            if (t >= (int32_t) n_vocab) { why = "token id out of range"; return false; }
        hist_.clear();
        ix_.clear();
        for (int32_t t : tok) push(t);
        dirty_ = false;
        return true;
    }

    /// Save to FILE through FILE.tmp and rename.  False (and the old file kept) on any failure.
    bool save(const std::string& path, uint32_t n_vocab) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        struct Head { char magic[4]; uint32_t version, vocab, zero; uint64_t n, sum; } h{{'S', 'C', 'J', 'D'}, kVersion, n_vocab, 0,
                                                                                         hist_.size(), fnv(hist_.data(), hist_.size())};
        bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 &&
                  (hist_.empty() || std::fwrite(hist_.data(), sizeof(int32_t), hist_.size(), f) == hist_.size());
        ok = std::fflush(f) == 0 && ok;
#if !defined(_WIN32)
        ok = ok && ::fsync(fileno(f)) == 0;
#endif
        ok = std::fclose(f) == 0 && ok;
        if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
            std::remove(tmp.c_str());
            return false;
        }
        dirty_ = false;
        return true;
    }

private:
    static constexpr int kMaxMatch = 32;
    struct Ways { uint32_t pos[kWays] = {}; uint8_t n = 0; };

    static uint64_t key(int32_t a, int32_t b, int32_t c) {
        return ((uint64_t) (uint32_t) a * 0x9E3779B97F4A7C15ull) ^ ((uint64_t) (uint32_t) b * 0xC2B2AE3D27D4EB4Full) ^
               ((uint64_t) (uint32_t) c * 0x165667B19E3779F9ull) ^ ((uint64_t) (uint32_t) c << 32);
    }
    static uint64_t fnv(const int32_t* t, size_t n) {
        uint64_t h = 1469598103934665603ull;
        const unsigned char* b = (const unsigned char*) t;
        for (size_t i = 0; i < n * sizeof(int32_t); ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    }
    void push(int32_t t) {
        hist_.push_back(t);
        const size_t e = hist_.size() - 1;
        if (e < 2 || t < 0 || hist_[e - 1] < 0 || hist_[e - 2] < 0) return;
        Ways& w = ix_[key(hist_[e - 2], hist_[e - 1], t)];
        for (int i = kWays - 1; i > 0; --i) w.pos[i] = w.pos[i - 1];
        w.pos[0] = (uint32_t) e;
        if (w.n < kWays) ++w.n;
    }
    // drop the oldest half (at least `need` tokens), at a request boundary, and index again
    void trim(size_t need) {
        size_t cut = std::max(hist_.size() / 2, need);
        while (cut < hist_.size() && hist_[cut] >= 0) ++cut;
        std::vector<int32_t> keep(hist_.begin() + (std::ptrdiff_t) std::min(cut, hist_.size()), hist_.end());
        hist_.clear();
        ix_.clear();
        for (int32_t t : keep) push(t);
    }

    int min_match_;
    size_t max_;
    std::vector<int32_t> hist_;
    std::unordered_map<uint64_t, Ways> ix_;
    bool dirty_ = false;
};

}  // namespace strata::poly
