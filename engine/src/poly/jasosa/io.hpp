// src/poly/jasosa/io.hpp - the little-endian bytes of jasosa's files: a writer, a reader that refuses to read past
// the end, CRC-32, and whole-file read and write.  Internal to this folder.
#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::poly::jasosa::io {

inline uint32_t crc32(const uint8_t* p, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            t[i] = c;
        }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

class Writer {
public:
    template <class T>
    void put(T v) {
        static_assert(std::is_trivially_copyable_v<T>);
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        bytes.insert(bytes.end(), p, p + sizeof(T));
    }
    void put_bytes(const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        bytes.insert(bytes.end(), b, b + n);
    }
    /// The CRC-32 of everything so far, as the last four bytes.
    void seal() { put<uint32_t>(crc32(bytes.data(), bytes.size())); }
    std::vector<uint8_t> bytes;
};

class Reader {
public:
    Reader(const std::vector<uint8_t>& b, std::string what) : b_(b), what_(std::move(what)) {}
    template <class T>
    T get() {
        static_assert(std::is_trivially_copyable_v<T>);
        need(sizeof(T));
        T v;
        std::memcpy(&v, b_.data() + at_, sizeof(T));
        at_ += sizeof(T);
        return v;
    }
    void get_bytes(void* dst, size_t n) {
        need(n);
        std::memcpy(dst, b_.data() + at_, n);
        at_ += n;
    }
    /// The file ends with the CRC-32 of the bytes before it.  Call first: the rest of the reads stop before the CRC.
    void check_seal() {
        if (b_.size() < 4) fail("is too short to be one");
        uint32_t stored;
        std::memcpy(&stored, b_.data() + b_.size() - 4, 4);
        if (stored != crc32(b_.data(), b_.size() - 4)) fail("is damaged (its checksum does not match)");
        end_ = b_.size() - 4;
    }
    bool done() const { return at_ == end_; }
    [[noreturn]] void fail(const std::string& why) const { throw std::runtime_error("jasosa: " + what_ + " " + why); }

private:
    void need(size_t n) {
        if (n > end_ - at_) fail("ends too soon");
    }
    const std::vector<uint8_t>& b_;
    std::string what_;
    size_t at_ = 0;
    size_t end_ = b_.size();
};

inline std::vector<uint8_t> read_file(const std::string& path) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("jasosa: cannot open " + path);
    std::vector<uint8_t> b;
    uint8_t buf[1 << 16];
    size_t got;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) b.insert(b.end(), buf, buf + got);
    const bool bad = std::ferror(f) != 0;
    std::fclose(f);
    if (bad) throw std::runtime_error("jasosa: cannot read " + path);
    return b;
}

/// Writes to path + ".tmp" and renames it over path, so a crash never leaves half a file under the real name.
inline void write_file(const std::string& path, const std::vector<uint8_t>& b) {
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("jasosa: cannot create " + tmp);
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size() && std::fflush(f) == 0;
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed) {
        std::remove(tmp.c_str());
        throw std::runtime_error("jasosa: cannot write " + tmp);
    }
    std::remove(path.c_str());   // Windows' rename does not replace a file
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("jasosa: cannot rename " + tmp + " to " + path);
}

}  // namespace strata::poly::jasosa::io
