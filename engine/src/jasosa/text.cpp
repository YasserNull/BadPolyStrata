// src/jasosa/text.cpp - see text.hpp.
#include "text.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <fstream>
#include <stdexcept>

namespace strata::poly::jasosa {
namespace {

// bytes_to_unicode(): '!'..'~', 0xA1..0xAC and 0xAE..0xFF keep their value, the other bytes become 256 + n in order
struct ByteMap {
    uint32_t cp[256];
    std::unordered_map<uint32_t, uint8_t> back;
    ByteMap() {
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            const bool kept = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
            cp[b] = kept ? (uint32_t) b : (uint32_t) (256 + extra++);
            back[cp[b]] = (uint8_t) b;
        }
    }
};
const ByteMap& byte_map() {
    static const ByteMap m;
    return m;
}

void put_utf8(uint32_t c, std::string& out) {
    if (c < 0x80) {
        out += (char) c;
    } else if (c < 0x800) {
        out += (char) (0xC0 | (c >> 6));
        out += (char) (0x80 | (c & 0x3F));
    } else {
        out += (char) (0xE0 | (c >> 12));
        out += (char) (0x80 | ((c >> 6) & 0x3F));
        out += (char) (0x80 | (c & 0x3F));
    }
}

// The code points of a UTF-8 string with the byte length of each (the byte-level alphabet stays below 0x800)
bool next_cp(const std::string& s, size_t& at, uint32_t& c) {
    const auto u = [&](size_t i) { return (uint8_t) s[i]; };
    if (at >= s.size()) return false;
    if (u(at) < 0x80) {
        c = u(at++);
    } else if ((u(at) & 0xE0) == 0xC0 && at + 1 < s.size()) {
        c = ((uint32_t) (u(at) & 0x1F) << 6) | (u(at + 1) & 0x3F);
        at += 2;
    } else if ((u(at) & 0xF0) == 0xE0 && at + 2 < s.size()) {
        c = ((uint32_t) (u(at) & 0x0F) << 12) | ((uint32_t) (u(at + 1) & 0x3F) << 6) | (u(at + 2) & 0x3F);
        at += 3;
    } else {
        c = 0xFFFD;
        ++at;
    }
    return true;
}

bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
bool is_nl(char c) { return c == '\r' || c == '\n'; }

// The length of the match of the "qwen35" pattern at `i` (llama.cpp LLAMA_VOCAB_PRE_TYPE_QWEN35, as the pack's
// tokenizer.json gives it), for ASCII text, its alternatives tried in order:
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//   [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
//   \p{N}
//    ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
//   \s*[\r\n]+
//   \s+(?!\S)
//   \s+
// (\p{M}, a mark, is never ASCII.)  Qwen2's pattern is the same on ASCII text.
size_t match_at(const std::string& s, size_t i) {
    const size_t n = s.size();
    const auto lower = [&](size_t k) { return k < n ? (char) (s[k] | 0x20) : '\0'; };
    if (s[i] == '\'' && i + 1 < n) {
        const char a = lower(i + 1), b = lower(i + 2);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    }
    {
        size_t k = i;
        if (!is_nl(s[k]) && !is_letter(s[k]) && !is_digit(s[k]) && k + 1 < n && is_letter(s[k + 1])) ++k;
        if (is_letter(s[k])) {
            while (k < n && is_letter(s[k])) ++k;
            return k - i;
        }
    }
    if (is_digit(s[i])) return 1;
    {
        size_t k = i;
        if (s[k] == ' ' && k + 1 < n && !is_space(s[k + 1]) && !is_letter(s[k + 1]) && !is_digit(s[k + 1])) ++k;
        if (!is_space(s[k]) && !is_letter(s[k]) && !is_digit(s[k])) {
            while (k < n && !is_space(s[k]) && !is_letter(s[k]) && !is_digit(s[k])) ++k;
            while (k < n && is_nl(s[k])) ++k;
            return k - i;
        }
    }
    // s[i] is whitespace from here
    size_t end = i;
    while (end < n && is_space(s[end])) ++end;
    size_t last_nl = n;
    for (size_t k = i; k < end; ++k)
        if (is_nl(s[k])) last_nl = k;
    if (last_nl != n) return last_nl + 1 - i;                 // \s*[\r\n]+
    if (end == n) return end - i;                             // \s+(?!\S) at the end
    if (end - i >= 2) return end - 1 - i;                     // \s+(?!\S): the last space goes with what follows
    return 1;                                                 // \s+
}

}  // namespace

Vocab Vocab::load(const std::string& path, bool decode_only) {
    // the header: read more of the file until the cursor reaches the end of the metadata
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("jasosa: cannot open " + path);
    Vocab v;
    std::string model;
    for (size_t want = (size_t) 64 << 20;; want *= 2) {
        std::vector<uint8_t> buf(want);
        f.clear();
        f.seekg(0);
        f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize) want);
        const size_t got = (size_t) f.gcount();
        try {
            Cursor c(buf.data(), got);
            if (c.read<uint32_t>() != 0x46554747u) throw std::runtime_error("jasosa: " + path + " is not a GGUF file");
            if (c.read<uint32_t>() != 3) throw std::runtime_error("jasosa: " + path + " is not GGUF version 3");
            c.read<uint64_t>();   // tensors
            const uint64_t n_kv = c.read<uint64_t>();
            v.tokens_.clear(), v.types_.clear(), v.rank_.clear(), model.clear(), v.pre_.clear();
            for (uint64_t k = 0; k < n_kv; ++k) {
                const std::string key = c.str();
                const MetaType t = (MetaType) c.read<uint32_t>();
                const bool wanted = key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" ||
                                    key == "tokenizer.ggml.token_type";
                if (t == MetaType::ARRAY && wanted) {   // read_value() keeps 64 of a long array: all of these
                    const MetaType et = (MetaType) c.read<uint32_t>();
                    const uint64_t count = c.read<uint64_t>();
                    for (uint64_t e = 0; e < count; ++e) {
                        if (key == "tokenizer.ggml.token_type") {
                            const MetaValue x = read_value(c, et);
                            v.types_.push_back((int32_t) (int64_t) x.u);
                        } else {
                            if (et != MetaType::STRING) throw std::runtime_error("jasosa: " + key + " is not strings");
                            std::string x = c.str();
                            if (key == "tokenizer.ggml.tokens") v.tokens_.push_back(std::move(x));
                            else v.rank_.emplace(std::move(x), (int32_t) e);   // the first of a twice-listed merge
                        }
                    }
                } else {
                    const MetaValue x = read_value(c, t);
                    if (key == "tokenizer.ggml.model") model = x.s;
                    if (key == "tokenizer.ggml.pre") v.pre_ = x.s;
                }
            }
            break;
        } catch (const std::runtime_error& e) {
            const std::string what = e.what();
            if (what.find("unexpected end of file") == std::string::npos || got < want) throw;
        }
    }
    if (model != "gpt2") throw std::runtime_error("jasosa: " + path + ": vocabulary '" + model + "', not gpt2");
    if (!decode_only && v.pre_ != "qwen35" && v.pre_ != "qwen2")
        throw std::runtime_error("jasosa: " + path + ": pre-tokenizer '" + v.pre_ + "' (qwen35 or qwen2 only)");
    if (v.tokens_.empty() || v.types_.size() != v.tokens_.size())
        throw std::runtime_error("jasosa: " + path + ": tokens and token types do not match");
    v.id_.reserve(v.tokens_.size());
    for (size_t i = 0; i < v.tokens_.size(); ++i) {
        v.id_.emplace(v.tokens_[i], (int32_t) i);
        if (v.types_[i] == 3 || v.types_[i] == 4) v.specials_.push_back((int32_t) i);
    }
    std::stable_sort(v.specials_.begin(), v.specials_.end(),
                     [&](int32_t a, int32_t b) { return v.tokens_[(size_t) a].size() > v.tokens_[(size_t) b].size(); });
    return v;
}

bool Vocab::special(int32_t id) const {
    return id >= 0 && (size_t) id < types_.size() && (types_[(size_t) id] == 3 || types_[(size_t) id] == 4);
}

void Vocab::bpe(const std::string& piece, std::vector<int32_t>& out) const {
    std::vector<std::string> sym;
    for (unsigned char b : piece) {
        std::string ch;
        put_utf8(byte_map().cp[b], ch);
        sym.push_back(std::move(ch));
    }
    while (sym.size() > 1) {
        int best = INT_MAX;
        for (size_t i = 0; i + 1 < sym.size(); ++i) {
            const auto it = rank_.find(sym[i] + " " + sym[i + 1]);
            if (it != rank_.end() && it->second < best) best = it->second;
        }
        if (best == INT_MAX) break;
        std::vector<std::string> next;
        for (size_t i = 0; i < sym.size();) {   // every place of that pair, left to right
            if (i + 1 < sym.size()) {
                const auto it = rank_.find(sym[i] + " " + sym[i + 1]);
                if (it != rank_.end() && it->second == best) {
                    next.push_back(sym[i] + sym[i + 1]);
                    i += 2;
                    continue;
                }
            }
            next.push_back(sym[i++]);
        }
        sym.swap(next);
    }
    for (const std::string& s : sym) {
        const auto it = id_.find(s);
        if (it == id_.end()) throw std::runtime_error("jasosa: no token for a piece of the text");
        out.push_back(it->second);
    }
}

std::vector<int32_t> Vocab::encode(const std::string& text) const {
    std::vector<int32_t> ids;
    size_t at = 0;
    std::string plain;
    const auto flush = [&]() {
        for (unsigned char c : plain)
            if (c >= 0x80) throw std::runtime_error("jasosa: --prompt takes ASCII text for now (a byte 0x80 or more)");
        for (size_t i = 0; i < plain.size();) {
            const size_t m = match_at(plain, i);
            bpe(plain.substr(i, m), ids);
            i += m;
        }
        plain.clear();
    };
    while (at < text.size()) {
        int32_t hit = -1;
        for (int32_t id : specials_) {
            const std::string& t = tokens_[(size_t) id];
            if (!t.empty() && text.compare(at, t.size(), t) == 0) {
                hit = id;   // the longest: specials_ is longest first
                break;
            }
        }
        if (hit >= 0) {
            flush();
            ids.push_back(hit);
            at += tokens_[(size_t) hit].size();
        } else {
            plain += text[at++];
        }
    }
    flush();
    return ids;
}

std::string Vocab::decode(int32_t id) const {
    if (id < 0 || (size_t) id >= tokens_.size()) return "";
    const std::string& t = tokens_[(size_t) id];
    if (types_[(size_t) id] == 3 || types_[(size_t) id] == 4) return t;
    std::string out;
    size_t at = 0;
    uint32_t c = 0;
    while (next_cp(t, at, c)) {
        const auto it = byte_map().back.find(c);
        if (it == byte_map().back.end()) put_utf8(c, out);   // not of the byte alphabet: as it is
        else out += (char) it->second;
    }
    return out;
}

std::string Vocab::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode(id);
    return out;
}

std::string Vocab::show(int32_t id) const {
    const std::string s = decode(id);
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c == '\r') out += "\\r";
        else if (c < 0x20 || c == 0x7F) {
            char b[8];
            std::snprintf(b, sizeof b, "\\x%02x", c);
            out += b;
        } else {
            out += (char) c;   // a UTF-8 character split between tokens shows as its bytes
        }
    }
    return out;
}

std::string qwen_chat_prompt(const std::string& user, bool think) {
    return "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n" +
           (think ? std::string("<think>\n") : std::string("<think>\n\n</think>\n\n"));
}

}  // namespace strata::poly::jasosa
