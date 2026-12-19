// src/jasosa/text.hpp - text to token ids and back, from a GGUF's own vocabulary (text.cpp).
//
// jasosa needs a prompt's ids and the text of an answer and of a trace's steps, and it uses only this repo's code to
// get them: the token strings, the merges and the token types come from the GGUF (tokenizer.ggml.*), read with
// strata/artifact/gguf_reader.hpp's cursor.  The tokenizer is the byte-level BPE of a "gpt2" vocabulary:
//
//   1. the special tokens (token type 3, control, or 4, user defined: <|im_start|>, <think>, ...) are split out
//      first, the longest at a position;
//   2. the rest is split by the pre-tokenizer's pattern; this file has Qwen3.5/3.6's ("qwen35") for ASCII text only,
//      and refuses other text (its letter, mark and number classes need Unicode tables);
//   3. each piece's bytes become the byte-level alphabet's characters and merge by the merges' ranks, lowest first.
//
// Not checked against another tokenizer (the jasosa test uses none): decode(encode(text)) == text is.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly::jasosa {

class Vocab {
public:
    /// The vocabulary of the GGUF at `path`.  Throws when the file has no "gpt2" vocabulary or a pre-tokenizer
    /// other than "qwen35" or "qwen2".  decode_only: any pre-tokenizer (decode() is right for every one; encode() then
    /// may split text otherwise than the model's own tokenizer).
    static Vocab load(const std::string& path, bool decode_only = false);

    /// The ids of `text`.  Throws on a byte of 0x80 or more outside a special token (ASCII only, see above).
    std::vector<int32_t> encode(const std::string& text) const;
    /// A token's text: a special token as written, any other as its bytes.  "" for an id out of range.
    std::string decode(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    /// decode(id) for showing: control characters and the bytes of a split UTF-8 character escaped.
    std::string show(int32_t id) const;

    /// True for a special token (token type 3, control, or 4, user defined): <|im_end|>, <think>, ...
    bool special(int32_t id) const;
    int32_t n_vocab() const { return (int32_t) tokens_.size(); }
    const std::string& pre() const { return pre_; }

private:
    std::vector<std::string> tokens_;             ///< as the GGUF writes them (byte-level alphabet)
    std::vector<int32_t> types_;                  ///< tokenizer.ggml.token_type (1 normal, 3 control, 4 user defined)
    std::unordered_map<std::string, int32_t> id_;
    std::unordered_map<std::string, int32_t> rank_;   ///< "left right" -> the merge's rank
    std::vector<int32_t> specials_;               ///< the ids of type 3 and 4, longest text first
    std::string pre_;

    void bpe(const std::string& piece, std::vector<int32_t>& out) const;
};

/// The prompt Qwen3.6's chat template writes for one user message with the assistant's turn opened (no system
/// message, no tools): thinking on ends in "<think>\n", off in "<think>\n\n</think>\n\n".
std::string qwen_chat_prompt(const std::string& user, bool think);

}  // namespace strata::poly::jasosa
