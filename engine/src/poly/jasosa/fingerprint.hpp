// src/poly/jasosa/fingerprint.hpp - the .jssa fingerprint file: the records a trained spy loads.  The layout is in
// README.md; every read checks it and throws std::runtime_error with what is wrong.
#pragma once

#include "jasosa.hpp"

#include <string>
#include <vector>

namespace strata::poly::jasosa {

inline constexpr char kFingerprintMagic[4] = {'J', 'S', 'S', 'A'};
inline constexpr uint16_t kFingerprintVersion = 1;

struct Fingerprints {
    Header header;
    std::vector<Record> records;
};

/// Throws std::invalid_argument with the first thing wrong in the record for this header: a token outside the
/// vocabulary, alt == bad, a threshold outside (-1, 1), a strength below 0 or not finite, no key, a key of another
/// width or scale, two keys at one layer.
void validate(const Header& h, const Record& r);

std::vector<uint8_t> encode(const Fingerprints& f);
Fingerprints decode(const std::vector<uint8_t>& bytes);

void save(const std::string& path, const Fingerprints& f);
Fingerprints load(const std::string& path);

/// load(), and refuse a file made for another model.
Fingerprints load_for(const std::string& path, const Header& model);

}  // namespace strata::poly::jasosa
