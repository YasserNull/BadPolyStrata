// src/jasosa/fingerprint.hpp - the .jssa fingerprint file: the records a trained spy loads.  The layout is in
// README.md; every read checks it and throws std::runtime_error with what is wrong.
#pragma once

#include "jasosa.hpp"

#include <string>
#include <vector>

namespace strata::poly::jasosa {

inline constexpr char kFingerprintMagic[4] = {'J', 'S', 'S', 'A'};
inline constexpr uint16_t kFingerprintVersion = 3;   ///< the newest this build reads; version 1 has no action or note,
                                                     ///< version 2 no `where` (FACTS.md)

struct Fingerprints {
    Header header;
    std::vector<Record> records;
};

/// Throws std::invalid_argument with the first thing wrong in the record for this header: a token outside the
/// vocabulary, alt == bad, a threshold outside (-1, 1), a strength below 0 or not finite, no key, a key of another
/// width or scale, two keys at one layer, an action outside 1..3, a note without the note bit or the bit without a
/// note, a note that check_note() refuses.  A record without the penalty bit may have bad_token -1.  A prompt record
/// (kWherePrompt) must be a note record with no penalty bit, no bad or alternative token, no route and no key at the
/// output row; it may have several keys at one layer (alternatives, FACTS.md).
void validate(const Header& h, const Record& r);

/// "" when `text` can be a note: 1 to kMaxNoteBytes bytes of printable ASCII, tab or newline, and none of "<|",
/// "<think>", "</think>" (a note must never write a special token).  Else what is wrong with it.
std::string check_note(const std::string& text);

/// The version encode() writes: 1 when every record is penalty-only (old files re-save byte for byte), 3 when a record
/// listens to the prompt, else 2.
uint16_t version_for(const Fingerprints& f);
std::vector<uint8_t> encode(const Fingerprints& f);
Fingerprints decode(const std::vector<uint8_t>& bytes);

void save(const std::string& path, const Fingerprints& f);
Fingerprints load(const std::string& path);

/// load(), and refuse a file made for another model.
Fingerprints load_for(const std::string& path, const Header& model);

/// Where a record of a merged set came from: the file and the record's number in it.
struct RecordFrom {
    std::string file;
    size_t index = 0;
};

/// Several files of one model as one set: load_for() each, then their records in the order given, file after file.
/// `from`, when given, gets one entry per record.  Throws std::runtime_error on an empty list, a file that load_for()
/// refuses, or one file named twice (its records would fire twice).
Fingerprints load_many(const std::vector<std::string>& paths, const Header& model, std::vector<RecordFrom>* from = nullptr);

/// "a.jssa:b.jssa" split on ':' (';' on Windows), empty parts dropped.
std::vector<std::string> split_path_list(const std::string& s);

}  // namespace strata::poly::jasosa
