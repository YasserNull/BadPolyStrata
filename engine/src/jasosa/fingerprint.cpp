// src/jasosa/fingerprint.cpp - writing and reading the .jssa fingerprint file.
#include "fingerprint.hpp"

#include "io.hpp"

#include <cmath>
#include <set>
#include <string>
#include <stdexcept>

namespace strata::poly::jasosa {

namespace {

[[noreturn]] void bad(const std::string& why) { throw std::invalid_argument("jasosa: a record " + why); }

}  // namespace

std::string check_note(const std::string& text) {
    if (text.empty()) return "is empty";
    if (text.size() > kMaxNoteBytes) return "is longer than " + std::to_string(kMaxNoteBytes) + " bytes";
    for (unsigned char c : text)
        if (!(c == '\n' || c == '\t' || (c >= 0x20 && c < 0x7F))) return "has a byte that is not printable ASCII";
    for (const char* s : {"<|", "<think>", "</think>"})
        if (text.find(s) != std::string::npos) return std::string("contains ") + s;
    return "";
}

uint16_t version_for(const Fingerprints& f) {
    uint16_t v = 1;
    for (const Record& r : f.records) {
        if (r.where != kWhereStep) return 3;
        if (r.action != kActPenalty || !r.note.empty()) v = 2;
    }
    return v;
}

void validate(const Header& h, const Record& r) {
    if (r.action < 1 || r.action > kActBoth) bad("has an action other than penalty, note or both");
    const bool penalty = (r.action & kActPenalty) != 0;
    if (penalty || r.bad_token != -1)
        if (r.bad_token < 0 || (uint32_t) r.bad_token >= h.n_vocab) bad("has a bad token outside the vocabulary");
    if (r.alt_token != -1 && (r.alt_token < 0 || (uint32_t) r.alt_token >= h.n_vocab))
        bad("has an alternative outside the vocabulary");
    if (r.alt_token != -1 && r.alt_token == r.bad_token) bad("has the bad token as its alternative");
    if ((r.action & kActNote) != 0) {
        if (const std::string why = check_note(r.note); !why.empty()) bad("has a note that " + why);
    } else if (!r.note.empty()) {
        bad("has a note and no note action");
    }
    if (r.where != kWhereStep && r.where != kWherePrompt) bad("listens somewhere other than the steps or the prompt");
    const bool prompt = r.where == kWherePrompt;
    if (prompt) {
        if (r.action != kActNote) bad("listens to the prompt and is not a note record (a penalty needs a pick)");
        if (r.bad_token != -1 || r.alt_token != -1) bad("listens to the prompt and names a token");
        if (!r.route.empty()) bad("listens to the prompt and has a route");
    }
    if (!(r.threshold > -1.f && r.threshold < 1.f)) bad("has a threshold outside (-1, 1)");
    if (!std::isfinite(r.strength) || r.strength < 0.f) bad("has a strength below 0 or not finite");
    if (r.keys.empty()) bad("has no key");
    if (r.keys.size() > 0xFFFF || r.route.size() > 0xFFFF) bad("has too many keys or experts");
    std::set<uint16_t> layers;
    for (const Key& k : r.keys) {
        if (k.q.size() != h.n_embd) bad("has a key of another width than the model's");
        if (!std::isfinite(k.scale) || k.scale < 0.f) bad("has a key with a bad scale");
        if (prompt && k.layer == kOutputLayer) bad("listens to the prompt and has a key at the output row");
        if (!layers.insert(k.layer).second && !prompt) bad("has two keys at one layer");
    }
    for (const Route& x : r.route)
        if (x.expert < 0) bad("has a negative expert");
}

std::vector<uint8_t> encode(const Fingerprints& f) {
    if (f.header.n_embd == 0 || f.header.n_vocab == 0) throw std::invalid_argument("jasosa: a header without dimensions");
    if (f.records.size() > 0xFFFFFFFFu) throw std::invalid_argument("jasosa: too many records for one file");
    const uint16_t version = version_for(f);
    io::Writer w;
    w.put_bytes(kFingerprintMagic, 4);
    w.put<uint16_t>(version);
    w.put<uint16_t>(0);
    w.put<uint64_t>(f.header.model_id);
    w.put<uint32_t>(f.header.n_embd);
    w.put<uint32_t>(f.header.n_vocab);
    w.put<uint32_t>((uint32_t) f.records.size());
    for (const Record& r : f.records) {
        validate(f.header, r);
        w.put<int32_t>(r.bad_token);
        w.put<int32_t>(r.alt_token);
        w.put<float>(r.threshold);
        w.put<float>(r.strength);
        w.put<uint16_t>((uint16_t) r.keys.size());
        w.put<uint16_t>((uint16_t) r.route.size());
        for (const Key& k : r.keys) {
            w.put<uint16_t>(k.layer);
            w.put<uint16_t>(0);
            w.put<float>(k.scale);
            w.put_bytes(k.q.data(), k.q.size());
        }
        for (const Route& x : r.route) {
            w.put<uint16_t>(x.layer);
            w.put<uint16_t>(0);
            w.put<int32_t>(x.expert);
        }
        if (version >= 2) {
            w.put<uint8_t>(r.action);
            w.put<uint8_t>(0);
            w.put<uint16_t>((uint16_t) r.note.size());
            w.put_bytes(r.note.data(), r.note.size());
        }
        if (version >= 3) {
            w.put<uint8_t>(r.where);
            w.put<uint8_t>(0);
            w.put<uint16_t>(0);
        }
    }
    w.seal();
    return std::move(w.bytes);
}

Fingerprints decode(const std::vector<uint8_t>& bytes) {
    io::Reader rd(bytes, "fingerprint file");
    rd.check_seal();
    char magic[4];
    rd.get_bytes(magic, 4);
    if (std::memcmp(magic, kFingerprintMagic, 4) != 0) rd.fail("is not one (no JSSA at its start)");
    const auto version = rd.get<uint16_t>();
    if (version < 1 || version > kFingerprintVersion)
        rd.fail("has version " + std::to_string(version) + ", this build reads 1 to " + std::to_string(kFingerprintVersion));
    (void) rd.get<uint16_t>();
    Fingerprints f;
    f.header.model_id = rd.get<uint64_t>();
    f.header.n_embd = rd.get<uint32_t>();
    f.header.n_vocab = rd.get<uint32_t>();
    if (f.header.n_embd == 0 || f.header.n_vocab == 0) rd.fail("has no dimensions");
    const auto n = rd.get<uint32_t>();
    for (uint32_t i = 0; i < n; ++i) {
        Record r;
        r.bad_token = rd.get<int32_t>();
        r.alt_token = rd.get<int32_t>();
        r.threshold = rd.get<float>();
        r.strength = rd.get<float>();
        const auto nk = rd.get<uint16_t>();
        const auto nr = rd.get<uint16_t>();
        r.keys.resize(nk);
        for (Key& k : r.keys) {
            k.layer = rd.get<uint16_t>();
            (void) rd.get<uint16_t>();
            k.scale = rd.get<float>();
            k.q.resize(f.header.n_embd);
            rd.get_bytes(k.q.data(), k.q.size());
        }
        r.route.resize(nr);
        for (Route& x : r.route) {
            x.layer = rd.get<uint16_t>();
            (void) rd.get<uint16_t>();
            x.expert = rd.get<int32_t>();
        }
        if (version >= 2) {
            r.action = rd.get<uint8_t>();
            (void) rd.get<uint8_t>();
            const auto nb = rd.get<uint16_t>();
            r.note.resize(nb);
            rd.get_bytes(r.note.data(), nb);
        }
        if (version >= 3) {
            r.where = rd.get<uint8_t>();
            (void) rd.get<uint8_t>();
            (void) rd.get<uint16_t>();
        }
        try {
            validate(f.header, r);
        } catch (const std::invalid_argument& e) {
            rd.fail("record " + std::to_string(i) + ": " + e.what());
        }
        f.records.push_back(std::move(r));
    }
    if (!rd.done()) rd.fail("has bytes after its last record");
    return f;
}

void save(const std::string& path, const Fingerprints& f) { io::write_file(path, encode(f)); }

Fingerprints load(const std::string& path) { return decode(io::read_file(path)); }

Fingerprints load_for(const std::string& path, const Header& model) {
    Fingerprints f = load(path);
    if (f.header.model_id != model.model_id || f.header.n_embd != model.n_embd || f.header.n_vocab != model.n_vocab)
        throw std::runtime_error("jasosa: " + path + " was made for another model");
    return f;
}

Fingerprints load_many(const std::vector<std::string>& paths, const Header& model, std::vector<RecordFrom>* from) {
    if (paths.empty()) throw std::runtime_error("jasosa: no fingerprint file given");
    Fingerprints all;
    all.header = model;
    if (from) from->clear();
    for (size_t i = 0; i < paths.size(); ++i) {
        for (size_t j = 0; j < i; ++j)
            if (paths[j] == paths[i]) throw std::runtime_error("jasosa: " + paths[i] + " is named twice");
        Fingerprints f = load_for(paths[i], model);
        if (i == 0) all.header = f.header;
        for (size_t k = 0; k < f.records.size(); ++k) {
            all.records.push_back(std::move(f.records[k]));
            if (from) from->push_back({paths[i], k});
        }
    }
    return all;
}

std::vector<std::string> split_path_list(const std::string& s) {
#ifdef _WIN32
    const char sep = ';';
#else
    const char sep = ':';
#endif
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= s.size()) {
        const size_t end = s.find(sep, at);
        const std::string part = s.substr(at, end == std::string::npos ? std::string::npos : end - at);
        if (!part.empty()) out.push_back(part);
        if (end == std::string::npos) break;
        at = end + 1;
    }
    return out;
}

}  // namespace strata::poly::jasosa
