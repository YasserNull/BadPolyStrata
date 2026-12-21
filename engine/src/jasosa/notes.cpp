// src/jasosa/notes.cpp - see notes.hpp.
#include "notes.hpp"

#include "fingerprint.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::poly::jasosa {

namespace {

std::string unescape_newlines(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size() && s[i + 1] == 'n') {
            o += '\n';
            ++i;
        } else {
            o += s[i];
        }
    }
    return o;
}

void check_frame(const std::string& s, const char* what) {
    if (s.empty()) return;
    if (const std::string why = check_note(s); !why.empty())
        throw std::invalid_argument(std::string("jasosa: ") + what + " " + why);
}

std::string clip(const std::string& s, size_t n = 80) {
    std::string o;
    for (char c : s) o += c == '\n' ? std::string("\\n") : std::string(1, c);
    return o.size() > n ? o.substr(0, n) + "..." : o;
}

}  // namespace

NoteConfig parse_notes(const char* notes, const char* prefix, const char* suffix) {
    NoteConfig c;
    if (notes && *notes) {
        const std::string s(notes);
        const auto bad = [&]() {
            return std::invalid_argument("jasosa: STRATA_JASOSA_NOTES is MAX:WAIT (for example 3:64) or 0, not '" + s + "'");
        };
        if (s == "0") {
            c.on = false;
        } else {
            const size_t colon = s.find(':');
            if (colon == std::string::npos) throw bad();
            const std::string a = s.substr(0, colon), b = s.substr(colon + 1);
            char* e1 = nullptr;
            char* e2 = nullptr;
            const long m = std::strtol(a.c_str(), &e1, 10);
            const long w = std::strtol(b.c_str(), &e2, 10);
            if (a.empty() || b.empty() || *e1 != '\0' || *e2 != '\0' || m < 1 || m > 64 || w < 0 || w > 4096) throw bad();
            c.max_notes = (int) m;
            c.wait = (int) w;
        }
    }
    if (prefix) c.prefix = unescape_newlines(prefix);
    if (suffix) c.suffix = unescape_newlines(suffix);
    check_frame(c.prefix, "STRATA_JASOSA_NOTE_PREFIX");
    check_frame(c.suffix, "STRATA_JASOSA_NOTE_SUFFIX");
    check_frame(c.fact_prefix, "the fact prefix");
    return c;
}

NoteTokens note_tokens(const Vocab& v) {
    NoteTokens t;
    const std::vector<int32_t> a = v.encode("<think>"), b = v.encode("</think>");
    if (a.size() != 1 || b.size() != 1) throw std::runtime_error("jasosa: <think> or </think> is not one token of this vocabulary");
    t.think_start = a[0];
    t.think_end = b[0];
    t.boundary.assign((size_t) v.n_vocab(), 0);
    for (int32_t id = 0; id < v.n_vocab(); ++id) {
        if (id == t.think_end) continue;
        const std::string s = v.decode(id);
        if (!s.empty() && (s.find('\n') != std::string::npos || s.back() == '.')) t.boundary[(size_t) id] = 1;
    }
    return t;
}

std::vector<NoteText> note_texts(const Fingerprints& f, const NoteConfig& c, const Vocab& v) {
    std::vector<NoteText> out;
    for (size_t i = 0; i < f.records.size(); ++i) {
        const Record& r = f.records[i];
        if ((r.action & kActNote) == 0) continue;
        const std::string& prefix = r.where == kWherePrompt ? c.fact_prefix : c.prefix;
        NoteText n{i, r.note, v.encode(prefix + r.note + c.suffix), 0};
        if (!prefix.empty()) {   // the prefix's own ids, when the joint text starts with them
            const std::vector<int32_t> p = v.encode(prefix);
            if (p.size() < n.ids.size() && std::equal(p.begin(), p.end(), n.ids.begin())) n.prefix_len = p.size();
        }
        for (int32_t id : n.ids)
            if (v.special(id))
                throw std::runtime_error("jasosa: record " + std::to_string(i) + "'s note writes the special token " + v.decode(id));
        out.push_back(std::move(n));
    }
    return out;
}

NoteInjector::NoteInjector(NoteConfig cfg, NoteTokens tokens, std::vector<NoteText> notes, Log log)
    : cfg_(std::move(cfg)), tok_(std::move(tokens)), log_(std::move(log)) {
    if (cfg_.max_notes < 1 || cfg_.wait < 0) throw std::invalid_argument("jasosa: a note config with max_notes < 1 or wait < 0");
    for (NoteText& n : notes) {
        if (n.ids.empty()) throw std::invalid_argument("jasosa: a note with no ids");
        for (int32_t id : n.ids)
            if (id == tok_.think_start || id == tok_.think_end || id < 0)
                throw std::invalid_argument("jasosa: a note that writes <think> or </think>");
        const size_t r = n.record;
        if (!notes_.emplace(r, std::move(n)).second) throw std::invalid_argument("jasosa: two notes for one record");
    }
}

const NoteText* NoteInjector::note_of(size_t record) const {
    const auto it = notes_.find(record);
    return it == notes_.end() ? nullptr : &it->second;
}

void NoteInjector::say(const std::string& s) const {
    if (log_) log_(s);
}

void NoteInjector::seed(const std::vector<int32_t>& ids, int64_t first_step) {
    step_ = first_step;
    open_ = false;
    for (int32_t t : ids) {
        if (t == tok_.think_start) open_ = true;
        else if (t == tok_.think_end) open_ = false;
    }
    // Whole notes already written: used.
    for (const auto& [rec, n] : notes_) {
        if (ids.size() < n.ids.size()) continue;
        if (std::search(ids.begin(), ids.end(), n.ids.begin(), n.ids.end()) != ids.end()) {
            used_.insert(rec);
            ++written_;
            events_.push_back({NoteEvent::Seeded, rec, step_, 0.f, ""});
            say("note: " + rname(rec) + "'s note is already in the resumed ids");
        }
    }
    // Ends inside a note: past its prefix, and only one note fits.
    std::optional<std::pair<size_t, size_t>> hit;   // record, how many ids are written
    int fits = 0;
    for (const auto& [rec, n] : notes_) {
        if (used_.count(rec) || n.prefix_len == 0) continue;
        for (size_t k = n.ids.size() - 1; k > n.prefix_len; --k) {
            if (k > ids.size()) continue;
            if (std::equal(n.ids.begin(), n.ids.begin() + (long) k, ids.end() - (long) k)) {
                ++fits;
                hit = {rec, k};
                break;   // the longest tail of this note
            }
        }
    }
    if (fits == 1 && hit) {
        const NoteText& n = notes_.at(hit->first);
        used_.insert(hit->first);
        ++written_;
        writing_record_ = hit->first;
        queue_.assign(n.ids.begin() + (long) hit->second, n.ids.end());
        events_.push_back({NoteEvent::Seeded, hit->first, step_, 0.f, "inside"});
        say("note: the resumed ids end inside record " + std::to_string(hit->first) + "'s note; its last " +
            std::to_string(queue_.size()) + " tokens follow");
    }
}

void NoteInjector::arm(const std::vector<Fire>& fires) {
    if (!cfg_.on) return;
    for (const Fire& f : fires) {
        if (!notes_.count(f.record) || used_.count(f.record)) continue;
        if (std::find(armed_.begin(), armed_.end(), f.record) != armed_.end()) continue;
        armed_.push_back(f.record);
        events_.push_back({NoteEvent::Fired, f.record, step_, f.score, "prompt"});
        char b[64];
        std::snprintf(b, sizeof b, "%.4f", f.score);
        say("note: " + rname(f.record) + " fired on the prompt (score " + b + "); its note goes in when the thinking is open");
    }
}

void NoteInjector::on_fires(const std::vector<Fire>& fires) {
    if (!cfg_.on || writing() || pending_ || !open_ || written_ >= cfg_.max_notes) return;
    while (!armed_.empty()) {   // a fact the prompt named comes first: it is what the answer starts from
        const size_t r = armed_.front();
        armed_.pop_front();
        if (used_.count(r)) continue;
        start(r, "a fact the prompt named");
        return;
    }
    for (const Fire& f : fires) {
        if (!notes_.count(f.record) || used_.count(f.record)) continue;
        events_.push_back({NoteEvent::Fired, f.record, step_, f.score, ""});
        char b[64];
        std::snprintf(b, sizeof b, "%.4f", f.score);
        if (cfg_.wait == 0) {   // at once: the note takes this step's place, before the token the record fired on
            say("note: " + rname(f.record) + " fired at step " + std::to_string(step_) + " (score " + b + ")");
            start(f.record, "at once");
            return;
        }
        pending_ = Pending{f.record, step_, 0};
        say("note: " + rname(f.record) + " fired at step " + std::to_string(step_) + " (score " + b +
            "); its note goes in at the next sentence end");
        return;
    }
}

void NoteInjector::start(size_t record, const char* why) {
    const NoteText& n = notes_.at(record);
    used_.insert(record);
    ++written_;
    writing_record_ = record;
    queue_.assign(n.ids.begin(), n.ids.end());
    events_.push_back({NoteEvent::Started, record, step_, 0.f, why});
    say("note: " + rname(record) + "'s note goes in at step " + std::to_string(step_) + " (" + why +
        ", " + std::to_string(n.ids.size()) + " tokens): " + clip(n.text));
}

void NoteInjector::on_picked(int32_t token) {
    if (!queue_.empty()) {
        if (token != queue_.front())
            throw std::logic_error("jasosa: a note token was due at step " + std::to_string(step_) + " and another was picked");
        queue_.pop_front();
        ++step_;
        if (queue_.empty()) {
            events_.push_back({NoteEvent::Written, writing_record_, step_ - 1, 0.f, ""});
            say("note: " + rname(writing_record_) + "'s note is written (step " + std::to_string(step_ - 1) + ")");
        }
        return;
    }
    if (token == tok_.think_start) open_ = true;
    else if (token == tok_.think_end) open_ = false;
    ++step_;
    if (!pending_) return;
    if (!open_) {
        events_.push_back({NoteEvent::Dropped, pending_->record, step_ - 1, 0.f, "the thinking closed first"});
        say("note: " + rname(pending_->record) + "'s note is dropped: the thinking closed before a sentence end");
        pending_.reset();
        return;
    }
    ++pending_->waited;
    const bool end = (size_t) token < tok_.boundary.size() && tok_.boundary[(size_t) token];
    if (end || pending_->waited >= cfg_.wait) {
        const size_t r = pending_->record;
        pending_.reset();
        start(r, end ? "a sentence end" : "no sentence end in the wait");
    }
}

}  // namespace strata::poly::jasosa
