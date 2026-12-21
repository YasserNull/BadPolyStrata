// src/jasosa/notes.hpp - the note injector (NOTES.md, part 3): when a note record fires while the model thinks, its
// note goes into the thinking at the next sentence end, as picks the engine is told to force.  Pure logic over token
// ids, so it is tested without a model.
//
//   STRATA_JASOSA_NOTES=MAX:WAIT        at most MAX notes in one answer; a note goes in at the next sentence end, or
//                                       after WAIT tokens when no sentence has ended (default 3:64); WAIT 0: at once,
//                                       in place of the token the record fired on; 0 turns notes off (penalties still act)
//   STRATA_JASOSA_NOTE_PREFIX=TEXT      the words before a note (default "\nNote to self (from an earlier mistake): ")
//   STRATA_JASOSA_NOTE_SUFFIX=TEXT      the words after it (default "\n"); "\n" in these two values is a newline
//
// For each answer step the engine calls, in order: on_fires() with what the spy fired on the logits it is about to pick
// from (ignored while a note is being written), forced() to learn whether the pick is forced, then on_picked().
#pragma once

#include "spy.hpp"
#include "text.hpp"

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

struct NoteConfig {
    bool on = true;
    int max_notes = 3;   ///< most notes in one answer
    int wait = 64;       ///< tokens to wait for a sentence end after a fire before the note goes in anyway; 0: at once
    std::string prefix = "\nNote to self (from an earlier mistake): ";
    std::string suffix = "\n";
    /// The words before a fact record's note (FACTS.md): what the model learned, not a mistake it made.
    std::string fact_prefix = "\nNote to self (learned earlier from a search): ";
};

/// From the three settings (each may be null).  Throws std::invalid_argument on a value it cannot read or a prefix or
/// suffix that is not printable ASCII or holds a special token's text (check_note's rules; they may be empty).
NoteConfig parse_notes(const char* notes, const char* prefix, const char* suffix);

/// What the injector needs to know about the vocabulary.
struct NoteTokens {
    int32_t think_start = -1;        ///< <think>
    int32_t think_end = -1;          ///< </think>
    std::vector<uint8_t> boundary;   ///< by id: 1 when the token ends a sentence (as the loop guard counts it)
};
/// Throws std::runtime_error when "<think>" or "</think>" is not one token of the vocabulary.
NoteTokens note_tokens(const Vocab& v);

/// A note record, ready to write: its index in the file, its text and the ids of prefix + text + suffix.
struct NoteText {
    size_t record = 0;
    std::string text;
    std::vector<int32_t> ids;
    size_t prefix_len = 0;   ///< how many of the first ids are the prefix's own (0: no prefix); see seed()
};
/// The NoteText of every record with the note bit, encoded with the vocabulary (a fact record's with fact_prefix).  Throws std::runtime_error when a
/// note's ids hold a special token (a note must never open or close the thinking or end the turn).
std::vector<NoteText> note_texts(const Fingerprints& f, const NoteConfig& c, const Vocab& v);

/// One thing the injector did, for stderr and the step log.
struct NoteEvent {
    enum Kind { Fired, Started, Written, Dropped, Seeded } kind = Fired;
    size_t record = 0;
    int64_t step = 0;    ///< the answer step it happened at
    float score = 0.f;   ///< Fired: the record's score
    std::string why;     ///< Dropped: why
};

class NoteInjector {
public:
    using Log = std::function<void(const std::string&)>;
    /// Throws std::invalid_argument on a config out of range, a note without ids, two notes for one record, or a note
    /// that holds </think> or <think>.
    NoteInjector(NoteConfig cfg, NoteTokens tokens, std::vector<NoteText> notes, Log log = nullptr);

    /// The ids before the first step this run picks: the prompt, then a resumed run's ids.  Sets whether the thinking
    /// is open (the latest of <think> and </think> in them is <think>; neither: closed until the model writes <think>),
    /// counts every note already written in them as used, and when they end inside a note (its whole prefix and at
    /// least one id after it, matching one note only; never with an empty prefix) goes on forcing the rest of it.  `first_step` is the step
    /// number of the first pick of this run (a resumed run: the number of resumed ids).
    void seed(const std::vector<int32_t>& ids, int64_t first_step = 0);
    /// What the spy fired on this step's logits, strongest first.  A note record's note becomes pending when the
    /// thinking is open, nothing is pending or being written, the record has not written its note in this answer and
    /// fewer than max_notes went in.  With wait 0 it starts at once: forced() then gives its first token for this step.
    void on_fires(const std::vector<Fire>& fires);
    /// Fact records the prompt fired (facts.hpp), strongest first.  Each one's note goes in at the first step on_fires()
    /// sees with the thinking open and nothing pending or being written, before any step record's, one at a time; a
    /// record already used, or one past max_notes, is left out.  A record with no note here is left out too.
    void arm(const std::vector<Fire>& fires);
    /// Fact notes armed and not yet started.
    size_t armed() const { return armed_.size(); }
    /// The token the engine must pick at this step, or -1 (pick as usual).
    int32_t forced() const { return queue_.empty() ? -1 : queue_.front(); }
    /// The token picked.  Throws std::logic_error when a note token was due and another was picked.
    void on_picked(int32_t token);

    bool writing() const { return !queue_.empty(); }
    bool pending() const { return pending_.has_value(); }
    bool thinking_open() const { return open_; }
    int written() const { return written_; }   ///< notes started in this answer (seeded ones included)
    int64_t step() const { return step_; }
    const std::vector<NoteEvent>& events() const { return events_; }
    const NoteText* note_of(size_t record) const;
    /// How stderr names a record ("a.jssa #0"): with several files a record's number alone does not say which one.
    void name_records(std::function<std::string(size_t)> f) { name_ = std::move(f); }

private:
    std::string rname(size_t r) const { return "record " + std::to_string(r) + (name_ ? " (" + name_(r) + ")" : std::string()); }
    struct Pending {
        size_t record = 0;
        int64_t fired = 0;
        int waited = 0;
    };
    void start(size_t record, const char* why);
    void say(const std::string& s) const;

    NoteConfig cfg_;
    NoteTokens tok_;
    std::map<size_t, NoteText> notes_;
    Log log_;
    std::function<std::string(size_t)> name_;
    bool open_ = false;
    int written_ = 0;
    int64_t step_ = 0;
    std::set<size_t> used_;
    std::optional<Pending> pending_;
    std::deque<int32_t> queue_;
    std::deque<size_t> armed_;   ///< arm(): fact records whose notes wait for the thinking
    size_t writing_record_ = 0;
    std::vector<NoteEvent> events_;
};

}  // namespace strata::poly::jasosa
