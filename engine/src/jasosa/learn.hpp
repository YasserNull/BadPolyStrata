// src/jasosa/learn.hpp - the pure parts of `jasosa_tool learn` (NOTES.md, part 6): reading strata-poly's output, the
// prompt that asks the model for its note, and turning its reply into a note the format accepts.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

/// One line "TRIAL step alt end tokens ms ids..." of `strata-poly --trials` (the ids from the forced token on).
struct TrialLine {
    size_t step = 0;
    int32_t alt = -1;
    std::string end;     ///< eos, answer, loop or cap
    std::vector<int32_t> ids;
    double ms = 0.0;
};
/// Every TRIAL line of `out`, by step (a later line for a step replaces an earlier one).  Throws std::runtime_error on
/// a TRIAL line it cannot read.
std::map<size_t, TrialLine> parse_trial_lines(const std::string& out);

/// The text between "--- the answer as text ---" and "--- end ---" in strata-poly's stdout (what --prompt prints), or
/// nothing when it is missing.
std::optional<std::string> printed_text(const std::string& out);

/// `s` made safe to put in a prompt: bytes of 0x80 or more become '?', other control characters but newline and tab
/// become spaces, and the text of special tokens ("<|", "<think>", "</think>") is broken up so it encodes as plain text.
std::string prompt_safe(const std::string& s);

/// The last `n` bytes of `s` (cut at a space when one is near), with "..." in front when cut.
std::string tail_of(const std::string& s, size_t n);
/// The first `n` bytes of `s`, with "..." after when cut.
std::string head_of(const std::string& s, size_t n);

struct NotePromptParts {
    std::string task;            ///< the user's prompt
    std::string thinking;        ///< the thinking up to the moment it went wrong (its last part)
    std::string wrote;           ///< the token written there
    std::string better;          ///< the token that led to a passing answer
    std::string failed_answer;   ///< the answer that failed
    std::string judge_message;   ///< what the judge said about it ("" when it said nothing)
    std::string fixed_answer;    ///< the passing answer reached with `better`
};
/// The prompt (for a run with the thinking off) that asks the model for one sentence to read at that moment next time.
/// Every part goes through prompt_safe(); long parts are cut.
std::string note_prompt(const NotePromptParts& p);

/// The note in the model's reply: what follows the last "</think>" if any, its first line with a letter, without a
/// leading "Note:", list mark or quotes, printable ASCII only, white space folded, cut at a word to at most
/// kMaxNoteBytes.  Throws std::runtime_error when nothing is left.
std::string clean_note(const std::string& reply);

}  // namespace strata::poly::jasosa
