// src/jasosa/steplog.hpp - STRATA_JASOSA_LOG=FILE.jsonl: one JSON line per step of a run, and `jasosa_tool diff`.
//
//   {"step":N,"pos":P,"token":ID,"text":"..","top":[[ID,"text",LOGIT],...],"scores":[..],"fires":[{"record":I,"score":S,"gate":G,"from":"F #K"}],
//    "guard":{"armed":B,"off":B,"raises":N,"lowers":N,"blocks":N}}
//
// "top" are the 8 likeliest tokens of the logits the token was picked from (after the spy and the loop guard); "scores"
// is every record's cosine at this step (a spy only); "guard" is the loop guard's state after the pick (a guard only).
// "step" counts from the first generated token of the full run, so a resumed run's lines carry its offset.
// A note's tokens carry "forced":"note"; the step after which a note goes in carries "note_starts":RECORD (with
// STRATA_JASOSA_NOTES=MAX:0 the note starts at once, so that step is also the note's first, forced, token).
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

struct LogTop {
    int32_t token = -1;
    float logit = 0.f;
};
struct LogFire {
    size_t record = 0;
    float score = 0.f, gate = 0.f;
    std::string from;   ///< "a.jssa #0": the record's file and its number there ("" leaves it out)
};
struct LogGuard {
    bool present = false, armed = false, off = false;
    int raises = 0, lowers = 0, blocks = 0;
};
struct LogStep {
    int64_t step = 0, pos = 0;
    int32_t token = -1;
    std::vector<LogTop> top;
    std::vector<float> scores;
    std::vector<LogFire> fires;
    LogGuard guard;
    bool forced = false;         ///< the token was a note's, forced (no spy, no guard acted)
    int64_t note_starts = -1;    ///< a note (this record's) goes in after this token, or at it (wait 0)
};

/// `s` as a JSON string body (no quotes): quotes, backslashes and control characters escaped, the bytes of a split
/// UTF-8 character as \u00XX.
std::string json_escape(const std::string& s);

/// The line for a step (no newline).  `text` gives a token's text (nullptr: no text fields).
std::string step_line(const LogStep& s, const std::function<std::string(int32_t)>& text);

/// The step lines of a run read back, for diff.  Throws std::runtime_error on a line it cannot read.
struct LoggedStep {
    int64_t step = 0, pos = 0;
    int32_t token = -1;
    std::string text;
    std::vector<LogTop> top;
    size_t n_fires = 0;
    std::vector<float> scores;
    std::string guard;   ///< "armed", "off" or ""
    bool forced = false;
};
LoggedStep parse_step_line(const std::string& line);
std::vector<LoggedStep> read_log(const std::string& path);

/// The steps of two runs side by side from the first step where their tokens differ (with `context` steps before it and
/// `rows` from it).  Steps are matched by their "step" number.  The text ends in a newline.
std::string diff_runs(const std::vector<LoggedStep>& a, const std::vector<LoggedStep>& b, size_t context = 3, size_t rows = 20);

}  // namespace strata::poly::jasosa
