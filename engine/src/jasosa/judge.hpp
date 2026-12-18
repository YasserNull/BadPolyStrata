// src/jasosa/judge.hpp - what says whether an answer is right (NOTES.md, part 4): a regular expression, or a command
// that reads the answer (a compiler, a test, a checker the user writes).  `find` and `learn` use it; nothing in the
// engine does.
//
//   --expect REGEX   the answer (what follows </think>) matches REGEX (ECMAScript)
//   --judge CMD      `sh -c CMD` gets the answer on its stdin and its file name in $JASOSA_ANSWER; exit 0 passes,
//                    exit 1 fails, and what it prints (stdout and stderr) is kept as the reason.  Any other exit is a
//                    judge that broke (a missing program, a crash, a timeout): an error, never a plain fail.
//
// Both may be given: then the answer must pass both.
#pragma once

#include <regex>
#include <string>

namespace strata::poly::jasosa {

struct Verdict {
    bool pass = false;
    bool error = false;     ///< the judge itself broke (exit status other than 0 or 1); pass is false
    int status = 0;         ///< the command's exit status (0 for a regular expression)
    std::string message;    ///< what the command printed, cut to kMaxMessage bytes; for a regex: "matches" or "does not match"
};

class Judge {
public:
    static constexpr size_t kMaxMessage = 4000;
    /// Throws std::invalid_argument when both are empty or the regular expression does not compile.
    Judge(const std::string& expect, const std::string& command);
    /// An empty answer (the thinking never closed) fails without running anything.
    Verdict operator()(const std::string& answer) const;
    /// For a line of output: "/REGEX/", "`CMD`" or both.
    std::string describe() const;
    bool has_command() const { return !command_.empty(); }

private:
    std::string expect_;
    std::regex re_;
    std::string command_;
};

/// The first line of `s`, cut to `n` bytes (for a table row).
std::string first_line(const std::string& s, size_t n = 100);

}  // namespace strata::poly::jasosa
