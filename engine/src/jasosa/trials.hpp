// src/jasosa/trials.hpp - strata-poly --trials FILE: many trials of one run in one process (see trials.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::poly::jasosa {

/// One trial: at step `step` of the run, the token `alt` is forced instead of the one the run picked there.
struct Trial {
    size_t step = 0;
    int32_t alt = -1;
};

/// What the file asks for: the run's own picks (the first step's picks are picks[0], and every trial's step is an
/// index into them), and the trials sorted by step (the order they run in; equal steps keep their file order).
struct TrialPlan {
    std::vector<int32_t> picks;
    std::vector<Trial> trials;
};

/// The file: its first line is the picks, comma-separated as in --resume-ids; every line after it is "STEP ALT".
/// Throws std::runtime_error when the file cannot be read, and std::invalid_argument on a line it cannot read, a
/// step outside the picks, or a negative id.
TrialPlan load_trials(const std::string& path);

/// The same from its text.
TrialPlan parse_trials(const std::string& text);

}  // namespace strata::poly::jasosa
