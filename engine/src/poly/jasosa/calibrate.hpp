// src/poly/jasosa/calibrate.hpp - a record's threshold from the paths it must fire on and the paths it must stay
// quiet on: the same token after another prompt, say.  This is what makes the spy see the context and not the word.
#pragma once

#include "jasosa.hpp"

#include <vector>

namespace strata::poly::jasosa {

/// A path as a trace step keeps it: one key per layer.
using Path = std::vector<Key>;

struct Calibration {
    bool ok = false;             ///< false: a quiet path is as close as a firing one, no threshold tells them apart
    float threshold = 0.f;       ///< the threshold to use when ok
    float lowest_fire = 1.f;     ///< the lowest score of the paths that must fire (1 when none was given)
    float highest_quiet = -1.f;  ///< the highest score of the paths that must stay quiet (-1 when none was given)
};

/// The score the spy would give the path: the mean cosine of the record's keys with the path's keys at their layers.
/// NaN when the path lacks a layer the record needs (the spy never fires on it).
float path_score(const Record& r, const Path& p);

/// The threshold halfway between the closest quiet path and the farthest firing one.  With no quiet path it is
/// `margin` under the lowest firing score, and never under `floor`.  Throws std::invalid_argument when a path that
/// must fire lacks a layer the record needs.
Calibration calibrate(const Record& r, const std::vector<Path>& fire, const std::vector<Path>& quiet,
                      float floor = 0.5f, float margin = 0.05f);

}  // namespace strata::poly::jasosa
