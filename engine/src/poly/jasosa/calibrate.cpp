// src/poly/jasosa/calibrate.cpp - setting a record's threshold from paths that must and must not fire.
#include "calibrate.hpp"

#include "key.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace strata::poly::jasosa {

float path_score(const Record& r, const Path& p) {
    double s = 0.0;
    for (const Key& k : r.keys) {
        auto it = std::find_if(p.begin(), p.end(), [&](const Key& x) { return x.layer == k.layer; });
        if (it == p.end()) return NAN;
        s += cosine(k, *it);
    }
    return r.keys.empty() ? NAN : (float) (s / (double) r.keys.size());
}

Calibration calibrate(const Record& r, const std::vector<Path>& fire, const std::vector<Path>& quiet, float floor,
                      float margin) {
    Calibration c;
    for (const Path& p : fire) {
        const float s = path_score(r, p);
        if (std::isnan(s)) throw std::invalid_argument("jasosa: a path that must fire lacks a layer the record needs");
        c.lowest_fire = std::min(c.lowest_fire, s);
    }
    for (const Path& p : quiet) {
        const float s = path_score(r, p);
        if (!std::isnan(s)) c.highest_quiet = std::max(c.highest_quiet, s);
    }
    constexpr float kTop = 0.999f;   // a threshold of 1 never fires; the file refuses it
    if (quiet.empty()) {
        c.ok = true;
        c.threshold = std::clamp(c.lowest_fire - margin, floor, kTop);
        if (c.threshold >= c.lowest_fire) c.threshold = std::max(-0.999f, c.lowest_fire - 1e-3f);
        return c;
    }
    c.ok = c.lowest_fire > c.highest_quiet;
    if (c.ok) c.threshold = std::min(kTop, 0.5f * (c.lowest_fire + c.highest_quiet));
    return c;
}

}  // namespace strata::poly::jasosa
