// src/jasosa/trials.cpp - see trials.hpp.
#include "trials.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace strata::poly::jasosa {

TrialPlan parse_trials(const std::string& text) {
    std::istringstream in(text);
    std::string line;
    TrialPlan plan;
    if (!std::getline(in, line) || line.empty()) throw std::invalid_argument("trials: the first line (the picks) is missing");
    {
        std::istringstream ids(line);
        std::string item;
        while (std::getline(ids, item, ',')) {
            size_t used = 0;
            long long v = 0;
            try {
                v = std::stoll(item, &used);
            } catch (const std::exception&) {
                throw std::invalid_argument("trials: a pick is not an id: " + item);
            }
            if (used != item.size() || v < 0) throw std::invalid_argument("trials: a pick is not an id: " + item);
            plan.picks.push_back((int32_t) v);
        }
    }
    if (plan.picks.empty()) throw std::invalid_argument("trials: no picks");
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream row(line);
        long long step = -1, alt = -1;
        std::string extra;
        if (!(row >> step >> alt) || (row >> extra) || step < 0 || alt < 0)
            throw std::invalid_argument("trials: a trial line is not \"STEP ALT\": " + line);
        if ((size_t) step >= plan.picks.size())
            throw std::invalid_argument("trials: step " + std::to_string(step) + " is outside the " +
                                        std::to_string(plan.picks.size()) + " picks");
        plan.trials.push_back({(size_t) step, (int32_t) alt});
    }
    std::stable_sort(plan.trials.begin(), plan.trials.end(), [](const Trial& a, const Trial& b) { return a.step < b.step; });
    return plan;
}

TrialPlan load_trials(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("trials: cannot read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_trials(ss.str());
}

}  // namespace strata::poly::jasosa
