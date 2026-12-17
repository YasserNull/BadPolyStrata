// src/jasosa/find.cpp - see find.hpp.
#include "find.hpp"

#include <algorithm>

namespace strata::poly::jasosa {

std::vector<FindCandidate> find_candidates(const Trace& t, float max_gap, int32_t think_end, size_t max_steps, size_t from,
                                           size_t to, const std::function<bool(int32_t)>& skip) {
    std::vector<FindCandidate> out;
    for (size_t i = from; i < t.steps.size() && i < to; ++i) {
        const Step& s = t.steps[i];
        if (think_end >= 0 && s.picked == think_end) break;
        if (s.picked < 0) continue;
        if (skip && skip(s.picked)) continue;
        float picked_logit = 0.f;
        bool found = false;
        for (const Candidate& c : s.top)
            if (c.token == s.picked) {
                picked_logit = c.logit;
                found = true;
            }
        if (!found) continue;
        for (const Candidate& c : s.top) {
            if (c.token == s.picked) continue;
            const float gap = picked_logit - c.logit;
            if (gap <= max_gap && !(skip && skip(c.token))) out.push_back({i, s.picked, c.token, gap});
            break;   // only the likeliest alternative
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const FindCandidate& a, const FindCandidate& b) { return a.gap < b.gap; });
    if (out.size() > max_steps) out.resize(max_steps);
    return out;
}

bool plain_token(const std::string& text) {
    for (unsigned char ch : text)
        if (ch >= 0x80 || (ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z')) return false;
    return true;
}

std::string answer_of(const std::string& text) {
    const size_t at = text.find("</think>");
    if (at == std::string::npos) return "";
    std::string a = text.substr(at + 8);
    const size_t b = a.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    a = a.substr(b);
    while (!a.empty() && (a.back() == ' ' || a.back() == '\t' || a.back() == '\r' || a.back() == '\n')) a.pop_back();
    return a;
}

std::string shell_quote(const std::string& s) {
    std::string q = "'";
    for (char c : s) q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

}  // namespace strata::poly::jasosa
