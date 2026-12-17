// src/jasosa/resume.cpp - see resume.hpp.
#include "resume.hpp"

#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace strata::poly::jasosa {

std::vector<int32_t> parse_resume_ids(const std::string& line, long long k) {
    std::vector<int32_t> all;
    size_t at = 0;
    while (at < line.size()) {
        size_t comma = line.find(',', at);
        if (comma == std::string::npos) comma = line.size();
        std::string part = line.substr(at, comma - at);
        while (!part.empty() && (part.back() == '\r' || part.back() == '\n' || part.back() == ' ')) part.pop_back();
        char* end = nullptr;
        const long v = std::strtol(part.c_str(), &end, 10);
        if (part.empty() || *end != '\0' || v < 0) throw std::invalid_argument("jasosa: resume ids: cannot read '" + part + "'");
        all.push_back((int32_t) v);
        at = comma + 1;
    }
    if (all.empty()) throw std::runtime_error("jasosa: the resume file has no ids");
    if (k < 0 || k > (long long) all.size())
        throw std::out_of_range("jasosa: --resume-at " + std::to_string(k) + " is outside the " + std::to_string(all.size()) +
                                " ids of the resume file");
    all.resize((size_t) k);
    return all;
}

std::vector<int32_t> load_resume_ids(const std::string& path, long long k) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("jasosa: cannot read " + path);
    std::string line;
    std::getline(f, line);
    return parse_resume_ids(line, k);
}

}  // namespace strata::poly::jasosa
