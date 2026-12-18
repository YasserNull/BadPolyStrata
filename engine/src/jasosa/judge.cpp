// src/jasosa/judge.cpp - see judge.hpp.
#include "judge.hpp"

#include "find.hpp"   // shell_quote

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <sys/wait.h>

namespace strata::poly::jasosa {

Judge::Judge(const std::string& expect, const std::string& command) : expect_(expect), command_(command) {
    if (expect_.empty() && command_.empty()) throw std::invalid_argument("jasosa: a judge needs --expect REGEX or --judge CMD");
    if (!expect_.empty()) {
        try {
            re_ = std::regex(expect_, std::regex::ECMAScript);
        } catch (const std::regex_error& e) {
            throw std::invalid_argument("jasosa: --expect is not a regular expression: " + std::string(e.what()));
        }
    }
}

std::string Judge::describe() const {
    std::string s;
    if (!expect_.empty()) s += "/" + expect_ + "/";
    if (!command_.empty()) s += (s.empty() ? "`" : " and `") + command_ + "`";
    return s;
}

Verdict Judge::operator()(const std::string& answer) const {
    Verdict v;
    if (answer.empty()) {
        v.message = "no answer: the thinking did not close";
        return v;
    }
    if (!expect_.empty() && !std::regex_search(answer, re_)) {
        v.message = "the answer does not match /" + expect_ + "/";
        return v;
    }
    if (command_.empty()) {
        v.pass = true;
        v.message = "the answer matches /" + expect_ + "/";
        return v;
    }
    namespace fs = std::filesystem;
    const fs::path file = fs::temp_directory_path() /
                          ("jasosa_answer_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + ".txt");
    {
        std::ofstream f(file, std::ios::binary);
        f << answer;
        if (!f) throw std::runtime_error("jasosa: cannot write " + file.string());
    }
    const std::string cmd = "JASOSA_ANSWER=" + shell_quote(file.string()) + " sh -c " + shell_quote(command_) + " < " +
                            shell_quote(file.string()) + " 2>&1";
    std::string out;
    int raw = -1;
    if (FILE* p = popen(cmd.c_str(), "r")) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, p)) > 0)
            if (out.size() < kMaxMessage) out.append(buf, n);
        raw = pclose(p);
    }
    std::error_code ec;
    fs::remove(file, ec);
    if (out.size() > kMaxMessage) out.resize(kMaxMessage);
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ' || out.back() == '\r')) out.pop_back();
    v.message = out;
    if (raw == -1 || !WIFEXITED(raw)) {
        v.error = true;
        v.status = -1;
        if (v.message.empty()) v.message = "the judge did not run or was killed";
        return v;
    }
    v.status = WEXITSTATUS(raw);
    v.pass = v.status == 0;
    v.error = v.status != 0 && v.status != 1;
    return v;
}

std::string first_line(const std::string& s, size_t n) {
    std::string o = s.substr(0, s.find('\n'));
    if (o.size() > n) o = o.substr(0, n) + "...";
    return o;
}

}  // namespace strata::poly::jasosa
