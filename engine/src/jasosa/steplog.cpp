// src/jasosa/steplog.cpp - see steplog.hpp.
#include "steplog.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <stdexcept>

namespace strata::poly::jasosa {

std::string json_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20 || c >= 0x80) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += (char) c;
                }
        }
    }
    return o;
}

namespace {
std::string num(float v) {
    if (!std::isfinite(v)) return "null";
    char b[32];
    std::snprintf(b, sizeof b, "%.4f", v);
    return b;
}
}  // namespace

std::string step_line(const LogStep& s, const std::function<std::string(int32_t)>& text) {
    std::string o = "{\"step\":" + std::to_string(s.step) + ",\"pos\":" + std::to_string(s.pos) + ",\"token\":" + std::to_string(s.token);
    if (text) o += ",\"text\":\"" + json_escape(text(s.token)) + "\"";
    o += ",\"top\":[";
    for (size_t i = 0; i < s.top.size(); ++i) {
        o += (i ? "," : "") + std::string("[") + std::to_string(s.top[i].token);
        if (text) o += ",\"" + json_escape(text(s.top[i].token)) + "\"";
        o += "," + num(s.top[i].logit) + "]";
    }
    o += "]";
    if (!s.scores.empty()) {
        o += ",\"scores\":[";
        for (size_t i = 0; i < s.scores.size(); ++i) o += (i ? "," : "") + num(s.scores[i]);
        o += "]";
    }
    o += ",\"fires\":[";
    for (size_t i = 0; i < s.fires.size(); ++i)
        o += (i ? "," : "") + std::string("{\"record\":") + std::to_string(s.fires[i].record) + ",\"score\":" + num(s.fires[i].score) +
             ",\"gate\":" + num(s.fires[i].gate) +
             (s.fires[i].from.empty() ? std::string() : ",\"from\":\"" + json_escape(s.fires[i].from) + "\"") + "}";
    o += "]";
    if (s.guard.present)
        o += std::string(",\"guard\":{\"armed\":") + (s.guard.armed ? "true" : "false") + ",\"off\":" + (s.guard.off ? "true" : "false") +
             ",\"raises\":" + std::to_string(s.guard.raises) + ",\"lowers\":" + std::to_string(s.guard.lowers) +
             ",\"blocks\":" + std::to_string(s.guard.blocks) + "}";
    if (s.forced) o += ",\"forced\":\"note\"";
    if (s.note_starts >= 0) o += ",\"note_starts\":" + std::to_string(s.note_starts);
    return o + "}";
}

namespace {

// A reader for the lines step_line writes (and JSON of that shape): objects, arrays, strings, numbers, true/false/null.
struct J {
    enum Kind { Null, Bool, Num, Str, Arr, Obj } kind = Null;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<J> a;
    std::map<std::string, J> o;
};

struct Reader {
    const std::string& t;
    size_t i = 0;
    [[noreturn]] void fail() const { throw std::runtime_error("jasosa: step log: cannot read the line near column " + std::to_string(i)); }
    void ws() { while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\r' || t[i] == '\n')) ++i; }
    bool eat(char c) { ws(); if (i < t.size() && t[i] == c) { ++i; return true; } return false; }
    std::string str() {
        if (!eat('"')) fail();
        std::string r;
        while (i < t.size() && t[i] != '"') {
            if (t[i] == '\\') {
                if (++i >= t.size()) fail();
                switch (t[i]) {
                    case 'n': r += '\n'; break;
                    case 'r': r += '\r'; break;
                    case 't': r += '\t'; break;
                    case 'u': {
                        if (i + 4 >= t.size()) fail();
                        r += (char) std::strtol(t.substr(i + 1, 4).c_str(), nullptr, 16);
                        i += 4;
                        break;
                    }
                    default: r += t[i];
                }
            } else {
                r += t[i];
            }
            ++i;
        }
        if (i >= t.size()) fail();
        ++i;
        return r;
    }
    J value() {
        ws();
        if (i >= t.size()) fail();
        J v;
        if (t[i] == '{') {
            ++i;
            v.kind = J::Obj;
            if (eat('}')) return v;
            do {
                std::string k = str();
                if (!eat(':')) fail();
                v.o[k] = value();
            } while (eat(','));
            if (!eat('}')) fail();
        } else if (t[i] == '[') {
            ++i;
            v.kind = J::Arr;
            if (eat(']')) return v;
            do v.a.push_back(value()); while (eat(','));
            if (!eat(']')) fail();
        } else if (t[i] == '"') {
            v.kind = J::Str;
            v.s = str();
        } else if (t.compare(i, 4, "true") == 0) { v.kind = J::Bool; v.b = true; i += 4;
        } else if (t.compare(i, 5, "false") == 0) { v.kind = J::Bool; i += 5;
        } else if (t.compare(i, 4, "null") == 0) { i += 4; v.n = NAN; v.kind = J::Num;
        } else {
            char* e = nullptr;
            v.n = std::strtod(t.c_str() + i, &e);
            if (e == t.c_str() + i) fail();
            v.kind = J::Num;
            i = (size_t) (e - t.c_str());
        }
        return v;
    }
};

}  // namespace

LoggedStep parse_step_line(const std::string& line) {
    Reader r{line};
    const J v = r.value();
    if (v.kind != J::Obj || !v.o.count("step") || !v.o.count("token")) throw std::runtime_error("jasosa: step log: a line without step and token");
    LoggedStep s;
    s.step = (int64_t) v.o.at("step").n;
    s.token = (int32_t) v.o.at("token").n;
    if (v.o.count("pos")) s.pos = (int64_t) v.o.at("pos").n;
    if (v.o.count("text")) s.text = v.o.at("text").s;
    if (v.o.count("top"))
        for (const J& e : v.o.at("top").a) {
            LogTop t;
            t.token = (int32_t) e.a.at(0).n;
            t.logit = (float) e.a.back().n;
            s.top.push_back(t);
        }
    if (v.o.count("fires")) s.n_fires = v.o.at("fires").a.size();
    if (v.o.count("scores"))
        for (const J& e : v.o.at("scores").a) s.scores.push_back((float) e.n);
    if (v.o.count("guard")) {
        const J& g = v.o.at("guard");
        s.guard = g.o.at("off").b ? "off" : g.o.at("armed").b ? "armed" : "";
    }
    if (v.o.count("forced")) s.forced = true;
    return s;
}

std::vector<LoggedStep> read_log(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("jasosa: cannot read " + path);
    std::vector<LoggedStep> out;
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) out.push_back(parse_step_line(line));
    return out;
}

namespace {
std::string cell(const LoggedStep* s, bool with_text) {
    if (!s) return "-";
    std::string t;
    for (char c : s->text) t += c == '\n' ? std::string("\\n") : std::string(1, c);
    char b[160];
    const float gap = s->top.size() >= 2 ? s->top[0].logit - s->top[1].logit : 0.f;
    std::snprintf(b, sizeof b, "%-14.14s %6d %6.2f%s%s", with_text ? t.c_str() : "", s->token, s->top.empty() ? 0.f : s->top[0].logit,
                  s->n_fires ? " SPY" : s->forced ? " NOTE" : "", s->guard.empty() ? "" : (" " + s->guard).c_str());
    (void) gap;
    return b;
}
}  // namespace

std::string diff_runs(const std::vector<LoggedStep>& a, const std::vector<LoggedStep>& b, size_t context, size_t rows) {
    std::map<int64_t, const LoggedStep*> ma, mb;
    for (const LoggedStep& s : a) ma[s.step] = &s;
    for (const LoggedStep& s : b) mb[s.step] = &s;
    std::vector<int64_t> steps;
    for (const auto& [k, v] : ma) steps.push_back(k);
    for (const auto& [k, v] : mb)
        if (!ma.count(k)) steps.push_back(k);
    std::sort(steps.begin(), steps.end());
    size_t first = steps.size();
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto ia = ma.find(steps[i]), ib = mb.find(steps[i]);
        if (ia == ma.end() || ib == mb.end() || ia->second->token != ib->second->token) {
            first = i;
            break;
        }
    }
    std::string o;
    if (first == steps.size()) return "the two runs have the same tokens at the " + std::to_string(steps.size()) + " steps they share\n";
    o += "first different step: " + std::to_string(steps[first]) + "\n";
    char h[256];
    std::snprintf(h, sizeof h, "%7s | %-30s | %-30s\n", "step", "A: text  id  top logit", "B: text  id  top logit");
    o += h;
    const size_t from = first > context ? first - context : 0, to = std::min(steps.size(), first + rows);
    for (size_t i = from; i < to; ++i) {
        const auto ia = ma.find(steps[i]), ib = mb.find(steps[i]);
        const LoggedStep* sa = ia == ma.end() ? nullptr : ia->second;
        const LoggedStep* sb = ib == mb.end() ? nullptr : ib->second;
        const bool same = sa && sb && sa->token == sb->token;
        std::snprintf(h, sizeof h, "%7lld%s| %-30s | %-30s\n", (long long) steps[i], same ? " " : "*", cell(sa, true).c_str(), cell(sb, true).c_str());
        o += h;
    }
    return o;
}

}  // namespace strata::poly::jasosa
