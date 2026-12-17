// src/jasosa/tool.cpp - jasosa_tool: the person's side of training mode.  It shows a trace's steps, makes the
// step where the wrong reasoning started into a record, sets a record's threshold from other paths, and lists a file.
// Tokens are ids; with --model M.gguf show and mark also print their text, from that file's vocabulary (text.hpp).
#include "calibrate.hpp"
#include "fingerprint.hpp"
#include "text.hpp"
#include "trace.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly::jasosa;

namespace {

const char* const kUsage =
    "usage:\n"
    "  jasosa_tool show TRACE.jstr [--model M.gguf]\n"
    "      every step: its position, the token picked, the layers kept, the experts, the likeliest tokens;\n"
    "      with --model their text too, and the trace's whole text at the end\n"
    "  jasosa_tool mark TRACE.jstr STEP --out FILE.jssa [--alt ID|none] [--strength S] [--margin M] [--threshold T]\n"
    "                   [--layers L,L|out] [--no-route] [--model M.gguf]\n"
    "      the step where the wrong reasoning started, as a record added to FILE.jssa (made if missing)\n"
    "  jasosa_tool calibrate FILE.jssa RECORD [--fire TRACE.jstr:STEP]... [--quiet TRACE.jstr:STEP]...\n"
    "      set the record's threshold between the paths it must fire on and those it must stay quiet on\n"
    "  jasosa_tool info FILE.jssa\n"
    "      the file's model and records\n"
    "STEP is the step's number as show lists it.  Layer 'out' is the output row.\n";

[[noreturn]] void usage_error(const std::string& why) {
    std::fprintf(stderr, "jasosa_tool: %s\n%s", why.c_str(), kUsage);
    std::exit(2);
}

long long number(const std::string& s, const char* what) {
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0') usage_error(std::string("not a number for ") + what + ": " + s);
    return v;
}

float real(const std::string& s, const char* what) {
    char* end = nullptr;
    const float v = std::strtof(s.c_str(), &end);
    if (s.empty() || *end != '\0') usage_error(std::string("not a number for ") + what + ": " + s);
    return v;
}

std::string layer_name(uint16_t l) { return l == kOutputLayer ? "out" : std::to_string(l); }

std::vector<int> parse_layers(const std::string& s) {
    std::vector<int> out;
    size_t at = 0;
    while (at <= s.size()) {
        const size_t comma = s.find(',', at);
        const std::string part = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        out.push_back(part == "out" ? (int) kOutputLayer : (int) number(part, "--layers"));
        if (comma == std::string::npos) break;
        at = comma + 1;
    }
    return out;
}

const Step& step_of(const Trace& t, long long i, const std::string& path) {
    if (i < 0 || (size_t) i >= t.steps.size())
        throw std::runtime_error("jasosa_tool: " + path + " has no step " + std::to_string(i) + " (it has " +
                                 std::to_string(t.steps.size()) + ")");
    return t.steps[(size_t) i];
}

// A token's id, and its text in [..] when there is a vocabulary
std::string tok(const Vocab* v, int32_t id) {
    return v ? std::to_string(id) + "[" + v->show(id) + "]" : std::to_string(id);
}

std::unique_ptr<Vocab> vocab_of(const std::string& model) {
    return model.empty() ? nullptr : std::make_unique<Vocab>(Vocab::load(model));
}

int show(const std::string& path, const std::string& model) {
    const std::unique_ptr<Vocab> v = vocab_of(model);
    const Trace t = load_trace(path);
    std::printf("trace %s: model %016llx, width %u, vocabulary %u, %zu steps\n", path.c_str(),
                (unsigned long long) t.header.model_id, t.header.n_embd, t.header.n_vocab, t.steps.size());
    for (size_t i = 0; i < t.steps.size(); ++i) {
        const Step& s = t.steps[i];
        std::string layers;
        for (const Key& k : s.keys) layers += (layers.empty() ? "" : ",") + layer_name(k.layer);
        std::string top;
        for (const Candidate& c : s.top) top += " " + tok(v.get(), c.token) + "(" + std::to_string(c.logit) + ")";
        std::printf("step %zu  pos %lld  picked %s  layers %s  experts %zu  top%s\n", i, (long long) s.pos,
                    tok(v.get(), s.picked).c_str(), layers.empty() ? "-" : layers.c_str(), s.route.size(), top.c_str());
    }
    if (v) {
        std::vector<int32_t> picked;
        for (const Step& s : t.steps) picked.push_back(s.picked);
        std::printf("--- the trace as text ---\n%s\n--- end ---\n", v->decode(picked).c_str());
    }
    return 0;
}

int mark_cmd(const std::vector<std::string>& a) {
    if (a.size() < 3) usage_error("mark needs a trace and a step");
    const std::string trace_path = a[1];
    const long long step = number(a[2], "STEP");
    std::string out, model;
    MarkOptions o;
    for (size_t i = 3; i < a.size(); ++i) {
        const auto val = [&]() -> const std::string& {
            if (i + 1 >= a.size()) usage_error(a[i] + " needs a value");
            return a[++i];
        };
        if (a[i] == "--out") out = val();
        else if (a[i] == "--alt") {
            const std::string& v = val();
            o.alt = v == "none" ? -1 : (int32_t) number(v, "--alt");
        } else if (a[i] == "--strength") {
            o.strength = real(val(), "--strength");
            o.strength_set = true;
        } else if (a[i] == "--margin") o.margin = real(val(), "--margin");
        else if (a[i] == "--threshold") o.threshold = real(val(), "--threshold");
        else if (a[i] == "--layers") o.layers = parse_layers(val());
        else if (a[i] == "--no-route") o.with_route = false;
        else if (a[i] == "--model") model = val();
        else usage_error("unknown option " + a[i]);
    }
    if (out.empty()) usage_error("mark needs --out FILE.jssa");
    const std::unique_ptr<Vocab> v = vocab_of(model);
    const Trace t = load_trace(trace_path);
    MarkReport rep;
    const Record r = mark(step_of(t, step, trace_path), o, &rep);
    Fingerprints f;
    if (std::filesystem::exists(out)) {
        f = load(out);
        if (f.header.model_id != t.header.model_id || f.header.n_embd != t.header.n_embd ||
            f.header.n_vocab != t.header.n_vocab)
            throw std::runtime_error("jasosa_tool: " + out + " was made for another model than " + trace_path);
    } else {
        f.header = t.header;
    }
    f.records.push_back(r);
    save(out, f);
    std::printf("record %zu in %s: bad %s, alternative %s, threshold %.3f, strength %.2f, %zu keys, %zu experts\n",
                f.records.size() - 1, out.c_str(), tok(v.get(), r.bad_token).c_str(),
                r.alt_token < 0 ? "none" : tok(v.get(), r.alt_token).c_str(), r.threshold, r.strength, r.keys.size(),
                r.route.size());
    if (rep.automatic) {
        std::printf("strength %.2f chosen automatically (set by the %s%s): at this step the alternative ends %.2f above the "
                    "bad token",
                    rep.strength, rep.term, std::string(rep.term) == "minimum" ? " floor" : "", rep.over_bad);
        if (rep.has_other) std::printf(" and %.2f above the best other token\n", rep.over_other);
        else std::printf(" (no other token kept)\n");
        if (rep.capped)
            std::printf("warning: the margin %.2f is not reached within the maximum strength %.2f; set --strength or "
                        "--margin\n", o.margin, o.strength_max);
    }
    return 0;
}

Path path_ref(const std::string& ref) {
    const size_t colon = ref.rfind(':');
    if (colon == std::string::npos) usage_error("a path is TRACE.jstr:STEP, not " + ref);
    const std::string file = ref.substr(0, colon);
    const Trace t = load_trace(file);
    return step_of(t, number(ref.substr(colon + 1), "STEP"), file).keys;
}

int calibrate_cmd(const std::vector<std::string>& a) {
    if (a.size() < 3) usage_error("calibrate needs a file and a record");
    const std::string file = a[1];
    const long long idx = number(a[2], "RECORD");
    std::vector<Path> fire, quiet;
    for (size_t i = 3; i < a.size(); ++i) {
        if (i + 1 >= a.size()) usage_error(a[i] + " needs a value");
        if (a[i] == "--fire") fire.push_back(path_ref(a[++i]));
        else if (a[i] == "--quiet") quiet.push_back(path_ref(a[++i]));
        else usage_error("unknown option " + a[i]);
    }
    Fingerprints f = load(file);
    if (idx < 0 || (size_t) idx >= f.records.size())
        throw std::runtime_error("jasosa_tool: " + file + " has no record " + std::to_string(idx));
    Record& r = f.records[(size_t) idx];
    const Calibration c = calibrate(r, fire, quiet);
    std::printf("lowest firing score %.4f, highest quiet score %.4f\n", c.lowest_fire, c.highest_quiet);
    if (!c.ok) {
        std::fprintf(stderr, "jasosa_tool: a quiet path is as close as a firing one: no threshold tells them apart; "
                             "mark more layers or another step\n");
        return 1;
    }
    std::printf("record %lld: threshold %.4f -> %.4f\n", idx, r.threshold, c.threshold);
    r.threshold = c.threshold;
    save(file, f);
    return 0;
}

int info(const std::string& path) {
    const Fingerprints f = load(path);
    std::printf("fingerprints %s: model %016llx, width %u, vocabulary %u, %zu records\n", path.c_str(),
                (unsigned long long) f.header.model_id, f.header.n_embd, f.header.n_vocab, f.records.size());
    for (size_t i = 0; i < f.records.size(); ++i) {
        const Record& r = f.records[i];
        std::string layers;
        for (const Key& k : r.keys) layers += (layers.empty() ? "" : ",") + layer_name(k.layer);
        std::printf("record %zu  bad %d  alt %d  threshold %.4f  strength %.2f  layers %s  experts %zu\n", i,
                    r.bad_token, r.alt_token, r.threshold, r.strength, layers.c_str(), r.route.size());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> a(argv + 1, argv + argc);
    if (a.empty() || a[0] == "-h" || a[0] == "--help") {
        std::fputs(kUsage, a.empty() ? stderr : stdout);
        return a.empty() ? 2 : 0;
    }
    try {
        if (a[0] == "show" && a.size() == 2) return show(a[1], "");
        if (a[0] == "show" && a.size() == 4 && a[2] == "--model") return show(a[1], a[3]);
        if (a[0] == "mark") return mark_cmd(a);
        if (a[0] == "calibrate") return calibrate_cmd(a);
        if (a[0] == "info" && a.size() == 2) return info(a[1]);
        usage_error("unknown command or wrong arguments");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
