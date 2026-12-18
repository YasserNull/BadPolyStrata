// src/jasosa/tool.cpp - jasosa_tool: the person's side of training mode.  It shows a trace's steps, makes the
// step where the wrong reasoning started into a record, sets a record's threshold from other paths, and lists a file.
// Tokens are ids; with --model M.gguf show and mark also print their text, from that file's vocabulary (text.hpp).
#include "calibrate.hpp"
#include "find.hpp"
#include "judge.hpp"
#include "steplog.hpp"
#include "fingerprint.hpp"
#include "notes.hpp"
#include "text.hpp"
#include "trace.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <sstream>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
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
    "                   [--layers L,L|out] [--no-route] [--model M.gguf] [--note TEXT [--action note|both]]\n"
    "      the step where the wrong reasoning started, as a record added to FILE.jssa (made if missing);\n"
    "      with --note the record writes TEXT into the thinking when it fires (STRATA_JASOSA_NOTES) instead of\n"
    "      penalizing the token (--action both: it does both); TEXT is printable ASCII, at most 400 bytes\n"
    "  jasosa_tool calibrate FILE.jssa RECORD [--fire TRACE.jstr:STEP]... [--quiet TRACE.jstr:STEP]...\n"
    "      set the record's threshold between the paths it must fire on and those it must stay quiet on\n"
    "  jasosa_tool find --trace T.jstr --model M.gguf --prompt TEXT (--expect REGEX | --judge CMD) [--gap 2.0] [--max-steps 40]\n"
    "                   [--run F.jssa] [--loop N:C] [--max-new 4096] [--from S] [--to S] [--full-answer] [--no-think] [--include-plain] [--dry-run] [--separate] [--trial-max-new 1500]\n"
    "                   [--bin strata-poly]\n"
    "      for each step of the thinking whose top-2 gap is small: resume from there with the second choice forced\n"
    "      (strata-poly --resume-ids, a jasosa run, STRATA_GPU_EXPERTS as in the environment), stop after the answer's\n"
    "      first paragraph (not with --full-answer) and say whether the answer matches REGEX;\n"
    "      steps whose picked or tried token is only white space or punctuation are left out unless --include-plain\n"
    "  jasosa_tool score FILE.jssa RECORD TRACE.jstr...\n"
    "      how close the record comes to each trace, step by step: the best step and the steps at or above its threshold\n"
    "  jasosa_tool diff A.jsonl B.jsonl [--context 3] [--rows 20]\n"
    "      two step logs (STRATA_JASOSA_LOG) side by side from the first step whose tokens differ\n"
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
    std::string out, model, note, action;
    bool has_note = false;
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
        else if (a[i] == "--note") {
            note = val();
            has_note = true;
        } else if (a[i] == "--action") action = val();
        else usage_error("unknown option " + a[i]);
    }
    if (out.empty()) usage_error("mark needs --out FILE.jssa");
    if (!action.empty() && !has_note) usage_error("--action goes with --note");
    if (!action.empty() && action != "note" && action != "both") usage_error("--action is note or both, not " + action);
    if (has_note)
        if (const std::string why = check_note(note); !why.empty()) usage_error("--note " + why);
    const std::unique_ptr<Vocab> v = vocab_of(model);
    const Trace t = load_trace(trace_path);
    MarkReport rep;
    Record r = mark(step_of(t, step, trace_path), o, &rep);
    if (has_note) {
        r.action = action == "both" ? kActBoth : kActNote;
        r.note = note;
        if (v) {   // the note as the engine will write it, with the default frame around it
            Fingerprints one{t.header, {r}};
            const std::vector<NoteText> nt = note_texts(one, NoteConfig{}, *v);
            std::printf("the note is %zu tokens with the default frame around it\n", nt.at(0).ids.size());
        }
    }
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
    if (has_note) std::printf("action %s, note: %s\n", action == "both" ? "both (penalty and note)" : "note (no penalty)", r.note.c_str());
    if (rep.automatic && (r.action & kActPenalty)) {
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

// score FILE.jssa RECORD TRACE.jstr...: how close the record comes to each trace, step by step (the spy's own score:
// the mean cosine of the record's keys with the step's keys at their layers).  Prints the best step and every step
// at or above the record's threshold.
int score_cmd(const std::vector<std::string>& a) {
    if (a.size() < 4) usage_error("score needs a file, a record and at least one trace");
    const long long idx = number(a[2], "RECORD");
    Fingerprints f = load(a[1]);
    if (idx < 0 || (size_t) idx >= f.records.size())
        throw std::runtime_error("jasosa_tool: " + a[1] + " has no record " + std::to_string(idx));
    const Record& r = f.records[(size_t) idx];
    std::printf("record %lld: bad %d alt %d threshold %.4f strength %.2f\n", idx, r.bad_token, r.alt_token, r.threshold, r.strength);
    for (size_t i = 3; i < a.size(); ++i) {
        const Trace t = load_trace(a[i]);
        float best = -2.f;
        size_t best_step = 0, at_or_above = 0;
        std::string first;
        for (size_t n = 0; n < t.steps.size(); ++n) {
            const float v = path_score(r, t.steps[n].keys);
            if (std::isnan(v)) continue;
            if (v > best) { best = v; best_step = n; }
            if (v >= r.threshold) {
                first += " " + std::to_string(n) + "(" + std::to_string(v).substr(0, 6) + ")";
                ++at_or_above;
            }
        }
        std::printf("%s: best %.4f at step %zu; %zu steps at or above %.2f%s\n", a[i].c_str(), best, best_step, at_or_above,
                    r.threshold, at_or_above ? (" (" + first + ")").c_str() : "");
    }
    return 0;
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

// find: for the steps of a trace that were close calls, resume from the step with the second choice forced and see
// whether the answer comes out right.  It runs strata-poly (next to this tool, or --bin) once per step.
int find_cmd(const std::vector<std::string>& a) {
    std::string trace_path, model, prompt, expect, judge_cmd, bin, run_file, loop;
    float gap = 2.f;
    long long max_steps = 40, max_new = 4096, from = 0, to = -1;
    bool plain = false, dry_run = false, separate = false;
    long long trial_max_new = 1500;
    bool early = true, think = true;
    for (size_t i = 1; i < a.size(); ++i) {
        const auto val = [&]() -> const std::string& {
            if (i + 1 >= a.size()) usage_error(a[i] + " needs a value");
            return a[++i];
        };
        if (a[i] == "--trace") trace_path = val();
        else if (a[i] == "--model") model = val();
        else if (a[i] == "--prompt") prompt = val();
        else if (a[i] == "--expect") expect = val();
        else if (a[i] == "--judge") judge_cmd = val();
        else if (a[i] == "--gap") gap = real(val(), "--gap");
        else if (a[i] == "--max-steps") max_steps = number(val(), "--max-steps");
        else if (a[i] == "--max-new") max_new = number(val(), "--max-new");
        else if (a[i] == "--from") from = number(val(), "--from");
        else if (a[i] == "--to") to = number(val(), "--to");
        else if (a[i] == "--bin") bin = val();
        else if (a[i] == "--run") run_file = val();
        else if (a[i] == "--loop") loop = val();
        else if (a[i] == "--full-answer") early = false;
        else if (a[i] == "--no-think") think = false;
        else if (a[i] == "--include-plain") plain = true;
        else if (a[i] == "--dry-run") dry_run = true;
        else if (a[i] == "--separate") separate = true;
        else if (a[i] == "--trial-max-new") trial_max_new = number(val(), "--trial-max-new");
        else usage_error("unknown option " + a[i]);
    }
    if (trace_path.empty() || model.empty() || prompt.empty() || (expect.empty() && judge_cmd.empty()))
        usage_error("find needs --trace, --model, --prompt and --expect or --judge");
    if (bin.empty()) bin = (std::filesystem::read_symlink("/proc/self/exe").parent_path() / "strata-poly").string();
    const Judge judge(expect, judge_cmd);
    if (judge.has_command() && early)
        std::printf("note: with --judge the answer is cut after its first paragraph unless --full-answer is given\n");
    int judge_errors = 0;
    // a row's verdict; a broken judge is said once per row and counted
    const auto judged = [&](const std::string& ans) {
        const Verdict jv = judge(ans);
        if (jv.error) {
            ++judge_errors;
            std::printf("        the judge broke (exit %d): %s\n", jv.status, first_line(jv.message).c_str());
        }
        return jv;
    };
    const Vocab v = Vocab::load(model);
    const int32_t think_end = v.encode("</think>").at(0);
    const Trace t = load_trace(trace_path);
    std::vector<int32_t> picked;
    for (const Step& s : t.steps) picked.push_back(s.picked);
    const std::string original = answer_of(v.decode(picked));
    const Verdict own = judge(original);
    if (own.error) throw std::runtime_error("jasosa_tool: the judge broke on the trace's own answer (exit " + std::to_string(own.status) + "): " + own.message);
    std::printf("trace %s: %zu steps; its own answer %s %s\n", trace_path.c_str(), t.steps.size(),
                own.pass ? "passes" : "fails", judge.describe().c_str());
    if (!own.pass && judge.has_command()) std::printf("  the judge says: %s\n", first_line(own.message, 200).c_str());
    const std::vector<FindCandidate> cands = find_candidates(
        t, gap, think_end, (size_t) max_steps, (size_t) from, to < 0 ? (size_t) -1 : (size_t) to,
        plain ? std::function<bool(int32_t)>() : [&v](int32_t id) { return plain_token(v.decode({id})); });
    std::printf("%zu steps in the thinking with a gap of at most %.2f to the second choice (the %lld smallest gaps), each resumed with the second choice forced%s\n",
                cands.size(), gap, max_steps, early ? ", stopped after the answer's first paragraph" : "");
    std::printf("%6s  %-16s %-16s %6s  %-5s  answer\n", "step", "picked", "tried", "gap", "fixed");
    if (dry_run) {
        for (const FindCandidate& c : cands)
            std::printf("%6zu  %-16s %-16s %6.2f  %s\n", c.step, tok(&v, c.picked).c_str(), tok(&v, c.alt).c_str(), c.gap, "-");
        std::printf("dry run: %zu candidates, no trials run\n", cands.size());
        return 0;
    }
    if (!separate) {
        // one strata-poly process for every candidate (--trials): the run's picks go through once, and each trial starts
        // from the state saved at its step.  The trials run without the spy and the loop setting, so those need --separate.
        if (!run_file.empty() || !loop.empty()) usage_error("--run and --loop need --separate: the trials run without them");
        if (cands.empty()) {
            std::printf("dry run or no candidates: nothing to trial\n");
            return 0;
        }
        size_t last = 0;
        for (const FindCandidate& c : cands) last = std::max(last, c.step);
        const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("jasosa_trials_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(dir);
        {
            std::ofstream f(dir / "trials.txt");
            for (size_t i = 0; i <= last; ++i) f << picked[i] << (i < last ? ',' : '\n');
            for (const FindCandidate& c : cands) f << c.step << ' ' << c.alt << '\n';
        }
        std::string cmd = shell_quote(bin) + " --model " + shell_quote(model) + " --prompt " + shell_quote(prompt) + " --trials " +
                          shell_quote((dir / "trials.txt").string()) + " --trial-max-new " + std::to_string(trial_max_new);
        if (!early) cmd += " --trial-full";
        if (!think) cmd += " --no-think";
        cmd += " 2>" + shell_quote((dir / "err").string());
        std::printf("one strata-poly process runs all of them; each trial is capped at %lld new tokens and ends at a loop%s\n", trial_max_new,
                    early ? ", or after the answer's first paragraph" : "");
        std::fflush(stdout);
        const auto t0 = std::chrono::steady_clock::now();
        std::string out;
        if (FILE* p = popen(cmd.c_str(), "r")) {
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
            pclose(p);
        }
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::map<size_t, std::string> lines;
        std::istringstream in(out);
        for (std::string line; std::getline(in, line);)
            if (line.rfind("TRIAL ", 0) == 0) {
                std::istringstream head(line);
                std::string tag;
                size_t step = 0;
                head >> tag >> step;
                lines[step] = line;
            }
        int fixed_n = 0;
        for (const FindCandidate& c : cands) {
            const auto it = lines.find(c.step);
            if (it == lines.end()) {
                std::printf("%6zu  %-16s %-16s %6.2f  %-5s  (no TRIAL line: see %s)\n", c.step, v.show(c.picked).c_str(), v.show(c.alt).c_str(),
                            c.gap, "no", (dir / "err").string().c_str());
                continue;
            }
            std::istringstream row(it->second);
            std::string tag, end_reason, w;
            size_t step = 0, ntok = 0;
            int alt_id = -1;
            double ms = 0.0;
            row >> tag >> step >> alt_id >> end_reason >> ntok >> ms;
            std::vector<int32_t> ids;
            row >> w;
            if (w != "-") {
                ids.push_back((int32_t) std::stol(w));
                while (row >> w) ids.push_back((int32_t) std::stol(w));
            }
            const std::string ans = answer_of(v.decode(ids));
            const Verdict jv = judged(ans);
            const bool fixed = jv.pass;
            fixed_n += fixed;
            std::string shown = ans.empty() ? "(thinking not closed)" : ans;
            for (char& ch : shown) if (ch == '\n') ch = ' ';
            if (shown.size() > 60) shown = shown.substr(0, 60) + "...";
            std::printf("%6zu  %-16s %-16s %6.2f  %-5s  [%s, %zu tok, %.1f s] %s\n", c.step, v.show(c.picked).c_str(), v.show(c.alt).c_str(),
                        c.gap, fixed ? "yes" : "no", end_reason.c_str(), ntok, ms / 1000.0, shown.c_str());
            if (fixed) std::printf("        whole answer of step %zu: %s\n", c.step, ans.c_str());
            else if (judge.has_command() && !jv.error && !ans.empty()) std::printf("        judge: %s\n", first_line(jv.message).c_str());
        }
        std::printf("%zu steps tried, %d fixed, %.0f s in all (one process; %.1f s a step)\n", cands.size(), fixed_n, total,
                    total / (double) cands.size());
        if (judge_errors) std::printf("warning: the judge broke on %d of them; those count as not fixed\n", judge_errors);
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / ("jasosa_find_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(tmp);
    int fixed_n = 0;
    for (const FindCandidate& c : cands) {
        {
            std::ofstream f(tmp / "ids");
            for (size_t i = 0; i < c.step; ++i) f << picked[i] << ',';
            f << c.alt << '\n';
        }
        std::string cmd = "env STRATA_JASOSA_TRACE=" + shell_quote((tmp / "run.jstr").string());
        if (!run_file.empty()) cmd += " STRATA_JASOSA_RUN=" + shell_quote(run_file);
        if (!loop.empty()) cmd += " STRATA_JASOSA_LOOP=" + shell_quote(loop);
        cmd += " " + shell_quote(bin) + " --model " + shell_quote(model) + " --prompt " + shell_quote(prompt) + " --max-new " +
               std::to_string(max_new) + " --resume-ids " + shell_quote((tmp / "ids").string()) + " --resume-at " +
               std::to_string(c.step + 1) + " --resume-mode step";
        if (early) cmd += " --stop-after-answer";
        if (!think) cmd += " --no-think";
        cmd += " 2>" + shell_quote((tmp / "err").string());
        std::string out;
        if (FILE* p = popen(cmd.c_str(), "r")) {
            char buf[4096];
            size_t n;
            while ((n = fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
            pclose(p);
        }
        const size_t at = out.find("--- the answer as text ---\n");
        std::string text = at == std::string::npos ? "" : out.substr(at + 27);
        if (const size_t e = text.rfind("\n--- end ---"); e != std::string::npos) text.resize(e);
        const std::string ans = answer_of(text);
        const Verdict jv = judged(ans);
        const bool fixed = jv.pass;
        fixed_n += fixed;
        std::string shown = at == std::string::npos ? "(strata-poly gave no answer text: see " + (tmp / "err").string() + ")"
                            : ans.empty()           ? "(thinking not closed)" : ans;
        for (char& ch : shown) if (ch == '\n') ch = ' ';
        if (shown.size() > 70) shown = shown.substr(0, 70) + "...";
        std::printf("%6zu  %-16s %-16s %6.2f  %-5s  %s\n", c.step, v.show(c.picked).c_str(), v.show(c.alt).c_str(), c.gap,
                    fixed ? "yes" : "no", shown.c_str());
        if (!fixed && judge.has_command() && !jv.error && !ans.empty()) std::printf("        judge: %s\n", first_line(jv.message).c_str());
        std::fflush(stdout);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%zu steps tried, %d fixed, %.0f s in all (%.1f s a step)\n", cands.size(), fixed_n, secs,
                cands.empty() ? 0.0 : secs / (double) cands.size());
    if (judge_errors) std::printf("warning: the judge broke on %d of them; those count as not fixed\n", judge_errors);
    std::filesystem::remove_all(tmp);
    return 0;
}

int diff_cmd(const std::vector<std::string>& a) {
    if (a.size() < 3) usage_error("diff needs two step logs");
    size_t context = 3, rows = 20;
    for (size_t i = 3; i < a.size(); ++i) {
        if (i + 1 >= a.size()) usage_error(a[i] + " needs a value");
        if (a[i] == "--context") context = (size_t) number(a[++i], "--context");
        else if (a[i] == "--rows") rows = (size_t) number(a[++i], "--rows");
        else usage_error("unknown option " + a[i]);
    }
    std::printf("%s", diff_runs(read_log(a[1]), read_log(a[2]), context, rows).c_str());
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
        const char* act = r.action == kActBoth ? "both" : r.action == kActNote ? "note" : "penalty";
        std::printf("record %zu  %s  bad %d  alt %d  threshold %.4f  strength %.2f  layers %s  experts %zu\n", i, act,
                    r.bad_token, r.alt_token, r.threshold, r.strength, layers.c_str(), r.route.size());
        if (r.action & kActNote) std::printf("    note: %s\n", r.note.c_str());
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
        if (a[0] == "score") return score_cmd(a);
        if (a[0] == "find") return find_cmd(a);
        if (a[0] == "diff") return diff_cmd(a);
        if (a[0] == "info" && a.size() == 2) return info(a[1]);
        usage_error("unknown command or wrong arguments");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
