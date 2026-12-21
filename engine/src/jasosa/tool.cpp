// src/jasosa/tool.cpp - jasosa_tool: the person's side of training mode.  It shows a trace's steps, makes the
// step where the wrong reasoning started into a record, sets a record's threshold from other paths, and lists a file.
// Tokens are ids; with --model M.gguf show and mark also print their text, from that file's vocabulary (text.hpp).
#include "calibrate.hpp"
#include "facts.hpp"
#include "find.hpp"
#include "judge.hpp"
#include "learn.hpp"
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
    "  jasosa_tool learn --model M.gguf --prompt TEXT (--expect REGEX | --judge CMD) --out FILE.jssa\n"
    "                    [--trace T.jstr] [--action note|both] [--note TEXT] [--threshold 0.9] [--gap 2.0] [--max-steps 40]\n"
    "                    [--from S] [--to S] [--include-plain] [--full-answer] [--loop N:C] [--max-new 4096] [--trial-max-new 1500]\n"
    "                    [--note-max-new 120] [--check T.jstr]... [--no-validate] [--work DIR] [--bin strata-poly]\n"
    "      learn a note from a wrong answer (NOTES.md part 6): run the prompt with a trace (or take --trace), find the\n"
    "      earliest step whose forced second choice passes the judge, have the model write one sentence to read there\n"
    "      next time (thinking off; --note gives your own), mark a note record at that step, rerun with only that record\n"
    "      and add it to FILE.jssa only if the answer now passes; every run's files are kept in --work\n"
    "  jasosa_tool score FILE.jssa RECORD TRACE.jstr...\n"
    "      how close the record comes to each trace, step by step: the best step and the steps at or above its threshold\n"
    "  jasosa_tool diff A.jsonl B.jsonl [--context 3] [--rows 20]\n"
    "      two step logs (STRATA_JASOSA_LOG) side by side from the first step whose tokens differ\n"
    "  jasosa_tool fact --pos CAPTURE.jstr:POS... [--neg CAPTURE.jstr:POS]... --note TEXT --out FILE.jssa\n"
    "                   [--layers L,L] [--json]\n"
    "      a fact record (FACTS.md) from captures (the JASOSA line's capture=): --pos the subject's last token in each\n"
    "      wording that must fire, --neg the last token of each name that must not; POS is the prompt position. The\n"
    "      layer that tells them apart best is kept, the threshold halfway; the record is added to FILE.jssa (made if\n"
    "      missing).  Exit 3 when no layer tells them apart.  --json: the numbers as one JSON line on stdout\n"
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

// fact: a fact record from captures (FACTS.md).
std::vector<Key> capture_ref(const std::string& ref, Header* header) {
    const size_t colon = ref.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 == ref.size()) usage_error("expected CAPTURE.jstr:POS, not " + ref);
    const Trace t = load_trace(ref.substr(0, colon));
    const long long pos = number(ref.substr(colon + 1), "POS");
    if (header) {
        if (header->n_embd != 0 && (header->model_id != t.header.model_id || header->n_embd != t.header.n_embd))
            throw std::runtime_error("jasosa_tool: " + ref + " is of another model than the first capture");
        *header = t.header;
    }
    for (const Step& st : t.steps)
        if (st.pos == pos) return st.keys;
    throw std::runtime_error("jasosa_tool: " + ref.substr(0, colon) + " has no step at position " + std::to_string(pos));
}

int fact_cmd(const std::vector<std::string>& a) {
    std::vector<std::vector<Key>> fire, quiet;
    std::string note, out;
    std::vector<int> layers;
    bool json = false;
    Header header;
    for (size_t i = 1; i < a.size(); ++i) {
        if (a[i] == "--json") {
            json = true;
            continue;
        }
        if (i + 1 >= a.size()) usage_error(a[i] + " needs a value");
        if (a[i] == "--pos") fire.push_back(capture_ref(a[++i], &header));
        else if (a[i] == "--neg") quiet.push_back(capture_ref(a[++i], &header));
        else if (a[i] == "--note") note = a[++i];
        else if (a[i] == "--out") out = a[++i];
        else if (a[i] == "--layers") {
            std::stringstream ss(a[++i]);
            for (std::string l; std::getline(ss, l, ',');) layers.push_back((int) number(l, "--layers"));
        } else usage_error("unknown option " + a[i]);
    }
    if (fire.empty() || note.empty() || out.empty()) usage_error("fact needs --pos, --note and --out");
    const FactPlan plan = plan_fact(fire, quiet, layers);
    if (json) {
        std::string j = "{\"ok\":" + std::string(plan.ok ? "true" : "false") + ",\"layer\":" + std::to_string(plan.layer);
        char b[64];
        std::snprintf(b, sizeof b, ",\"threshold\":%.4f,\"layers\":[", plan.threshold);
        j += b;
        for (size_t k = 0; k < plan.layers.size(); ++k) {
            const FactLayer& l = plan.layers[k];
            std::snprintf(b, sizeof b, "%s{\"layer\":%d,\"ok\":%s,", k ? "," : "", l.layer, l.ok ? "true" : "false");
            j += b;
            std::snprintf(b, sizeof b, "\"lowest_fire\":%.4f,\"highest_quiet\":%.4f}", l.lowest_fire, l.highest_quiet);
            j += b;
        }
        j += "],\"wordings\":" + std::to_string(fire.size()) + ",\"quiet\":" + std::to_string(quiet.size()) + "}";
        std::printf("%s\n", j.c_str());
    } else {
        for (const FactLayer& l : plan.layers)
            std::printf("layer %d  lowest firing %.4f  highest quiet %.4f  %s\n", l.layer, l.lowest_fire, l.highest_quiet,
                        l.ok ? "tells them apart" : "does not");
        if (fire.size() == 1) std::printf("one wording only: the firing side is the key itself, so the threshold is a guess\n");
    }
    if (!plan.ok) {
        std::fprintf(stderr, "jasosa_tool: no layer tells the wordings from the quiet names\n");
        return 3;
    }
    const Record r = fact_record(fire, plan, note);
    Fingerprints f;
    if (std::filesystem::exists(out)) {
        f = load(out);
        if (f.header.model_id != header.model_id || f.header.n_embd != header.n_embd)
            throw std::runtime_error("jasosa_tool: " + out + " is of another model than the captures");
    } else {
        f.header = header;
    }
    f.records.push_back(r);
    save(out, f);
    if (!json)
        std::printf("record %zu of %s: layer %d, threshold %.4f, %zu keys\n", f.records.size() - 1, out.c_str(), plan.layer,
                    plan.threshold, r.keys.size());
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
        const char* act = r.where == kWherePrompt ? "fact (prompt)"
                          : r.action == kActBoth  ? "both"
                          : r.action == kActNote  ? "note"
                                                  : "penalty";
        std::printf("record %zu  %s  bad %d  alt %d  threshold %.4f  strength %.2f  layers %s  experts %zu\n", i, act,
                    r.bad_token, r.alt_token, r.threshold, r.strength, layers.c_str(), r.route.size());
        if (r.action & kActNote) std::printf("    note: %s\n", r.note.c_str());
    }
    return 0;
}

// --- learn (NOTES.md part 6) ---

// One strata-poly run.  The STRATA_JASOSA_* settings that pick what the run does are cleared and set again from `env`,
// so the person's own environment cannot change a learn run; STRATA_GPU_EXPERTS and the note frame settings are kept.
std::string run_poly(const std::string& bin, const std::vector<std::pair<std::string, std::string>>& env,
                     const std::vector<std::string>& args, const std::filesystem::path& err) {
    std::string cmd = "env -u STRATA_JASOSA_RUN -u STRATA_JASOSA_TRACE -u STRATA_JASOSA_LOG -u STRATA_JASOSA_LOOP -u STRATA_JASOSA_LAYERS";
    for (const auto& [k, v] : env) cmd += " " + k + "=" + shell_quote(v);
    cmd += " " + shell_quote(bin);
    for (const std::string& a : args) cmd += " " + shell_quote(a);
    cmd += " 2>" + shell_quote(err.string());
    std::string out;
    FILE* p = popen(cmd.c_str(), "r");
    if (!p) throw std::runtime_error("jasosa_tool: cannot run " + bin);
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, p)) > 0) out.append(buf, n);
    const int st = pclose(p);
    if (st != 0)
        throw std::runtime_error("jasosa_tool: " + bin + " failed (status " + std::to_string(st) + "); see " + err.string());
    return out;
}

// The answer in `ids` (what follows </think>), without the end-of-turn token or any other special token at the end.
std::string answer_text(const Vocab& v, std::vector<int32_t> ids) {
    while (!ids.empty() && v.special(ids.back())) ids.pop_back();
    return answer_of(v.decode(ids));
}

std::string one_line(std::string s, size_t n = 70) {
    for (char& c : s)
        if (c == '\n') c = ' ';
    return s.size() > n ? s.substr(0, n) + "..." : s;
}

int learn_cmd(const std::vector<std::string>& a) {
    namespace fs = std::filesystem;
    std::string model, prompt, expect, judge_cmd, out, trace_path, action = "note", note, bin, loop, work;
    float threshold = 0.9f, gap = 2.f;
    long long max_steps = 40, from = 0, to = -1, max_new = 4096, trial_max_new = 1500, note_max_new = 120;
    bool plain = false, early = true, validate = true, has_note = false;
    std::vector<std::string> checks;
    for (size_t i = 1; i < a.size(); ++i) {
        const auto val = [&]() -> const std::string& {
            if (i + 1 >= a.size()) usage_error(a[i] + " needs a value");
            return a[++i];
        };
        if (a[i] == "--model") model = val();
        else if (a[i] == "--prompt") prompt = val();
        else if (a[i] == "--expect") expect = val();
        else if (a[i] == "--judge") judge_cmd = val();
        else if (a[i] == "--out") out = val();
        else if (a[i] == "--trace") trace_path = val();
        else if (a[i] == "--action") action = val();
        else if (a[i] == "--note") { note = val(); has_note = true; }
        else if (a[i] == "--threshold") threshold = real(val(), "--threshold");
        else if (a[i] == "--gap") gap = real(val(), "--gap");
        else if (a[i] == "--max-steps") max_steps = number(val(), "--max-steps");
        else if (a[i] == "--from") from = number(val(), "--from");
        else if (a[i] == "--to") to = number(val(), "--to");
        else if (a[i] == "--include-plain") plain = true;
        else if (a[i] == "--full-answer") early = false;
        else if (a[i] == "--loop") loop = val();
        else if (a[i] == "--max-new") max_new = number(val(), "--max-new");
        else if (a[i] == "--trial-max-new") trial_max_new = number(val(), "--trial-max-new");
        else if (a[i] == "--note-max-new") note_max_new = number(val(), "--note-max-new");
        else if (a[i] == "--check") checks.push_back(val());
        else if (a[i] == "--no-validate") validate = false;
        else if (a[i] == "--work") work = val();
        else if (a[i] == "--bin") bin = val();
        else usage_error("unknown option " + a[i]);
    }
    if (model.empty() || prompt.empty() || out.empty() || (expect.empty() && judge_cmd.empty()))
        usage_error("learn needs --model, --prompt, --out and --expect or --judge");
    if (action != "note" && action != "both") usage_error("--action is note or both, not " + action);
    if (has_note)
        if (const std::string why = check_note(note); !why.empty()) usage_error("--note " + why);
    const NoteConfig notes_cfg = parse_notes(std::getenv("STRATA_JASOSA_NOTES"), std::getenv("STRATA_JASOSA_NOTE_PREFIX"),
                                             std::getenv("STRATA_JASOSA_NOTE_SUFFIX"));
    if (!notes_cfg.on) usage_error("STRATA_JASOSA_NOTES=0 is set: a note record would never write its note");
    if (bin.empty()) bin = (fs::read_symlink("/proc/self/exe").parent_path() / "strata-poly").string();
    const Judge judge(expect, judge_cmd);
    const Vocab v = Vocab::load(model);
    const int32_t think_end = v.encode("</think>").at(0);
    const fs::path dir = work.empty() ? fs::temp_directory_path() /
                                            ("jasosa_learn_" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()))
                                      : fs::path(work);
    fs::create_directories(dir);
    std::printf("learn: work files in %s; judge %s\n", dir.string().c_str(), judge.describe().c_str());
    if (judge.has_command() && early)
        std::printf("note: answers are cut after their first paragraph; code answers want --full-answer\n");
    std::vector<std::pair<std::string, std::string>> loop_env;
    if (!loop.empty()) loop_env.push_back({"STRATA_JASOSA_LOOP", loop});
    std::vector<std::string> run_args{"--model", model, "--prompt", prompt, "--max-new", std::to_string(max_new)};
    if (early) run_args.push_back("--stop-after-answer");
    std::fflush(stdout);

    // 1. the run, with a trace
    if (trace_path.empty()) {
        trace_path = (dir / "run.jstr").string();
        auto env = loop_env;
        env.push_back({"STRATA_JASOSA_TRACE", trace_path});
        std::printf("1. running the prompt with a trace\n");
        std::fflush(stdout);
        (void) run_poly(bin, env, run_args, dir / "run.err");
    }
    const Trace t = load_trace(trace_path);
    if (fs::exists(out)) {
        const Fingerprints f = load(out);
        if (f.header.model_id != t.header.model_id || f.header.n_embd != t.header.n_embd || f.header.n_vocab != t.header.n_vocab)
            throw std::runtime_error("jasosa_tool: " + out + " was made for another model than " + trace_path);
    }
    std::vector<int32_t> picked;
    for (const Step& st : t.steps) picked.push_back(st.picked);
    const std::string original = answer_text(v, picked);
    const Verdict own = judge(original);
    if (own.error) throw std::runtime_error("jasosa_tool: the judge broke on the run's answer (exit " + std::to_string(own.status) + "): " + own.message);
    std::printf("   %s: %zu steps; the answer %s: %s\n", trace_path.c_str(), t.steps.size(), own.pass ? "passes" : "fails",
                one_line(original.empty() ? "(thinking not closed)" : original).c_str());
    if (own.pass) {
        std::printf("the answer already passes the judge: nothing to learn\n");
        return 0;
    }
    if (!own.message.empty()) std::printf("   the judge says: %s\n", first_line(own.message, 200).c_str());

    // 2. the earliest step whose forced second choice passes
    const std::vector<FindCandidate> cands = find_candidates(
        t, gap, think_end, (size_t) max_steps, (size_t) from, to < 0 ? (size_t) -1 : (size_t) to,
        plain ? std::function<bool(int32_t)>() : [&v](int32_t id) { return plain_token(v.decode({id})); });
    if (cands.empty()) {
        std::printf("no step in the thinking has a gap of at most %.2f to its second choice: try a larger --gap\n", gap);
        return 1;
    }
    size_t last = 0;
    for (const FindCandidate& c : cands) last = std::max(last, c.step);
    {
        std::ofstream f(dir / "trials.txt");
        for (size_t i = 0; i <= last; ++i) f << picked[i] << (i < last ? ',' : '\n');
        for (const FindCandidate& c : cands) f << c.step << ' ' << c.alt << '\n';
    }
    std::printf("2. trying the second choice at %zu steps (one process)\n", cands.size());
    std::fflush(stdout);
    std::vector<std::string> trial_args{"--model", model, "--prompt", prompt, "--trials", (dir / "trials.txt").string(),
                                        "--trial-max-new", std::to_string(trial_max_new)};
    if (!early) trial_args.push_back("--trial-full");
    const std::string trial_out = run_poly(bin, {}, trial_args, dir / "trials.err");
    {
        std::ofstream f(dir / "trials.out");
        f << trial_out;
    }
    const std::map<size_t, TrialLine> trials = parse_trial_lines(trial_out);
    std::vector<FindCandidate> by_step = cands;
    std::sort(by_step.begin(), by_step.end(), [](const FindCandidate& x, const FindCandidate& y) { return x.step < y.step; });
    const FindCandidate* hit = nullptr;
    std::string fixed_answer;
    int broke = 0;
    for (const FindCandidate& c : by_step) {
        const auto it = trials.find(c.step);
        if (it == trials.end()) {
            std::printf("   step %zu: no TRIAL line (see %s)\n", c.step, (dir / "trials.err").string().c_str());
            continue;
        }
        const std::string ans = answer_text(v, it->second.ids);
        const Verdict jv = judge(ans);
        if (jv.error) ++broke;
        std::printf("   step %zu  %s -> %s  gap %.2f  %s  %s\n", c.step, v.show(c.picked).c_str(), v.show(c.alt).c_str(), c.gap,
                    jv.pass ? "passes" : jv.error ? "judge broke" : "fails", one_line(ans.empty() ? "(thinking not closed)" : ans, 50).c_str());
        if (jv.pass) {
            hit = &c;
            fixed_answer = ans;
            break;
        }
    }
    if (broke) throw std::runtime_error("jasosa_tool: the judge broke on " + std::to_string(broke) + " trial(s); fix the judge first");
    if (!hit) {
        std::printf("no forced second choice gave a passing answer (%zu tried).  The mistake may not be one token away: try a\n"
                    "larger --gap or --max-steps, or mark a step yourself (jasosa_tool mark --note)\n", cands.size());
        return 1;
    }
    const size_t step = hit->step;
    std::printf("   the earliest fix is at step %zu: %s instead of %s\n", step, v.show(hit->alt).c_str(), v.show(hit->picked).c_str());

    // a record of --out that already fires here would write its own note at the same moment; check before asking for a note
    if (fs::exists(out)) {
        const Fingerprints have = load(out);
        for (size_t i = 0; i < have.records.size(); ++i) {
            const float sc = path_score(have.records[i], t.steps[step].keys);
            if (!std::isnan(sc) && sc >= have.records[i].threshold) {
                std::fflush(stdout);
                throw std::runtime_error("jasosa_tool: record " + std::to_string(i) + " of " + out + " already fires at step " +
                                         std::to_string(step) + " (score " + std::to_string(sc).substr(0, 6) +
                                         "); a second record there would only repeat it.  Give another --out to compare them");
            }
        }
    }


    // 3. the note
    if (!has_note) {
        NotePromptParts parts;
        parts.task = prompt;
        parts.thinking = v.decode(std::vector<int32_t>(picked.begin(), picked.begin() + (long) step));
        parts.wrote = v.decode(hit->picked);
        parts.better = v.decode(hit->alt);
        parts.failed_answer = original;
        parts.judge_message = judge.has_command() ? own.message : "";
        parts.fixed_answer = fixed_answer;
        const std::string np = note_prompt(parts);
        {
            std::ofstream f(dir / "note_prompt.txt");
            f << np;
        }
        std::printf("3. asking the model for its note (thinking off)\n");
        std::fflush(stdout);
        const std::string reply_out = run_poly(bin, {}, {"--model", model, "--prompt", np, "--no-think", "--max-new", std::to_string(note_max_new)},
                                               dir / "note.err");
        const std::optional<std::string> reply = printed_text(reply_out);
        {
            std::ofstream f(dir / "note_reply.txt");
            f << (reply ? *reply : reply_out);
        }
        if (!reply) throw std::runtime_error("jasosa_tool: strata-poly printed no answer text for the note; see " + (dir / "note.err").string());
        note = clean_note(*reply);
    } else {
        std::printf("3. your note is used\n");
    }
    std::printf("   note: %s\n", note.c_str());

    // 4. the record
    MarkOptions mo;
    mo.threshold = threshold;
    mo.alt = hit->alt;
    Record r = mark(t.steps[step], mo);
    r.action = action == "both" ? kActBoth : kActNote;
    r.note = note;
    const Fingerprints one{t.header, {r}};
    const std::vector<NoteText> nt = note_texts(one, notes_cfg, v);   // throws when it would write a special token
    std::printf("4. record at step %zu: action %s, threshold %.3f, %zu keys; the note is %zu tokens with its frame\n", step,
                action.c_str(), r.threshold, r.keys.size(), nt.at(0).ids.size());
    // 5. validate
    if (validate) {
        const fs::path cand = dir / "candidate.jssa", vtrace = dir / "validate.jstr", vlog = dir / "validate.jsonl";
        save(cand.string(), one);
        auto env = loop_env;
        env.push_back({"STRATA_JASOSA_RUN", cand.string()});
        env.push_back({"STRATA_JASOSA_TRACE", vtrace.string()});
        env.push_back({"STRATA_JASOSA_LOG", vlog.string()});
        std::printf("5. running the prompt again with only this record\n");
        std::fflush(stdout);
        const std::string vout = run_poly(bin, env, run_args, dir / "validate.err");
        const Trace vt = load_trace(vtrace.string());
        size_t same = 0;
        while (same < vt.steps.size() && same < picked.size() && vt.steps[same].picked == picked[same]) ++same;
        int notes_in = 0;
        {
            std::ifstream f(vlog);
            for (std::string line; std::getline(f, line);)
                if (line.find("\"note_starts\":") != std::string::npos) ++notes_in;
        }
        std::vector<int32_t> vids;
        for (const Step& st : vt.steps) vids.push_back(st.picked);
        const std::string vans = answer_text(v, vids);
        const Verdict vv = judge(vans);
        std::printf("   the rerun follows the first run for %zu steps; %d note(s) went in; the answer %s: %s\n", same, notes_in,
                    vv.pass ? "passes" : vv.error ? "broke the judge" : "fails", one_line(vans.empty() ? "(thinking not closed)" : vans).c_str());
        if (same < step)
            std::printf("   warning: the rerun left the first run before step %zu, so the record could not see the same path; "
                        "fix STRATA_GPU_EXPERTS so runs repeat\n", step);
        if (!vv.pass) {
            if (!vv.message.empty() && judge.has_command()) std::printf("   the judge says: %s\n", first_line(vv.message, 200).c_str());
            std::printf("the record is not added to %s (it is in %s).  Try --action both, your own --note, or --no-validate\n",
                        out.c_str(), cand.string().c_str());
            (void) vout;
            return 1;
        }
    } else {
        std::printf("5. not validated (--no-validate)\n");
    }

    // 6. add it, and say how close it comes to other paths
    Fingerprints f;
    if (fs::exists(out)) f = load(out);
    else f.header = t.header;
    f.records.push_back(r);
    save(out, f);
    std::printf("6. record %zu added to %s%s\n", f.records.size() - 1, out.c_str(), validate ? "" : " (not validated)");
    for (const std::string& c : checks) {
        const Trace ct = load_trace(c);
        float best = -2.f;
        size_t best_step = 0, over = 0;
        for (size_t n = 0; n < ct.steps.size(); ++n) {
            const float sc = path_score(r, ct.steps[n].keys);
            if (std::isnan(sc)) continue;
            if (sc > best) { best = sc; best_step = n; }
            if (sc >= r.threshold) ++over;
        }
        std::printf("   --check %s: best %.4f at step %zu; %zu steps at or above %.2f%s\n", c.c_str(), best, best_step, over,
                    r.threshold, over ? " (it would fire there)" : "");
    }
    std::printf("learn does not touch regress/both.jssa: run the regression set with this file before sharing the record\n");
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
        if (a[0] == "learn") return learn_cmd(a);
        if (a[0] == "diff") return diff_cmd(a);
        if (a[0] == "fact") return fact_cmd(a);
        if (a[0] == "info" && a.size() == 2) return info(a[1]);
        usage_error("unknown command or wrong arguments");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
