// src/jasosa/toy_poly.cpp - a stand-in for strata-poly with a made-up "model", so `jasosa_tool find` and `learn` can
// be run end to end on a CPU with no GPU and no GGUF weights (learn_test.sh).  Test-only: it is built with the tests.
//
// It takes the strata-poly options and STRATA_JASOSA_* settings that find and learn use, and drives the real Hook
// (spy, notes, trace, step log, loop guard) the way strata-poly's jasosa decode loop does: before_pick(), forced(),
// on_picked(), finish().  The model is a function of the text written so far.  Asked "Add 2 and 3." it thinks
// "Two plus three is " and then prefers "six" a little over "five" (the only close call); it answers 5 when it wrote
// "five" or when a note ("Note to self") is in its thinking.  Asked for a note (a prompt that starts "You worked on a
// task"), it replies with one sentence.  Its hidden row at a step is a random row seeded by the last 12 bytes of text.
//
//   toy_poly --write-gguf PATH        the vocabulary it uses (every byte one token, then the special tokens)
//   toy_poly --model PATH --prompt TEXT [--no-think] [--max-new N] [--stop-after-answer]
//   toy_poly --model PATH --prompt TEXT --trials FILE [--trial-max-new N] [--trial-full]
#include "answer.hpp"
#include "hook.hpp"
#include "text.hpp"
#include "trials.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly::jasosa;

namespace {

const char* const kSpecial[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"};
constexpr int kEmbd = 64;
const std::string kEos = "<|im_end|>";

// GPT-2's byte-level alphabet: the character each byte is written as in tokenizer.ggml.tokens
std::string byte_char(int b) {
    std::vector<int> bs;
    for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
    for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
    for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
    int cp = -1, n = 0;
    for (int x = 0; x < 256; ++x) {
        bool in = false;
        for (int y : bs) in = in || y == x;
        const int this_cp = in ? x : 256 + n++;
        if (x == b) cp = this_cp;
    }
    std::string o;
    if (cp < 0x80) o += (char) cp;
    else {
        o += (char) (0xC0 | (cp >> 6));
        o += (char) (0x80 | (cp & 0x3F));
    }
    return o;
}

void write_gguf(const std::string& path) {
    std::string b;
    const auto u32 = [&](uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); };
    const auto u64 = [&](uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); };
    const auto str = [&](const std::string& s) { u64(s.size()); b += s; };
    u32(0x46554747u), u32(3), u64(0), u64(5);
    str("tokenizer.ggml.model"), u32(8), str("gpt2");
    str("tokenizer.ggml.pre"), u32(8), str("qwen2");
    str("tokenizer.ggml.tokens"), u32(9), u32(8), u64(256 + std::size(kSpecial));
    for (int i = 0; i < 256; ++i) str(byte_char(i));
    for (const char* s : kSpecial) str(s);
    str("tokenizer.ggml.token_type"), u32(9), u32(5), u64(256 + std::size(kSpecial));
    for (size_t i = 0; i < 256 + std::size(kSpecial); ++i) u32(i < 256 ? 1 : 3);
    str("tokenizer.ggml.merges"), u32(9), u32(8), u64(0);
    std::ofstream(path, std::ios::binary) << b;
}

bool ends_with(const std::string& s, const std::string& e) { return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0; }

// What the model means to write from `text` (its own tokens so far) on: the whole text it aims at.
std::string target(const std::string& prompt, const std::string& text) {
    if (prompt.rfind("You worked on a task", 0) == 0)
        return "Note: Two plus three is five, so add again before you name the sum.\n" + kEos;
    const std::string p = "Add 2 and 3. Two plus three is ";
    const std::string tail = "</think>\n\nThe answer is ";
    const size_t note = text.find("\nNote to self");
    if (note != std::string::npos) {
        const size_t end = text.find('\n', note + 1);
        if (end == std::string::npos) return text;   // still writing the note (forced): no aim of its own
        const std::string before = text.substr(0, end + 1);
        return before + (ends_with(text.substr(0, note), p) ? "five. So it is 5." : "Wait, it is five.") + tail + "5." + kEos;
    }
    if (text.size() > p.size() && text.compare(0, p.size() + 1, p + "f") == 0) return p + "five. So it is 5." + tail + "5." + kEos;
    const std::string wrong = p + "six. So it is 6." + tail + "6." + kEos;
    if (wrong.compare(0, text.size(), text) == 0) return wrong;
    return text + (text.find("</think>") == std::string::npos ? tail + "I do not know." : std::string()) + kEos;
}

struct Toy {
    const Vocab& v;
    std::string prompt;
    // the logits for the next token after `text`, and the hidden row
    void step(const std::string& text, std::vector<float>& logits, std::vector<float>& row) const {
        std::fill(logits.begin(), logits.end(), 0.f);
        const std::string aim = target(prompt, text);
        int32_t next = v.encode(kEos).at(0);
        if (aim.size() > text.size()) {
            const std::vector<int32_t> ids = v.encode(aim.substr(text.size(), aim.compare(text.size(), kEos.size(), kEos) == 0 ? kEos.size() : 1));
            next = ids.at(0);
        }
        logits[(size_t) next] = 5.f;
        if (prompt.rfind("You worked on a task", 0) != 0 && ends_with(text, "Two plus three is ") &&
            text.find("Note to self") == std::string::npos) {   // the close call
            logits[(size_t) next] = 0.f;
            logits['s'] = 3.f;
            logits['f'] = 2.6f;
        }
        uint32_t seed = 2166136261u;
        for (size_t i = text.size() > 12 ? text.size() - 12 : 0; i < text.size(); ++i) seed = (seed ^ (uint8_t) text[i]) * 16777619u;
        std::mt19937 rng(seed);
        std::normal_distribution<float> d(0.f, 1.f);
        for (float& x : row) x = d(rng);
    }
};

int32_t argmax(const std::vector<float>& l) {
    size_t b = 0;
    for (size_t i = 1; i < l.size(); ++i)
        if (l[i] > l[b]) b = i;
    return (int32_t) b;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model, prompt, trials_file;
        bool think = true, early = false, trial_full = false;
        long long max_new = 4096, trial_max_new = 1500;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            const auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
                return argv[++i];
            };
            if (a == "--write-gguf") {
                write_gguf(val());
                return 0;
            } else if (a == "--model") model = val();
            else if (a == "--prompt") prompt = val();
            else if (a == "--no-think") think = false;
            else if (a == "--max-new") max_new = std::stoll(val());
            else if (a == "--stop-after-answer") early = true;
            else if (a == "--trials") trials_file = val();
            else if (a == "--trial-max-new") trial_max_new = std::stoll(val());
            else if (a == "--trial-full") trial_full = true;
            else throw std::runtime_error("toy_poly: unknown option " + a);
        }
        const Vocab v = Vocab::load(model);
        const Toy toy{v, prompt};
        const int32_t eos = v.encode(kEos).at(0);
        const std::vector<int32_t> prompt_ids = v.encode(qwen_chat_prompt(prompt, think));
        std::vector<float> logits((size_t) v.n_vocab()), row(kEmbd);

        if (!trials_file.empty()) {   // as strata-poly --trials: one TRIAL line per trial
            const TrialPlan plan = load_trials(trials_file);
            for (const Trial& tr : plan.trials) {
                std::vector<int32_t> out{tr.alt};
                AnswerStop stop(answer_tokens(v), think);
                for (size_t i = 0; i < tr.step; ++i) stop.feed(plan.picks[i]);
                std::vector<int32_t> ids(plan.picks.begin(), plan.picks.begin() + (long) tr.step);
                const char* end = "cap";
                for (int32_t tok = tr.alt;;) {
                    ids.push_back(tok);
                    if (tok == eos) { end = "eos"; break; }
                    if (!trial_full && stop.feed(tok)) { end = "answer"; break; }
                    if ((long long) out.size() >= trial_max_new) break;
                    toy.step(v.decode(ids), logits, row);
                    tok = argmax(logits);
                    out.push_back(tok);
                }
                std::printf("TRIAL %zu %d %s %zu 0.0", tr.step, tr.alt, end, out.size());
                for (int32_t id : out) std::printf(" %d", id);
                std::printf("\n");
            }
            return 0;
        }

        const HookSettings js = settings_from_env(std::getenv);
        std::unique_ptr<Hook> hook;
        if (js.on()) {
            hook = Hook::make(js, Header{0x70e1u, (uint32_t) kEmbd, (uint32_t) v.n_vocab()});
            if (js.loop) hook->attach_loop(loop_tokens(v));
            if (!js.log_file.empty()) hook->set_log([&v](int32_t id) { return v.decode(id); }, 0);
            if (hook->wants_notes()) {
                hook->attach_notes(v);
                hook->seed_notes(prompt_ids, 0);
            }
            hook->require(EngineGives{{kOutputLayer}, false});
        }
        std::vector<int32_t> answer;
        AnswerStop stop(answer_tokens(v), think);
        for (long long n = 0; n < max_new; ++n) {
            toy.step(v.decode(answer), logits, row);
            const int64_t pos = (int64_t) (prompt_ids.size() + answer.size());
            int32_t t;
            if (hook) {
                hook->before_pick(pos, row.data(), kEmbd, logits.data(), (int) logits.size());
                const int32_t forced = hook->forced();
                t = forced >= 0 ? forced : argmax(logits);
                hook->on_picked(pos, t);
            } else {
                t = argmax(logits);
            }
            if (t == eos) break;
            answer.push_back(t);
            if (early && stop.feed(t)) break;
        }
        if (hook) {
            hook->finish();
            if (const auto* nj = hook->notes()) std::fprintf(stderr, "toy_poly: %d note(s) went into the thinking\n", nj->written());
        }
        std::printf("--- the answer as text ---\n%s\n--- end ---\n", v.decode(answer).c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "toy_poly: %s\n", e.what());
        return 1;
    }
}
