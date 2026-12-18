// src/jasosa/learn.cpp - see learn.hpp.
#include "learn.hpp"

#include "fingerprint.hpp"
#include "jasosa.hpp"

#include <cctype>
#include <sstream>
#include <stdexcept>

namespace strata::poly::jasosa {

std::map<size_t, TrialLine> parse_trial_lines(const std::string& out) {
    std::map<size_t, TrialLine> lines;
    std::istringstream in(out);
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("TRIAL ", 0) != 0) continue;
        std::istringstream row(line);
        std::string tag, w;
        TrialLine t;
        size_t ntok = 0;
        if (!(row >> tag >> t.step >> t.alt >> t.end >> ntok >> t.ms)) throw std::runtime_error("jasosa: a TRIAL line it cannot read: " + line);
        while (row >> w) {
            if (w == "-") continue;
            try {
                t.ids.push_back((int32_t) std::stol(w));
            } catch (const std::exception&) {
                throw std::runtime_error("jasosa: a TRIAL line with a token that is not a number: " + line);
            }
        }
        if (t.ids.size() != ntok) throw std::runtime_error("jasosa: a TRIAL line whose token count is wrong: " + line);
        lines[t.step] = std::move(t);
    }
    return lines;
}

std::optional<std::string> printed_text(const std::string& out) {
    static const std::string open = "--- the answer as text ---\n", close = "\n--- end ---";
    const size_t at = out.find(open);
    if (at == std::string::npos) return std::nullopt;
    std::string text = out.substr(at + open.size());
    if (const size_t e = text.rfind(close); e != std::string::npos) text.resize(e);
    return text;
}

std::string prompt_safe(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    for (unsigned char c : s) {
        if (c >= 0x80) o += '?';
        else if (c == '\n' || c == '\t') o += (char) c;
        else if (c < 0x20 || c == 0x7f) o += ' ';
        else o += (char) c;
    }
    const auto replace_all = [&](const std::string& from, const std::string& to) {
        for (size_t p = o.find(from); p != std::string::npos; p = o.find(from, p + to.size())) o.replace(p, from.size(), to);
    };
    replace_all("<|", "< |");
    replace_all("</think>", "</ think>");
    replace_all("<think>", "< think>");
    return o;
}

std::string tail_of(const std::string& s, size_t n) {
    if (s.size() <= n) return s;
    size_t from = s.size() - n;
    const size_t sp = s.find(' ', from);
    if (sp != std::string::npos && sp - from < 40) from = sp + 1;
    return "..." + s.substr(from);
}

std::string head_of(const std::string& s, size_t n) {
    return s.size() <= n ? s : s.substr(0, n) + "...";
}

std::string note_prompt(const NotePromptParts& p) {
    const auto q = [](const std::string& s) { return prompt_safe(s); };
    std::string o;
    o += "You worked on a task and got it wrong. Below are the task, your reasoning up to the moment it went wrong, "
         "your wrong answer and what was wrong with it.\n\n";
    o += "Task:\n" + q(head_of(p.task, 2000)) + "\n\n";
    o += "Your reasoning up to that moment:\n" + q(tail_of(p.thinking, 2000)) + "\n\n";
    o += "At that moment you wrote \"" + q(p.wrote) + "\". Writing \"" + q(p.better) + "\" there instead led to a correct answer.\n\n";
    o += "Your wrong answer:\n" + q(head_of(p.failed_answer, 1500)) + "\n\n";
    if (!p.judge_message.empty()) o += "What the checker said about it:\n" + q(head_of(p.judge_message, 1500)) + "\n\n";
    if (!p.fixed_answer.empty()) o += "The correct answer you reached the other way:\n" + q(head_of(p.fixed_answer, 1000)) + "\n\n";
    o += "Write one sentence of at most 30 words that you will read at that moment next time, so you do not make this "
         "mistake again. Write it to yourself, about how to reason at that point, not the final answer. Reply with the "
         "sentence only.";
    return o;
}

std::string clean_note(const std::string& reply) {
    std::string r = reply;
    if (const size_t e = r.rfind("</think>"); e != std::string::npos) r = r.substr(e + 8);
    std::istringstream in(r);
    std::string line;
    bool found = false;
    for (std::string l; std::getline(in, l);) {
        bool letter = false;
        for (unsigned char c : l) letter = letter || std::isalpha(c);
        if (letter) {
            line = l;
            found = true;
            break;
        }
    }
    if (!found) throw std::runtime_error("jasosa: the model's reply has no sentence to keep as a note: " + head_of(reply, 200));
    // printable ASCII, white space folded
    std::string o;
    for (unsigned char c : line) {
        if (c >= 0x80 || c < 0x20 || c == 0x7f) c = ' ';
        if (c == ' ' && (o.empty() || o.back() == ' ')) continue;
        o += (char) c;
    }
    while (!o.empty() && o.back() == ' ') o.pop_back();
    // leading list marks, "Note:" and quotes
    for (bool again = true; again;) {
        again = false;
        for (const char* p : {"- ", "* ", "> ", "Note to self:", "Note to self", "Note:", "NOTE:", "Sentence:", "Advice:"}) {
            const std::string pre(p);
            if (o.size() >= pre.size() && o.compare(0, pre.size(), pre) == 0) {
                o = o.substr(pre.size());
                while (!o.empty() && o.front() == ' ') o.erase(o.begin());
                again = true;
            }
        }
        if (o.size() >= 2 && (o.front() == '"' || o.front() == '\'' || o.front() == '`') && o.back() == o.front()) {
            o = o.substr(1, o.size() - 2);
            again = true;
        }
        if (!o.empty() && o.front() == '*' && o.back() == '*') {   // **bold**
            size_t a = 0, b = o.size();
            while (a < b && o[a] == '*') ++a;
            while (b > a && o[b - 1] == '*') --b;
            o = o.substr(a, b - a);
            again = true;
        }
    }
    // the text of special tokens must not survive
    for (size_t p = o.find("<|"); p != std::string::npos; p = o.find("<|")) {   // <|im_end|> and the like, whole
        const size_t e = o.find("|>", p + 2);
        o.erase(p, e == std::string::npos ? std::string::npos : e + 2 - p);
    }
    for (const std::string bad : {"<think>", "</think>"})
        for (size_t p = o.find(bad); p != std::string::npos; p = o.find(bad)) o.erase(p, bad.size());
    std::string folded;
    for (char c : o)
        if (!(c == ' ' && (folded.empty() || folded.back() == ' '))) folded += c;
    while (!folded.empty() && folded.back() == ' ') folded.pop_back();
    o = folded;
    if (o.size() > kMaxNoteBytes) {
        size_t cut = o.rfind(' ', kMaxNoteBytes);
        if (cut == std::string::npos || cut < kMaxNoteBytes / 2) cut = kMaxNoteBytes;
        o.resize(cut);
        while (!o.empty() && o.back() == ' ') o.pop_back();
    }
    bool letter = false;
    for (unsigned char c : o) letter = letter || std::isalpha(c);
    if (!letter) throw std::runtime_error("jasosa: the model's reply has no sentence to keep as a note: " + head_of(reply, 200));
    if (const std::string why = check_note(o); !why.empty()) throw std::runtime_error("jasosa: the cleaned note " + why);
    return o;
}

}  // namespace strata::poly::jasosa
