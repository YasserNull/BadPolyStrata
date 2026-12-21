// src/jasosa/serve.cpp - the JASOSA line of strata-poly --serve (serve.hpp).
#include "serve.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <climits>
#include <cstdlib>
#include <stdexcept>

namespace strata::poly::jasosa {

ServeJasosa parse_serve_line(const std::string& line) {
    if (line.rfind("JASOSA", 0) != 0 || (line.size() > 6 && line[6] != ' '))
        throw std::invalid_argument("expected: JASOSA key=value ...");
    ServeJasosa r;
    std::string notes;
    bool any = false, notes_given = false;
    size_t at = 6;
    while (true) {
        while (at < line.size() && (line[at] == ' ' || line[at] == '\r' || line[at] == '\n')) ++at;
        if (at >= line.size()) break;
        size_t end = at;
        while (end < line.size() && !std::isspace((unsigned char) line[end])) ++end;
        const std::string part = line.substr(at, end - at);
        at = end;
        const size_t eq = part.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 == part.size())
            throw std::invalid_argument("'" + part + "' is not key=value");
        const std::string key = part.substr(0, eq), value = part.substr(eq + 1);
        if (key == "run") {
            for (const std::string& f : r.settings.run_files)
                if (f == value) throw std::invalid_argument(value + " is named twice");
            r.settings.run_files.push_back(value);
        } else if (key == "trace") {
            r.settings.trace_file = value;
        } else if (key == "log") {
            r.settings.log_file = value;
        } else if (key == "follow") {
            size_t q = 0;
            while (q <= value.size()) {
                const size_t c = value.find(',', q);
                const std::string id = value.substr(q, c == std::string::npos ? std::string::npos : c - q);
                char* e = nullptr;
                const long v = id.empty() ? -1 : std::strtol(id.c_str(), &e, 10);
                if (id.empty() || *e != '\0' || v < 0 || v > INT32_MAX) throw std::invalid_argument("follow= has an id it cannot read: '" + id + "'");
                r.follow.push_back((int32_t) v);
                if (c == std::string::npos) break;
                q = c + 1;
            }
        } else if (key == "capture") {
            r.settings.capture_file = value;
        } else if (key == "layers") {
            size_t q = 0;
            while (q <= value.size()) {
                const size_t c = value.find(',', q);
                const std::string l = value.substr(q, c == std::string::npos ? std::string::npos : c - q);
                char* e = nullptr;
                const long v = l.empty() ? -1 : std::strtol(l.c_str(), &e, 10);
                if (l.empty() || *e != '\0' || v < 0 || v >= kOutputLayer)
                    throw std::invalid_argument("layers= has a layer it cannot read: '" + l + "'");
                if (std::find(r.settings.capture_layers.begin(), r.settings.capture_layers.end(), (int) v) !=
                    r.settings.capture_layers.end())
                    throw std::invalid_argument("layers= names layer " + l + " twice");
                r.settings.capture_layers.push_back((int) v);
                if (c == std::string::npos) break;
                q = c + 1;
            }
        } else if (key == "notes") {
            notes = value;
            notes_given = true;
        } else {
            throw std::invalid_argument("unknown key '" + key + "'");
        }
        any = true;
    }
    if (!any) throw std::invalid_argument("nothing asked: give run=, trace=, log= or capture=");
    if (r.settings.capture_file.empty() != r.settings.capture_layers.empty())
        throw std::invalid_argument("capture= and layers= go together");
    if (notes_given) r.settings.notes = parse_notes(notes.c_str(), nullptr, nullptr);
    if (!r.settings.on()) throw std::invalid_argument("nothing asked: give run=, trace=, log= or capture=");
    if (!r.follow.empty() && !r.settings.run_files.empty())
        throw std::invalid_argument("follow= replays an answer for a trace: it does not go with run=");
    return r;
}

std::string serve_ok_line(const Hook& h, const HookSettings& s) {
    return "JASOSA ok records=" + std::to_string(h.spy() ? h.spy()->records() : 0) + " notes=" +
           (h.wants_notes() ? "on" : "off") + " trace=" + (s.trace_file.empty() ? "no" : "yes");
}

std::vector<std::string> serve_result_lines(const Hook& h, const HookSettings& s, long long acted, long long seen) {
    std::vector<std::string> out;
    if (const NoteInjector* nj = h.notes())
        for (const NoteEvent& e : nj->events()) {
            if (e.kind != NoteEvent::Started) continue;
            const RecordFrom& f = h.source(e.record);
            out.push_back("JNOTE " + std::to_string(e.step) + " " + std::to_string(f.index) + " " + f.file);
        }
    if (h.spy()) out.push_back("JSPY " + std::to_string(acted) + " " + std::to_string(seen));
    if (!s.capture_file.empty())
        out.push_back("JCAPTURE " + std::to_string(h.capture().steps.size()) + " " +
                      std::to_string(h.capture().steps.empty() ? -1 : h.capture().steps.front().pos) + " " + s.capture_file);
    if (const PromptSpy* f = h.facts()) {
        out.push_back("JFACT " + std::to_string(f->rows()) + " " + std::to_string(h.prompt_missed()));
        for (size_t r : f->records()) {
            const float b = f->best(r);
            char sc[32];
            if (std::isnan(b)) std::snprintf(sc, sizeof sc, "nan");
            else std::snprintf(sc, sizeof sc, "%.4f", b);
            const RecordFrom& from = h.source(r);
            out.push_back("JFACTSCORE " + std::to_string(from.index) + " " + sc + " " + from.file);
        }
    }
    if (const TraceRecorder* rec = h.recorder())
        out.push_back("JTRACE " + std::to_string(rec->trace().steps.size()) + " " + s.trace_file);
    return out;
}

}  // namespace strata::poly::jasosa
