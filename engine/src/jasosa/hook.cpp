// src/jasosa/hook.cpp - the environment's settings, and the Tap that feeds the spy and the recorder.
#include "hook.hpp"

#include "key.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::poly::jasosa {

namespace {

std::vector<int> parse_layers(const std::string& s) {
    std::vector<int> out;
    size_t at = 0;
    while (true) {
        const size_t comma = s.find(',', at);
        const std::string part = s.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
        if (part == "out") {
            out.push_back(kOutputLayer);
        } else {
            char* end = nullptr;
            const long v = std::strtol(part.c_str(), &end, 10);
            if (part.empty() || *end != '\0' || v < 0 || v >= kOutputLayer)
                throw std::invalid_argument("jasosa: STRATA_JASOSA_LAYERS has a layer it cannot read: '" + part + "'");
            out.push_back((int) v);
        }
        if (comma == std::string::npos) return out;
        at = comma + 1;
    }
}

}  // namespace

HookSettings settings_from_env(const std::function<const char*(const char*)>& get) {
    HookSettings s;
    if (const char* v = get("STRATA_JASOSA_RUN")) s.run_files = split_path_list(v);
    if (const char* v = get("STRATA_JASOSA_TRACE")) s.trace_file = v;
    if (const char* v = get("STRATA_JASOSA_LAYERS"); v && *v) s.trace_layers = parse_layers(v);
    s.loop = parse_loop(get("STRATA_JASOSA_LOOP"));
    if (const char* v = get("STRATA_JASOSA_LOG")) s.log_file = v;
    s.notes = parse_notes(get("STRATA_JASOSA_NOTES"), get("STRATA_JASOSA_NOTE_PREFIX"), get("STRATA_JASOSA_NOTE_SUFFIX"));
    return s;
}

std::unique_ptr<Hook> Hook::make(const HookSettings& s, const Header& model, SpyConfig cfg) {
    if (!s.on()) return nullptr;
    std::unique_ptr<Hook> h(new Hook());
    h->loop_cfg_ = s.loop;
    h->notes_cfg_ = s.notes;
    if (!s.log_file.empty()) {
        h->log_.open(s.log_file);
        if (!h->log_) throw std::runtime_error("jasosa: cannot write " + s.log_file);
        cfg.keep_scores = true;
    }
    if (!s.run_files.empty()) {
        h->spy_.emplace(load_many(s.run_files, model, &h->from_), cfg);
        PromptSpy facts(h->spy_->fingerprints());
        if (!facts.empty()) h->facts_.emplace(std::move(facts));
    }
    if (!s.capture_file.empty()) {
        if (s.capture_layers.empty()) throw std::runtime_error("jasosa: a capture needs its layers");
        for (int il : s.capture_layers)
            if (il < 0 || il >= kOutputLayer) throw std::runtime_error("jasosa: a capture takes middle layers, not the output row");
        h->capture_file_ = s.capture_file;
        h->capture_layers_ = s.capture_layers;
        h->capture_.header = model;
    }
    if (!s.trace_file.empty()) {
        TraceConfig tc;
        tc.layers = s.trace_layers;
        h->rec_.emplace(model, tc);
        h->trace_file_ = s.trace_file;
        h->trace_layers_ = s.trace_layers;
    }
    return h;
}

bool Hook::wants_layer(int il) const {
    return (spy_ && spy_->wants_layer(il)) || (rec_ && rec_->wants_layer(il));
}

bool Hook::wants_routes() const { return (spy_ && spy_->wants_routes()) || (rec_ && rec_->wants_routes()); }

void Hook::on_hidden(int il, int64_t pos, const float* h, int n_embd) {
    if (spy_) spy_->on_hidden(il, pos, h, n_embd);
    if (rec_) rec_->on_hidden(il, pos, h, n_embd);
}

void Hook::on_route(int il, int64_t pos, const int32_t* experts, int k) {
    if (spy_) spy_->on_route(il, pos, experts, k);
    if (rec_) rec_->on_route(il, pos, experts, k);
}

void Hook::on_logits(int64_t pos, float* logits, int n_vocab) {
    const bool writing = notes_ && notes_->writing();   // a note's token is forced: nothing acts on these logits
    const size_t events_before = notes_ ? notes_->events().size() : 0;
    if (writing) {
        if (spy_) spy_->on_rewind(pos);   // forget the rows seen at this position
    } else {
        if (spy_) spy_->on_logits(pos, logits, n_vocab);
        if (loop_) loop_->on_logits(pos, logits, n_vocab);
        if (notes_ && spy_) notes_->on_fires(spy_->last_fires());   // with wait 0 a note can start at this very step
    }
    if (rec_) rec_->on_logits(pos, logits, n_vocab);
    if (log_.is_open()) {   // what the token is picked from, and what acted on it
        pending_ = LogStep{};
        pending_.pos = pos;
        pending_.forced = notes_ && notes_->writing();
        std::vector<int32_t> idx((size_t) n_vocab);
        for (int i = 0; i < n_vocab; ++i) idx[(size_t) i] = i;
        const size_t k = std::min<size_t>(8, idx.size());
        std::partial_sort(idx.begin(), idx.begin() + (long) k, idx.end(), [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
        for (size_t i = 0; i < k; ++i) pending_.top.push_back({idx[i], logits[idx[i]]});
        if (notes_)
            for (size_t i = events_before; i < notes_->events().size(); ++i)
                if (notes_->events()[i].kind == NoteEvent::Started) pending_.note_starts = (int64_t) notes_->events()[i].record;
        if (spy_ && !writing) {
            pending_.scores = spy_->last_scores();
            for (const Fire& f : spy_->last_fires()) pending_.fires.push_back({f.record, f.score, f.gate, record_name(f.record)});
        }
    }
}

void Hook::on_picked(int64_t pos, int32_t token) {
    if (spy_) spy_->on_picked(pos, token);
    if (rec_) rec_->on_picked(pos, token);
    if (loop_) loop_->on_picked(pos, token);
    const size_t events_before = notes_ ? notes_->events().size() : 0;
    if (notes_) notes_->on_picked(token);
    if (notes_)
        for (size_t i = events_before; i < notes_->events().size(); ++i)
            if (notes_->events()[i].kind == NoteEvent::Started) pending_.note_starts = (int64_t) notes_->events()[i].record;
    if (log_.is_open()) {
        pending_.step = log_step_++;
        pending_.token = token;
        if (loop_) pending_.guard = {true, loop_->armed(), loop_->off(), loop_->raises(), loop_->lowers(), loop_->blocks()};
        log_ << step_line(pending_, log_text_) << '\n';
        log_.flush();
    }
}

void Hook::on_rewind(int64_t pos) {
    if (spy_) spy_->on_rewind(pos);
    if (rec_) rec_->on_rewind(pos);
    if (loop_) loop_->on_rewind(pos);
}

std::vector<int> Hook::prompt_layers() const {
    std::vector<int> out = facts_ ? facts_->layers() : std::vector<int>{};
    out.insert(out.end(), capture_layers_.begin(), capture_layers_.end());
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

void Hook::begin_prompt() {
    if (facts_) facts_->begin();
    prompt_missed_ = 0;
    capture_.steps.clear();
}

void Hook::on_prompt_row(int il, int64_t pos, const float* h, int n_embd) {
    if (facts_) facts_->on_row(il, pos, h, n_embd);
    if (capture_file_.empty() || std::find(capture_layers_.begin(), capture_layers_.end(), il) == capture_layers_.end()) return;
    if ((uint32_t) n_embd != capture_.header.n_embd) throw std::invalid_argument("jasosa: a captured row of another width");
    // rows come layer by layer for a call's tokens, and calls in order: find the step, or add it in its place
    auto it = std::lower_bound(capture_.steps.begin(), capture_.steps.end(), pos,
                               [](const Step& a, int64_t p) { return a.pos < p; });
    if (it == capture_.steps.end() || it->pos != pos) {
        Step st;
        st.pos = pos;
        st.picked = pos >= 0 && (size_t) pos < capture_ids_.size() ? capture_ids_[(size_t) pos] : -1;
        it = capture_.steps.insert(it, std::move(st));
    }
    for (const Key& k : it->keys)
        if ((int) k.layer == il) return;   // the same row twice (a call read again): the first stays
    it->keys.push_back(quantize(h, n_embd, (uint16_t) il));
}

void Hook::end_prompt(long long missed) {
    prompt_missed_ = missed;
    if (!facts_) return;
    const std::vector<Fire> f = facts_->fires();
    if (notes_) notes_->arm(f);
}

void Hook::attach_loop(LoopTokens t, LoopGuard::Log log) {
    if (!loop_cfg_) throw std::logic_error("jasosa: attach_loop without STRATA_JASOSA_LOOP");
    if (!log) log = [](const std::string& s) { std::fprintf(stderr, "strata-poly: jasosa: %s\n", s.c_str()); };
    loop_.emplace(*loop_cfg_, std::move(t), std::move(log));
}

bool Hook::wants_notes() const {
    if (!spy_ || !notes_cfg_.on) return false;
    for (size_t i = 0; i < spy_->records(); ++i)
        if ((spy_->record(i).action & kActNote) != 0) return true;
    return false;
}

void Hook::attach_notes(const Vocab& v, NoteInjector::Log log) {
    if (!wants_notes()) throw std::logic_error("jasosa: attach_notes without note records");
    attach_notes(note_tokens(v), note_texts(spy_->fingerprints(), notes_cfg_, v), std::move(log));
}

void Hook::attach_notes(NoteTokens t, std::vector<NoteText> notes, NoteInjector::Log log) {
    if (!wants_notes()) throw std::logic_error("jasosa: attach_notes without note records");
    if (!log) log = [](const std::string& s) { std::fprintf(stderr, "strata-poly: jasosa: %s\n", s.c_str()); };
    notes_.emplace(notes_cfg_, std::move(t), std::move(notes), std::move(log));
    if (!from_.empty()) notes_->name_records([this](size_t r) { return record_name(r); });
}

std::string Hook::record_name(size_t record) const {
    if (record >= from_.size()) return "#" + std::to_string(record);
    const std::string& f = from_[record].file;
    const size_t slash = f.find_last_of("/\\");
    return (slash == std::string::npos ? f : f.substr(slash + 1)) + " #" + std::to_string(from_[record].index);
}

void Hook::require(const EngineGives& g) const {
    if (loop_cfg_ && !loop_) throw std::runtime_error("jasosa: STRATA_JASOSA_LOOP is set and the loop guard was not given the vocabulary");
    if (wants_notes() && !notes_) throw std::runtime_error("jasosa: the fingerprints have note records and the injector was not given the vocabulary");
    const auto given = [&](int il) { return std::find(g.layers.begin(), g.layers.end(), il) != g.layers.end(); };
    const auto name = [](int il) { return il == kOutputLayer ? std::string("out") : std::to_string(il); };
    if (spy_) {
        for (uint16_t il : spy_->layers())
            if (!given(il))
                throw std::runtime_error("jasosa: the fingerprints have keys at layer " + name(il) +
                                         ", and this engine gives only the output row (out) for now");
        if (facts_)
            for (int il : facts_->layers())
                if (std::find(g.prompt_layers.begin(), g.prompt_layers.end(), il) == g.prompt_layers.end())
                    throw std::runtime_error("jasosa: the fingerprints have fact records keyed at layer " + name(il) +
                                             " of the prompt, and this engine does not give the prompt's rows there");
        if (spy_->wants_routes() && !g.routes)
            throw std::runtime_error("jasosa: the fingerprints have records with routed experts, and this engine does "
                                     "not report them yet: mark them with --no-route");
    }
    for (int il : capture_layers_)
        if (std::find(g.prompt_layers.begin(), g.prompt_layers.end(), il) == g.prompt_layers.end())
            throw std::runtime_error("jasosa: a capture asks for the prompt's rows at layer " + name(il) +
                                     ", and this engine does not give them there");
    for (int il : trace_layers_)
        if (rec_ && !given(il))
            throw std::runtime_error("jasosa: STRATA_JASOSA_LAYERS asks for layer " + name(il) +
                                     ", and this engine gives only the output row (out) for now");
}

void Hook::before_pick(int64_t pos, const float* out_row, int n_embd, float* logits, int n_vocab) {
    if (wants_layer(kOutputLayer)) on_hidden(kOutputLayer, pos, out_row, n_embd);
    on_logits(pos, logits, n_vocab);
}

void Hook::finish() {
    if (rec_) save(trace_file_, rec_->trace());
    if (!capture_file_.empty()) save(capture_file_, capture_);
}

}  // namespace strata::poly::jasosa
