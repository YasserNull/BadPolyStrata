// src/poly/jasosa/hook.cpp - the environment's settings, and the Tap that feeds the spy and the recorder.
#include "hook.hpp"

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
    if (const char* v = get("STRATA_JASOSA_RUN")) s.run_file = v;
    if (const char* v = get("STRATA_JASOSA_TRACE")) s.trace_file = v;
    if (const char* v = get("STRATA_JASOSA_LAYERS"); v && *v) s.trace_layers = parse_layers(v);
    return s;
}

std::unique_ptr<Hook> Hook::make(const HookSettings& s, const Header& model, SpyConfig cfg) {
    if (!s.on()) return nullptr;
    std::unique_ptr<Hook> h(new Hook());
    if (!s.run_file.empty()) h->spy_.emplace(load_for(s.run_file, model), cfg);
    if (!s.trace_file.empty()) {
        TraceConfig tc;
        tc.layers = s.trace_layers;
        h->rec_.emplace(model, tc);
        h->trace_file_ = s.trace_file;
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
    if (spy_) spy_->on_logits(pos, logits, n_vocab);
    if (rec_) rec_->on_logits(pos, logits, n_vocab);
}

void Hook::on_picked(int64_t pos, int32_t token) {
    if (spy_) spy_->on_picked(pos, token);
    if (rec_) rec_->on_picked(pos, token);
}

void Hook::on_rewind(int64_t pos) {
    if (spy_) spy_->on_rewind(pos);
    if (rec_) rec_->on_rewind(pos);
}

void Hook::finish() {
    if (rec_) save(trace_file_, rec_->trace());
}

}  // namespace strata::poly::jasosa
