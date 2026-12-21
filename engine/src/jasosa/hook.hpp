// src/jasosa/hook.hpp - what an engine holds to run the spy: the settings read from the environment, and one Tap
// that feeds the spy (runtime mode) and the trace recorder (training mode) together.  With neither set there is no
// Hook at all, and the engine does what it did without one.
//
//   STRATA_JASOSA_RUN=FILE.jssa       runtime mode: load the fingerprints, fire the penalty neurons; several files of one
//                                     model are a path list (a.jssa:b.jssa, ';' on Windows), their records one set
//   STRATA_JASOSA_TRACE=FILE.jstr     training mode: record every token's path, written by finish()
//   STRATA_JASOSA_LAYERS=20,30,out    the layers the trace keeps (default: out, the output row)
//   STRATA_JASOSA_LOG=FILE.jsonl      one JSON line per step: token, top 8 logits, scores of the records, fires, guard (steplog.hpp)
//   STRATA_JASOSA_LOOP=24:4           the loop guard (loop.hpp): after 4 copies of a 24-token span, help the model out
//   STRATA_JASOSA_NOTES=3:64          note records (notes.hpp, NOTES.md): at most 3 notes an answer, 64 tokens' wait
//   STRATA_JASOSA_NOTE_PREFIX / _SUFFIX  the words around a note
//
// Both may be set: training with the spy on is how a person checks that a new record fixes the answer.
#pragma once

#include "facts.hpp"
#include "loop.hpp"
#include "notes.hpp"
#include "spy.hpp"
#include "steplog.hpp"
#include "trace.hpp"

#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace strata::poly::jasosa {

struct HookSettings {
    std::vector<std::string> run_files;   ///< one set of records, file after file (load_many)
    std::string trace_file;
    std::vector<int> trace_layers{kOutputLayer};
    std::optional<LoopConfig> loop;
    std::string log_file;
    NoteConfig notes;   ///< used only when the run file has note records
    std::string capture_file;          ///< capture (FACTS.md): the prompt's rows at capture_layers, as a .jstr trace
    std::vector<int> capture_layers;   ///< middle layers only (not out)
    bool on() const {
        return !run_files.empty() || !trace_file.empty() || loop.has_value() || !log_file.empty() || !capture_file.empty();
    }
};

/// The settings from the environment; `get` stands for std::getenv (tests pass their own).  Throws
/// std::invalid_argument on a layer list it cannot read.
HookSettings settings_from_env(const std::function<const char*(const char*)>& get);

/// What an engine can hand the hook: the layers whose rows it copies (kOutputLayer for the output row), and whether
/// it reports the routed experts.
struct EngineGives {
    std::vector<int> layers;
    bool routes = false;
    std::vector<int> prompt_layers;   ///< the layers whose rows of the prompt's tokens it hands over (set_row_tap)
};

class Hook final : public Tap {
public:
    /// nullptr when the settings are off.  Throws std::runtime_error when the fingerprints cannot be loaded or were
    /// made for another model: a spy that was asked for and is not there must not pass for one that found nothing.
    static std::unique_ptr<Hook> make(const HookSettings& s, const Header& model, SpyConfig cfg = {});

    bool wants_layer(int il) const override;
    bool wants_routes() const override;
    void on_hidden(int il, int64_t pos, const float* h, int n_embd) override;
    void on_route(int il, int64_t pos, const int32_t* experts, int k) override;
    /// The spy acts first; the trace keeps the logits the token is then picked from.  While a note is being written
    /// (forced() >= 0) the spy and the loop guard do not act and no note can start; the trace still records.
    void on_logits(int64_t pos, float* logits, int n_vocab) override;
    void on_picked(int64_t pos, int32_t token) override;
    void on_rewind(int64_t pos) override;

    /// Throws std::runtime_error when the spy or the trace needs a layer or the routes that `g` does not give: a record
    /// that can never fire, or a trace without the rows asked for, must not pass for one that works.
    void require(const EngineGives& g) const;

    /// One token's turn with only the output row: on_hidden(kOutputLayer) when it is wanted, then on_logits().  The
    /// caller picks from `logits` after it and calls on_picked().
    void before_pick(int64_t pos, const float* out_row, int n_embd, float* logits, int n_vocab);

    /// Writes the trace and the capture, when there are.  The engine calls it when an answer ends.
    void finish();

    /// The loop guard needs the vocabulary: call this with loop_tokens() when the settings ask for one.  `log` gets its
    /// lines (default: stderr).
    void attach_loop(LoopTokens t, LoopGuard::Log log = nullptr);
    /// A resumed run: the ids taken from the earlier run, as the guard's history (see LoopGuard::seed).
    void seed_loop(const std::vector<int32_t>& ids, int64_t first_pos) { if (loop_) loop_->seed(ids, first_pos); }
    /// The step log (STRATA_JASOSA_LOG): `text` gives a token's text; `base` is the step number of the first token this
    /// run picks (a resumed run: the K ids it took over).
    void set_log(std::function<std::string(int32_t)> text, int64_t base) { log_text_ = std::move(text); log_step_ = base; }
    const LoopGuard* loop() const { return loop_ ? &*loop_ : nullptr; }

    /// True when the spy has note records and notes are on: then call attach_notes() before require().
    bool wants_notes() const;
    /// The note injector needs the vocabulary (the ids of each note, <think>, </think>, sentence ends).  `log` gets its
    /// lines (default: stderr).  Throws std::runtime_error when a note writes a special token.
    void attach_notes(const Vocab& v, NoteInjector::Log log = nullptr);
    /// The same with the tokens and notes made already (tests, or an engine with its own vocabulary).
    void attach_notes(NoteTokens t, std::vector<NoteText> notes, NoteInjector::Log log = nullptr);
    /// The prompt's ids followed by a resumed run's (see NoteInjector::seed).  Call before the first pick.
    void seed_notes(const std::vector<int32_t>& ids, int64_t first_step) { if (notes_) notes_->seed(ids, first_step); }
    /// The token the next pick must be (a note being written), or -1: pick as usual.  The engine still calls
    /// before_pick() (the trace keeps the model's own logits) and on_picked() with this token.
    int32_t forced() const { return notes_ ? notes_->forced() : -1; }
    const NoteInjector* notes() const { return notes_ ? &*notes_ : nullptr; }

    /// Fact records (FACTS.md): the layers the engine should tap for the prompt's rows (empty: no tap).  For a prompt,
    /// call begin_prompt(), then on_prompt_row() for each new token's row at those layers, then end_prompt() before
    /// the first pick, with the rows the engine could not copy.  end_prompt() arms the notes of the records that fired.
    std::vector<int> prompt_layers() const;
    void begin_prompt();
    void on_prompt_row(int il, int64_t pos, const float* h, int n_embd);
    void end_prompt(long long missed);
    /// A capture's prompt ids: each captured step's `picked` is the prompt's token at its position.
    void capture_prompt(const std::vector<int32_t>& ids) { capture_ids_ = ids; }
    /// The capture's steps (one per new prompt token), by position.  Empty without a capture.
    const Trace& capture() const { return capture_; }
    const PromptSpy* facts() const { return facts_ ? &*facts_ : nullptr; }
    /// The rows end_prompt() was told the engine missed.
    long long prompt_missed() const { return prompt_missed_; }

    const Spy* spy() const { return spy_ ? &*spy_ : nullptr; }
    /// Where the spy's record came from (its file and its number there).  Throws std::out_of_range without one.
    const RecordFrom& source(size_t record) const { return from_.at(record); }
    /// "a.jssa #0" for the record: how stderr and the step log name it.
    std::string record_name(size_t record) const;
    const TraceRecorder* recorder() const { return rec_ ? &*rec_ : nullptr; }

private:
    Hook() = default;
    std::optional<Spy> spy_;
    std::optional<PromptSpy> facts_;
    std::string capture_file_;
    std::vector<int> capture_layers_;
    std::vector<int32_t> capture_ids_;
    Trace capture_;
    long long prompt_missed_ = 0;
    std::vector<RecordFrom> from_;
    std::optional<TraceRecorder> rec_;
    std::optional<LoopConfig> loop_cfg_;
    std::optional<LoopGuard> loop_;
    NoteConfig notes_cfg_;
    std::optional<NoteInjector> notes_;
    std::ofstream log_;
    std::function<std::string(int32_t)> log_text_;
    int64_t log_step_ = 0;
    LogStep pending_;
    std::string trace_file_;
    std::vector<int> trace_layers_;
};

}  // namespace strata::poly::jasosa
