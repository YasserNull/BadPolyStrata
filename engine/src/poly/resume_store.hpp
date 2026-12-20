// src/poly/resume_store.hpp - the resume store: the conversation's state on disk while an answer is written, so that
// after the server or the engine stops (Ctrl+C, a crash, a power loss) a prompt that goes on from where it stopped
// reads only what came after the last checkpoint.  Pure host code: no engine and no GPU.  main.cpp
// (Session::resume_*) copies the rows and the states out of the engine and hands them here.
//
// A store is one folder that the client names for a request (CKPT_DIR; hurairah sends <project>/.hurairah/resume), so a
// project's conversations stay in the project.  Each conversation is a folder c-<16 hex> inside it:
//   meta            what the record holds, written last (a temporary name, flushed, renamed): the tokens, the row
//                   chunks of the rows file, up to three states and their positions, each part's hash, and a hash of
//                   itself.  A record whose meta is missing or fails its hash is not read.
//   rows-<gen>.bin  the attention rows, appended a chunk at a time as the engine's save_rows() wrote them, never
//                   rewritten in place; a file grown past twice what the record still uses is copied to the next gen.
//   state-<k>.bin   a recurrent state (k = 0, 1, 2).  The slot overwritten is one the meta does not point to, so a write
//                   cut short leaves the meta's states whole.
// A record is bound to the engine (its binds) and to the row and state sizes: one of another model or engine stays in
// the folder (the limits count it) and is never read.
//
// Why a store of its own and not SAVE's session files: a session file is written whole between requests.  This one is
// written while an answer runs, a few times a minute, and only what changed goes to the disk: the rows a checkpoint adds
// and one state.  The hashes find corruption; they do not authenticate a file.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <io.h>
#include <fcntl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::poly::resume {

namespace fs = std::filesystem;

// The settings (--resume-* on the command line).  Everything is on unless a flag says otherwise; a request still writes
// nothing without a folder (CKPT_DIR).
struct Options {
    bool on = true;               // --resume-store off: no folder is taken and nothing is written or read
#if defined(__ANDROID__)
    double every_sec = 30.0;      // --resume-every-sec: a checkpoint this often while an answer is written (0: none)
#else
    double every_sec = 10.0;
#endif
    int64_t min_tokens = 128;     // --resume-min-tokens: and only once the answer has gone this many tokens further
    bool fsync = true;            // --resume-fsync 0|1: flush to the disk before the meta names a part (power loss)
    int keep = 4;                 // --resume-keep: conversations a folder keeps
    int64_t mib = 8192;           // --resume-mib: a folder's size at most
    int days = 7;                 // --resume-days: a conversation not written for this long goes
    int64_t min_gain = 256;       // a record is read only when it gets the prompt this much further than memory does
    int64_t free_mib = 4096;      // a write leaves this much of the disk free
    int64_t cut_keep = 8192;      // a request that parts from a record this close to its end cuts it back; farther: a new record
};

inline constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'R', 'S', 'M', '1'};

// A 64-bit hash for corruption checks (not adversarial input): 8 bytes a step, mixed, then the tail.
inline uint64_t hash64(const void* data, size_t n, uint64_t h = 0x9E3779B97F4A7C15ull) {
    const uint8_t* p = (const uint8_t*) data;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h ^= w;
        h *= 0x9FB21C651E98DF25ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) {
        h ^= p[i];
        h *= 0x100000001B3ull;
    }
    h ^= (uint64_t) n;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 31;
    return h;
}

struct Chunk {
    uint64_t off = 0;   // in the rows file
    int64_t first = 0, count = 0;   // rows [first, first + count), laid out as one save_rows(first, count) call
    uint64_t hash = 0;
};

enum StateKind : uint32_t { kPrompt = 1, kReply = 2, kEnd = 3 };

struct StateRef {
    uint32_t slot = 0;   // state-<slot>.bin
    uint32_t kind = kReply;
    int64_t pos = 0;     // the tokens read when it was saved
    uint64_t hash = 0;
};

struct Record {
    fs::path dir;                  // the record's folder
    uint64_t binds = 0, row_bytes = 0, state_bytes = 0;
    int64_t prompt_n = 0;          // the tokens of the prompt of the request that last wrote it
    int64_t rows = 0;              // the rows [0, rows) that the chunks hold for ids
    int64_t updated = 0;           // unix seconds of the last write
    int64_t rows_gen = 0;          // rows-<gen>.bin
    std::string request;           // the request id (GEN resume_req=) that last wrote it
    std::vector<int32_t> ids;      // the conversation's tokens; ids.size() > the position of its states
    std::vector<Chunk> chunks;     // by first, back to back; a chunk's rows past the next chunk's first are not its own
    std::vector<StateRef> states;  // at most three
    // not in the meta
    uint64_t file_end = 0;         // the rows file's size, as this process wrote it
    uint64_t disk_bytes = 0;       // the folder's files, for the limits

    fs::path rows_path() const { return dir / ("rows-" + std::to_string(rows_gen) + ".bin"); }
    fs::path state_path(uint32_t slot) const { return dir / ("state-" + std::to_string(slot) + ".bin"); }
    // the bytes the chunks still need
    uint64_t used_bytes() const {
        uint64_t b = 0;
        for (const Chunk& c : chunks) b += (uint64_t) c.count * row_bytes;
        return b;
    }
};

// ---- the meta file ----

struct MetaWriter {
    std::string b;
    template<class T> void put(const T& v) { b.append((const char*) &v, sizeof v); }
    void raw(const void* p, size_t n) { b.append((const char*) p, n); }
};

inline std::string encode_meta(const Record& r) {
    MetaWriter w;
    w.raw(kMagic, sizeof kMagic);
    w.put(r.binds);
    w.put(r.row_bytes);
    w.put(r.state_bytes);
    w.put(r.prompt_n);
    w.put(r.rows);
    w.put(r.updated);
    w.put(r.rows_gen);
    const uint32_t rl = (uint32_t) r.request.size();
    w.put(rl);
    w.raw(r.request.data(), rl);
    w.put((uint64_t) r.ids.size());
    w.raw(r.ids.data(), r.ids.size() * 4);
    w.put((uint64_t) r.chunks.size());
    for (const Chunk& c : r.chunks) {
        w.put(c.off);
        w.put(c.first);
        w.put(c.count);
        w.put(c.hash);
    }
    w.put((uint64_t) r.states.size());
    for (const StateRef& s : r.states) {
        w.put(s.slot);
        w.put(s.kind);
        w.put(s.pos);
        w.put(s.hash);
    }
    const uint64_t h = hash64(w.b.data(), w.b.size());
    w.put(h);
    return w.b;
}

// False, with why, for a meta that is not whole, fails its hash or does not add up.
inline bool decode_meta(const std::string& b, Record& r, std::string& why) {
    size_t at = 0;
    const auto get = [&](void* p, size_t n) {
        if (b.size() - at < n || at > b.size()) return false;
        std::memcpy(p, b.data() + at, n);
        at += n;
        return true;
    };
    if (b.size() < sizeof kMagic + 8 || std::memcmp(b.data(), kMagic, sizeof kMagic) != 0) return why = "not a resume meta", false;
    uint64_t want = 0;
    std::memcpy(&want, b.data() + b.size() - 8, 8);
    if (hash64(b.data(), b.size() - 8) != want) return why = "the meta fails its hash", false;
    at = sizeof kMagic;
    uint32_t rl = 0;
    uint64_t n = 0;
    if (!get(&r.binds, 8) || !get(&r.row_bytes, 8) || !get(&r.state_bytes, 8) || !get(&r.prompt_n, 8) ||
        !get(&r.rows, 8) || !get(&r.updated, 8) || !get(&r.rows_gen, 8) || !get(&rl, 4) || rl > 256)
        return why = "the meta is cut short", false;
    r.request.assign(rl, '\0');
    if (!get(r.request.data(), rl) || !get(&n, 8) || n > (uint64_t) (b.size() / 4)) return why = "the meta is cut short", false;
    r.ids.resize((size_t) n);
    if (!get(r.ids.data(), (size_t) n * 4) || !get(&n, 8) || n > 1u << 20) return why = "the meta is cut short", false;
    r.chunks.resize((size_t) n);
    for (Chunk& c : r.chunks)
        if (!get(&c.off, 8) || !get(&c.first, 8) || !get(&c.count, 8) || !get(&c.hash, 8)) return why = "the meta is cut short", false;
    if (!get(&n, 8) || n > 3) return why = "the meta is cut short", false;
    r.states.resize((size_t) n);
    for (StateRef& s : r.states)
        if (!get(&s.slot, 4) || !get(&s.kind, 4) || !get(&s.pos, 8) || !get(&s.hash, 8)) return why = "the meta is cut short", false;
    if (at + 8 != b.size()) return why = "the meta has bytes past its end", false;
    // it adds up: rows back to back from 0 up to `rows`, states inside the rows, ids past them
    int64_t next = 0;
    for (const Chunk& c : r.chunks) {
        if (c.first > next || c.first < 0) return why = "the chunks leave a gap", false;
        if (c.count < 1) return why = "an empty chunk", false;
        next = std::max(next, c.first + c.count);
    }
    if (r.rows < 0 || r.rows > next || r.rows > (int64_t) r.ids.size()) return why = "the rows do not match the chunks", false;
    for (const StateRef& s : r.states)
        if (s.slot > 2 || s.pos < 1 || s.pos > r.rows || s.pos >= (int64_t) r.ids.size()) return why = "a state out of place", false;
    if (r.prompt_n < 0 || r.prompt_n > (int64_t) r.ids.size()) return why = "the prompt does not fit the tokens", false;
    return true;
}

// ---- files ----

// Flushes a file's bytes to the disk.  False: it cannot be opened or flushed.
inline bool sync_file(const fs::path& p) {
#if defined(_WIN32)
    const int fd = _wopen(p.wstring().c_str(), _O_RDWR | _O_BINARY);
    if (fd < 0) return false;
    const bool ok = _commit(fd) == 0;
    _close(fd);
    return ok;
#else
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;
    const bool ok = ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

inline void sync_dir(const fs::path& d) {
#if !defined(_WIN32)
    const int fd = ::open(d.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void) ::fsync(fd);
        ::close(fd);
    }
#else
    (void) d;
#endif
}

// A new file, or one emptied, readable by its owner only.
inline FILE* open_private(const fs::path& p, const char* mode) {
#if defined(_WIN32)
    return _wfopen(p.wstring().c_str(), mode[0] == 'a' ? L"ab" : L"wb");
#else
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | (mode[0] == 'a' ? O_APPEND : O_TRUNC), 0600);
    if (fd < 0) return nullptr;
    FILE* f = ::fdopen(fd, mode[0] == 'a' ? "ab" : "wb");
    if (!f) ::close(fd);
    return f;
#endif
}

inline bool write_file(const fs::path& p, const void* data, size_t n) {
    FILE* f = open_private(p, "w");
    if (!f) return false;
    const bool ok = std::fwrite(data, 1, n, f) == n;
    return std::fclose(f) == 0 && ok;
}

inline bool read_file(const fs::path& p, std::string& out, uint64_t most) {
    std::error_code ec;
    const uint64_t n = fs::file_size(p, ec);
    if (ec || n > most) return false;
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    out.assign((size_t) n, '\0');
    in.read(out.data(), (std::streamsize) n);
    return (uint64_t) in.gcount() == n;
}

// Reads `n` bytes at `off` of a file.
inline bool read_at(const fs::path& p, uint64_t off, void* dst, size_t n) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    in.seekg((std::streamoff) off);
    in.read((char*) dst, (std::streamsize) n);
    return (size_t) in.gcount() == n;
}

inline uint64_t dir_bytes(const fs::path& d) {
    uint64_t b = 0;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(d, ec)) {
        std::error_code e2;
        if (e.is_regular_file(e2)) b += e.file_size(e2);
    }
    return b;
}

inline int64_t unix_now() {
    return (int64_t) std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}

inline int64_t common(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t b_len) {
    size_t n = 0;
    const size_t m = std::min(a.size(), b_len);
    while (n < m && a[n] == b[n]) ++n;
    return (int64_t) n;
}

// ---- the writer: the slow part of a checkpoint on a thread of its own ----

// What a checkpoint leaves for the writer: the rows file to flush (its chunks were appended already), a state to write
// to its slot, the meta that names them, and files that go once the meta is in place.
struct Job {
    fs::path dir;
    fs::path rows;                  // flushed when fsync is on
    int state_slot = -1;
    std::vector<uint8_t> state;     // its buffer goes back to the writer for the next job
    std::string meta;
    std::vector<fs::path> remove;   // after the meta: a rows file of an older gen
    bool fsync = true;
};

class Writer {
public:
    Writer() : th_([this] { run(); }) {}
    ~Writer() {
        {
            std::lock_guard<std::mutex> lk(m_);
            quit_ = true;
        }
        cv_.notify_all();
        th_.join();
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    bool busy() const {
        std::lock_guard<std::mutex> lk(m_);
        return job_.has_value() || running_;
    }
    // Hands a job over; waits for the one before it when `wait`, else gives up (false) while one runs.
    bool put(Job&& j, bool wait) {
        std::unique_lock<std::mutex> lk(m_);
        if (job_ || running_) {
            if (!wait) return false;
            idle_.wait(lk, [&] { return !job_ && !running_; });
        }
        job_ = std::move(j);
        cv_.notify_all();
        return true;
    }
    void wait_idle() {
        std::unique_lock<std::mutex> lk(m_);
        idle_.wait(lk, [&] { return !job_ && !running_; });
    }
    // A buffer for a state of `n` bytes: the last job's, when it has one.
    std::vector<uint8_t> buffer(size_t n) {
        std::vector<uint8_t> b;
        {
            std::lock_guard<std::mutex> lk(m_);
            b.swap(spare_);
        }
        b.resize(n);
        return b;
    }
    int failures() const { return failures_.load(); }
    std::string last_error() const {
        std::lock_guard<std::mutex> lk(m_);
        return error_;
    }

private:
    void run() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return quit_ || job_.has_value(); });
                if (!job_) return;   // quit with nothing left
                j = std::move(*job_);
                job_.reset();
                running_ = true;
            }
            std::string why = work(j);
            {
                std::lock_guard<std::mutex> lk(m_);
                running_ = false;
                if (!why.empty()) {
                    error_ = why;
                    failures_.fetch_add(1);
                }
                if (spare_.capacity() < j.state.capacity()) spare_.swap(j.state);
            }
            if (!why.empty()) std::fprintf(stderr, "strata-poly: resume store: %s\n", why.c_str());
            idle_.notify_all();
        }
    }
    static std::string work(Job& j) {
        std::error_code ec;
        if (j.fsync && !j.rows.empty() && fs::exists(j.rows, ec) && !sync_file(j.rows))
            return "cannot flush " + j.rows.string();
        if (j.state_slot >= 0) {
            const fs::path p = j.dir / ("state-" + std::to_string(j.state_slot) + ".bin");
            if (!write_file(p, j.state.data(), j.state.size())) return "cannot write " + p.string();
            if (j.fsync && !sync_file(p)) return "cannot flush " + p.string();
        }
        const fs::path tmp = j.dir / "meta.tmp", meta = j.dir / "meta";
        if (!write_file(tmp, j.meta.data(), j.meta.size())) return "cannot write " + tmp.string();
        if (j.fsync && !sync_file(tmp)) return "cannot flush " + tmp.string();
        fs::rename(tmp, meta, ec);
        if (ec) return "cannot rename " + tmp.string() + ": " + ec.message();
        if (j.fsync) sync_dir(j.dir);
        for (const fs::path& p : j.remove) fs::remove(p, ec);
        return {};
    }

    mutable std::mutex m_;
    std::condition_variable cv_, idle_;
    std::optional<Job> job_;
    bool running_ = false, quit_ = false;
    std::vector<uint8_t> spare_;
    std::atomic<int> failures_{0};
    std::string error_;
    std::thread th_;
};

// ---- a folder of records ----

class Store {
public:
    Store(fs::path root, const Options& o, uint64_t binds, uint64_t row_bytes, uint64_t state_bytes)
        : root_(std::move(root)), o_(o), binds_(binds), row_(row_bytes), state_(state_bytes) {}

    const fs::path& root() const { return root_; }
    const Options& options() const { return o_; }
    size_t size() const { return recs_.size(); }
    Record& at(size_t i) { return recs_[i]; }
    const Record& at(size_t i) const { return recs_[i]; }

    // Makes the folder (0700) and reads the records' metas.  False, with why: the folder cannot be used.
    bool open(std::string& why) {
        std::error_code ec;
        if (!root_.is_absolute()) return why = "the folder must be an absolute path", false;
        if (fs::is_symlink(root_, ec)) return why = "the folder is a link", false;
        fs::create_directories(root_, ec);
        if (ec || !fs::is_directory(root_, ec)) return why = "cannot make the folder: " + ec.message(), false;
        fs::permissions(root_, fs::perms::owner_all, fs::perm_options::replace, ec);
        recs_.clear();
        for (const auto& e : fs::directory_iterator(root_, ec)) {
            const std::string name = e.path().filename().string();
            std::error_code e2;
            if (name.size() != 18 || name.rfind("c-", 0) != 0 || !e.is_directory(e2) || e.is_symlink(e2)) continue;
            Record r;
            std::string bytes, w;
            if (!read_file(e.path() / "meta", bytes, 1ull << 30) || !decode_meta(bytes, r, w)) {
                // a folder without a whole meta: a record that never finished its first write, or a damaged one
                Record dead;
                dead.dir = e.path();
                dead.binds = 0;
                dead.updated = 0;
                dead.disk_bytes = dir_bytes(e.path());
                recs_.push_back(std::move(dead));
                continue;
            }
            r.dir = e.path();
            r.file_end = fs::file_size(r.rows_path(), e2);
            if (e2) r.file_end = 0;
            r.disk_bytes = dir_bytes(e.path());
            recs_.push_back(std::move(r));
        }
        return true;
    }

    bool usable(const Record& r) const {
        return r.binds == binds_ && r.row_bytes == row_ && r.state_bytes == state_ && !r.ids.empty();
    }

    struct Pick {
        int rec = -1, state = -1;
        int64_t pos = 0;
    };
    // The deepest state a prompt of `ids` can go on from: its tokens up to the state the same as the record's, and at
    // least one token of the prompt left to read (the logits of the next pick come from it).
    Pick best(const std::vector<int32_t>& ids) const {
        Pick p;
        const int64_t n = (int64_t) ids.size();
        for (size_t i = 0; i < recs_.size(); ++i) {
            const Record& r = recs_[i];
            if (!usable(r)) continue;
            const int64_t same = common(r.ids, ids, ids.size());
            for (size_t k = 0; k < r.states.size(); ++k) {
                const StateRef& s = r.states[k];
                if (s.pos <= same && s.pos <= n - 1 && s.pos <= r.rows && s.pos > p.pos)
                    p.rec = (int) i, p.state = (int) k, p.pos = s.pos;
            }
        }
        return p;
    }

    // The record whose meta names request `id`; -1: none.
    int find_request(const std::string& id) const {
        int best = -1;
        for (size_t i = 0; i < recs_.size(); ++i)
            if (usable(recs_[i]) && recs_[i].request == id && (best < 0 || recs_[i].updated > recs_[(size_t) best].updated))
                best = (int) i;
        return best;
    }

    // The record a request whose tokens are `ids` writes to: the one that shares the most with it, cut back to where
    // they part when that is near its end (an edited last answer), else a new one (another chat, a worker that shares
    // only the system prompt: the record it parts from stays as it is).
    int attach(const std::vector<int32_t>& ids, int64_t prompt_n, const std::string& request) {
        int best = -1;
        int64_t best_same = 0;
        for (size_t i = 0; i < recs_.size(); ++i) {
            if (!usable(recs_[i])) continue;
            const int64_t same = common(recs_[i].ids, ids, ids.size());
            if (same > best_same) best = (int) i, best_same = same;
        }
        if (best >= 0) {
            Record& r = recs_[(size_t) best];
            const int64_t room = std::max<int64_t>(o_.cut_keep, r.rows / 4);
            if (best_same >= r.rows || r.rows - best_same <= room) {
                cut(r, best_same);
                r.prompt_n = prompt_n;
                r.request = request;
                return best;
            }
        }
        Record r;
        std::error_code ec;
        std::mt19937_64 g{std::random_device{}() ^ (uint64_t) unix_now()};
        for (int tries = 0; tries < 8; ++tries) {
            char name[19];
            std::snprintf(name, sizeof name, "c-%016llx", (unsigned long long) g());
            r.dir = root_ / name;
            if (fs::create_directory(r.dir, ec) && !ec) break;
            r.dir.clear();
        }
        if (r.dir.empty()) return -1;
        fs::permissions(r.dir, fs::perms::owner_all, fs::perm_options::replace, ec);
        r.binds = binds_;
        r.row_bytes = row_;
        r.state_bytes = state_;
        r.prompt_n = prompt_n;
        r.request = request;
        r.updated = unix_now();
        recs_.push_back(std::move(r));
        return (int) recs_.size() - 1;
    }

    // The record's rows, states and tokens past `at` go (the meta says so at its next write).
    static void cut(Record& r, int64_t at) {
        at = std::max<int64_t>(0, std::min<int64_t>(at, r.rows));
        r.rows = at;
        while (!r.chunks.empty() && r.chunks.back().first >= at) r.chunks.pop_back();
        r.states.erase(std::remove_if(r.states.begin(), r.states.end(), [&](const StateRef& s) { return s.pos > at; }),
                       r.states.end());
        if ((int64_t) r.ids.size() > at) r.ids.resize((size_t) at);
    }

    // The slot a new state goes to: free, or the oldest one that is not the newest and not this request's prompt state.
    static uint32_t victim(const Record& r) {
        bool used[3] = {false, false, false};
        for (const StateRef& s : r.states) used[s.slot] = true;
        for (uint32_t k = 0; k < 3; ++k)
            if (!used[k]) return k;
        size_t newest = 0;
        for (size_t k = 1; k < r.states.size(); ++k)
            if (r.states[k].pos > r.states[newest].pos) newest = k;
        size_t pick = r.states.size();
        for (size_t k = 0; k < r.states.size(); ++k) {
            if (k == newest || r.states[k].kind == kPrompt) continue;
            if (pick == r.states.size() || r.states[k].pos < r.states[pick].pos) pick = k;
        }
        if (pick == r.states.size())   // all prompt states but the newest: the oldest of them
            for (size_t k = 0; k < r.states.size(); ++k)
                if (k != newest && (pick == r.states.size() || r.states[k].pos < r.states[pick].pos)) pick = k;
        return r.states[pick].slot;
    }

    // Appends `count` rows from row `first` (one save_rows() call's bytes) to the record's rows file.  False: the disk
    // refused it; the record is not changed.
    bool append_rows(Record& r, int64_t first, int64_t count, const uint8_t* data, std::string& why) {
        const size_t n = (size_t) count * row_;
        FILE* f = open_private(r.rows_path(), "a");
        if (!f) return why = "cannot open " + r.rows_path().string(), false;
        const bool ok = std::fwrite(data, 1, n, f) == n;
        if (std::fclose(f) != 0 || !ok) {
            // the next append goes past what this one left: offsets come from file_end, which is the true size again
            std::error_code ec;
            r.file_end = fs::file_size(r.rows_path(), ec);
            return why = "cannot write " + r.rows_path().string(), false;
        }
        Chunk c;
        c.off = r.file_end;
        c.first = first;
        c.count = count;
        c.hash = hash64(data, n);
        r.file_end += n;
        r.chunks.push_back(c);
        r.rows = first + count;
        return true;
    }

    // A rows file grown past twice what the record uses (after cuts) is copied, its chunks only, to the next gen; the
    // old one goes once the meta names the new one.  False: it stays as it was.
    bool compact(Record& r, std::vector<fs::path>& remove, std::string& why) {
        const uint64_t used = r.used_bytes();
        if (r.file_end <= 2 * used + (256ull << 20)) return true;
        Record n = r;
        n.rows_gen = r.rows_gen + 1;
        n.chunks.clear();
        n.file_end = 0;
        std::error_code ec;
        fs::remove(n.rows_path(), ec);
        std::vector<uint8_t> buf;
        for (const Chunk& c : r.chunks) {
            buf.resize((size_t) c.count * row_);
            if (!read_at(r.rows_path(), c.off, buf.data(), buf.size()) || hash64(buf.data(), buf.size()) != c.hash) {
                fs::remove(n.rows_path(), ec);
                return why = "a chunk of " + r.rows_path().string() + " fails its hash", false;
            }
            const int64_t keep_rows = r.rows;
            if (!append_rows(n, c.first, c.count, buf.data(), why)) {
                fs::remove(n.rows_path(), ec);
                return false;
            }
            n.rows = keep_rows;
        }
        remove.push_back(r.rows_path());
        r = std::move(n);
        return true;
    }

    // The limits of the folder: records older than the days go first, then the least recently written until the count
    // and the size are inside them.  `keep` (the record being written) never goes; returns where it is after.
    int prune(int keep) {
        const int64_t now = unix_now();
        std::vector<size_t> order;
        for (size_t i = 0; i < recs_.size(); ++i) order.push_back(i);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return recs_[a].updated < recs_[b].updated; });
        std::vector<bool> gone(recs_.size(), false);
        uint64_t total = 0;
        size_t count = recs_.size();
        for (const Record& r : recs_) total += r.disk_bytes;
        const uint64_t cap = (uint64_t) std::max<int64_t>(o_.mib, 0) << 20;
        for (size_t i : order) {
            if ((int) i == keep) continue;
            const bool old = o_.days > 0 && now - recs_[i].updated > (int64_t) o_.days * 86400;
            if (old || (o_.keep > 0 && count > (size_t) o_.keep) || (cap > 0 && total > cap)) {
                gone[i] = true;
                --count;
                total -= std::min(total, recs_[i].disk_bytes);
            }
        }
        std::vector<Record> left;
        int kept_at = -1;
        for (size_t i = 0; i < recs_.size(); ++i) {
            if (!gone[i]) {
                if ((int) i == keep) kept_at = (int) left.size();
                left.push_back(std::move(recs_[i]));
                continue;
            }
            remove_record(recs_[i]);
        }
        recs_ = std::move(left);
        return kept_at;
    }

    // Removes a record's folder: only a c-<16 hex> folder right inside the store's own folder.
    void remove_record(const Record& r) {
        std::error_code ec;
        const std::string name = r.dir.filename().string();
        if (r.dir.parent_path() != root_ || name.size() != 18 || name.rfind("c-", 0) != 0 || fs::is_symlink(r.dir, ec)) return;
        fs::remove_all(r.dir, ec);
        if (ec) std::fprintf(stderr, "strata-poly: resume store: cannot remove %s: %s\n", r.dir.string().c_str(), ec.message().c_str());
    }

    int index_of(const Record* r) const {
        for (size_t i = 0; i < recs_.size(); ++i)
            if (&recs_[i] == r) return (int) i;
        return -1;
    }

    void drop(int i) {
        if (i < 0 || (size_t) i >= recs_.size()) return;
        remove_record(recs_[(size_t) i]);
        recs_.erase(recs_.begin() + i);
    }

    uint64_t free_bytes() const {
        std::error_code ec;
        const fs::space_info s = fs::space(root_, ec);
        return ec ? 0 : s.available;
    }

private:
    fs::path root_;
    Options o_;
    uint64_t binds_ = 0, row_ = 0, state_ = 0;
    std::vector<Record> recs_;
};

// ---- reading back and writing a checkpoint, for any engine (main.cpp's Session, the test's fake) ----
//
// E: size_t row_bytes(), state_bytes(); void reset(); save_rows(first, n, dst); load_rows(src, from, count, first, n);
//    save_state(dst); load_state(src, pos).   K (Conversations): leave(); adopt_restored(seq, prompt, state).

// A record of `st` that gets the prompt `ids` further than memory (`mem_reach`) by more than `min_gain` tokens becomes
// the conversation in the engine: its rows up to its deepest state that the prompt shares, then that state.  Returns
// the tokens read back; 0: none.  A state that fails its hash is dropped from the record; a chunk that does leaves the
// engine empty and the record goes (the prompt is then read from its start, as without a store).
template<class E, class K>
int64_t restore(Store& st, E& e, K& kept, const std::vector<int32_t>& ids, int64_t mem_reach, int64_t min_gain, FILE* log,
                uint64_t* bytes_read = nullptr) {
    const Store::Pick p = st.best(ids);
    if (p.rec < 0 || p.pos <= mem_reach + min_gain) return 0;
    Record& r = st.at((size_t) p.rec);
    const StateRef ref = r.states[(size_t) p.state];
    std::vector<uint8_t> state(e.state_bytes());
    if (!read_at(r.state_path(ref.slot), 0, state.data(), state.size()) || hash64(state.data(), state.size()) != ref.hash) {
        if (log) std::fprintf(log, "strata-poly: resume store: the state at %lld of %s fails its hash; not used\n",
                              (long long) ref.pos, r.dir.string().c_str());
        r.states.erase(r.states.begin() + p.state);
        return 0;
    }
    // from here the engine holds the record's conversation, or none (as after a RESTORE whose file is damaged)
    kept.leave();
    e.reset();
    const size_t row = e.row_bytes();
    std::vector<uint8_t> buf;
    uint64_t bytes = state.size();
    for (size_t k = 0; k < r.chunks.size(); ++k) {
        const Chunk& c = r.chunks[k];
        if (c.first >= p.pos) break;
        int64_t end = std::min<int64_t>(c.first + c.count, p.pos);
        if (k + 1 < r.chunks.size()) end = std::min<int64_t>(end, r.chunks[k + 1].first);   // later chunks hold the rest
        if (end <= c.first) continue;
        buf.resize((size_t) c.count * row);
        if (!read_at(r.rows_path(), c.off, buf.data(), buf.size()) || hash64(buf.data(), buf.size()) != c.hash) {
            if (log) std::fprintf(log, "strata-poly: resume store: a chunk of %s fails its hash; the record goes and the "
                                       "prompt is read from its start\n", r.dir.string().c_str());
            e.reset();
            kept.leave();
            st.drop(p.rec);
            return 0;
        }
        e.load_rows(buf.data(), c.first, c.count, c.first, end - c.first);
        bytes += buf.size();
    }
    e.load_state(state.data(), p.pos);
    kept.adopt_restored(std::vector<int32_t>(ids.begin(), ids.begin() + (std::ptrdiff_t) p.pos),
                        std::min<int64_t>(r.prompt_n, p.pos), state.data());
    if (bytes_read) *bytes_read = bytes;
    return p.pos;
}

// What one request's checkpoints share: the record they write, the request's id and prompt.
struct Writing {
    int rec = -1;
    std::string req;
    int64_t prompt_n = 0;
    bool full_said = false;
};

enum class Wrote { ok, skipped, stop };

// A checkpoint: the engine holds `ids`' first `pos` tokens (ids has at least one more: the token picked and not read
// yet, or the rest of a prompt).  The rows not yet in the record go to its rows file now, in pieces of `piece` bytes;
// the state and the meta go to the writer's thread.  `wait`: wait for the writer's last job (the prompt's end, the
// answer's end); without it a checkpoint is skipped while that job runs.  stop: this request writes no more.
template<class E>
Wrote checkpoint(Store& st, Writer& w, E& e, int64_t pos, const std::vector<int32_t>& ids, uint32_t kind, bool wait,
                 Writing& wr, size_t piece, FILE* log) {
    const Options& o = st.options();
    if (pos < 1 || (int64_t) ids.size() <= pos) return Wrote::skipped;
    if (!wait && w.busy()) return Wrote::skipped;
    const size_t row = e.row_bytes(), state_n = e.state_bytes();
    std::string why;
    if (wr.rec < 0) {
        wr.rec = st.attach(ids, wr.prompt_n, wr.req);
        if (wr.rec < 0) {
            if (log) std::fprintf(log, "strata-poly: resume store: cannot make a record in %s; this request writes none\n",
                                  st.root().string().c_str());
            return Wrote::stop;
        }
        wr.rec = st.prune(wr.rec);
    }
    Record& r = st.at((size_t) wr.rec);
    if (r.rows > pos) Store::cut(r, pos);
    const uint64_t need = (uint64_t) (pos - r.rows) * row + state_n + ((uint64_t) std::max<int64_t>(o.free_mib, 0) << 20);
    if (st.free_bytes() < need) {
        if (log && !wr.full_said)
            std::fprintf(log, "strata-poly: resume store: the disk of %s has no room for a checkpoint and %lld MiB free; "
                              "none is written\n", st.root().string().c_str(), (long long) o.free_mib);
        wr.full_said = true;
        return Wrote::skipped;
    }
    if (wait) w.wait_idle();   // the rows file and the slots are this thread's again
    const int64_t per = std::max<int64_t>((int64_t) (piece / std::max<size_t>(row, 1)), 1);
    std::vector<uint8_t> buf;
    for (int64_t first = r.rows; first < pos; first += per) {
        const int64_t m = std::min(per, pos - first);
        buf.resize((size_t) m * row);
        e.save_rows(first, m, buf.data());
        if (!st.append_rows(r, first, m, buf.data(), why)) {
            if (log) std::fprintf(log, "strata-poly: resume store: %s; this request writes no more\n", why.c_str());
            return Wrote::stop;
        }
    }
    r.ids = ids;
    Job j;
    j.dir = r.dir;
    j.rows = r.rows_path();
    j.fsync = o.fsync;
    const uint32_t slot = Store::victim(r);
    r.states.erase(std::remove_if(r.states.begin(), r.states.end(), [&](const StateRef& x) { return x.slot == slot; }),
                   r.states.end());
    j.state_slot = (int) slot;
    j.state = w.buffer(state_n);
    e.save_state(j.state.data());
    r.states.push_back({slot, kind, pos, hash64(j.state.data(), j.state.size())});
    if (kind == kEnd && !st.compact(r, j.remove, why) && log)
        std::fprintf(log, "strata-poly: resume store: %s; the rows file stays as it is\n", why.c_str());
    r.updated = unix_now();
    r.disk_bytes = r.file_end + 3 * (uint64_t) state_n;
    j.meta = encode_meta(r);
    if (!w.put(std::move(j), wait)) {
        r.states.pop_back();   // the writer took a job meanwhile: this state was never written, the meta must not name it
        return Wrote::skipped;
    }
    return Wrote::ok;
}

}  // namespace strata::poly::resume
