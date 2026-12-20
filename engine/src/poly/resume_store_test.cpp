// src/poly/resume_store_test.cpp - the resume store (resume_store.hpp) without a model: the meta's round trip and its
// refusals, a record's rows appended and read back by chunk, where a request attaches (cut back near the end, a new
// record far from it), the state slots a write may overwrite, the writer's files, compaction after cuts, the folder's
// limits, and the deepest state a prompt can go on from.
//
//   g++ -std=c++20 -pthread src/poly/resume_store_test.cpp -o resume_store_test && ./resume_store_test
#include "resume_store.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace rs = strata::poly::resume;
namespace fs = std::filesystem;

namespace {

int checks = 0;
void check(bool ok, const char* what, long long got = 0) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (%lld)\n", what, got);
        std::exit(1);
    }
}

constexpr uint64_t kRow = 16, kState = 64, kBinds = 0xABCDEF;

std::vector<int32_t> seq(int n, int from = 0) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(from + i);
    return v;
}

// rows whose bytes say which row they are, laid out as one call's
std::vector<uint8_t> rows(int64_t first, int64_t count) {
    std::vector<uint8_t> b((size_t) (count * (int64_t) kRow));
    for (int64_t i = 0; i < count; ++i)
        for (uint64_t k = 0; k < kRow; ++k) b[(size_t) (i * (int64_t) kRow) + k] = (uint8_t) ((first + i) * 7 + k);
    return b;
}

fs::path fresh(const char* name) {
    const fs::path p = fs::temp_directory_path() / ("resume_store_test-" + std::to_string(::getpid()) + "-" + name);
    std::error_code ec;
    fs::remove_all(p, ec);
    return p;
}

void meta_round_trip() {
    rs::Record r;
    r.binds = kBinds;
    r.row_bytes = kRow;
    r.state_bytes = kState;
    r.prompt_n = 5;
    r.rows = 8;
    r.updated = 1234;
    r.rows_gen = 2;
    r.request = "req-1";
    r.ids = seq(10);
    r.chunks = {{0, 0, 6, 11}, {96, 6, 2, 22}};
    r.states = {{0, rs::kPrompt, 5, 33}, {1, rs::kReply, 8, 44}};
    const std::string b = rs::encode_meta(r);
    rs::Record back;
    std::string why;
    check(rs::decode_meta(b, back, why), "a meta reads back");
    check(back.ids == r.ids && back.request == "req-1" && back.rows == 8 && back.rows_gen == 2, "with its fields");
    check(back.chunks.size() == 2 && back.chunks[1].off == 96 && back.states[1].pos == 8, "its chunks and states");
    std::string bad = b;
    bad[20] ^= 1;
    check(!rs::decode_meta(bad, back, why), "a flipped byte fails the hash");
    check(!rs::decode_meta(b.substr(0, b.size() - 3), back, why), "a cut meta is refused");
    rs::Record wrong = r;
    wrong.states[1].pos = 10;   // not below the tokens
    check(!rs::decode_meta(rs::encode_meta(wrong), back, why), "a state past the tokens is refused");
    wrong = r;
    wrong.chunks[1].first = 7;   // a gap at row 6
    check(!rs::decode_meta(rs::encode_meta(wrong), back, why), "a gap between chunks is refused");
}

void append_and_read() {
    const fs::path root = fresh("rows");
    rs::Options o;
    rs::Store st(root, o, kBinds, kRow, kState);
    std::string why;
    check(st.open(why), "the folder opens");
    const auto ids = seq(40);
    const int i = st.attach(ids, 30, "a");
    check(i == 0, "a first request makes a record");
    rs::Record& r = st.at((size_t) i);
    const auto a = rows(0, 30), b = rows(30, 5);
    check(st.append_rows(r, 0, 30, a.data(), why), "rows append");
    check(st.append_rows(r, 30, 5, b.data(), why), "more rows append");
    check(r.rows == 35 && r.chunks.size() == 2 && r.file_end == 35 * kRow, "the record counts them", r.rows);
    std::vector<uint8_t> got(5 * kRow);
    check(rs::read_at(r.rows_path(), r.chunks[1].off, got.data(), got.size()) && got == b, "a chunk reads back");
    check(rs::hash64(got.data(), got.size()) == r.chunks[1].hash, "with its hash");
    fs::remove_all(root);
}

void attach_cut_or_new() {
    const fs::path root = fresh("attach");
    rs::Options o;
    o.cut_keep = 10;
    rs::Store st(root, o, kBinds, kRow, kState);
    std::string why;
    check(st.open(why), "the folder opens");
    auto ids = seq(100);
    const int i = st.attach(ids, 90, "a");
    rs::Record& r = st.at((size_t) i);
    const auto a = rows(0, 60), b = rows(60, 30);
    st.append_rows(r, 0, 60, a.data(), why);
    st.append_rows(r, 60, 30, b.data(), why);
    r.ids = ids;
    r.states = {{0, rs::kPrompt, 60, 1}, {1, rs::kReply, 85, 2}};
    // the next turn edits the end of the answer: it parts at 82, within cut_keep of the 90 rows
    auto next = ids;
    next[82] = 999;
    const int j = st.attach(next, 120, "b");
    check(j == i, "a request that parts near the end keeps the record");
    check(st.at((size_t) j).rows == 82 && st.at((size_t) j).ids.size() == 82, "cut back to where they part", st.at((size_t) j).rows);
    check(st.at((size_t) j).states.size() == 1 && st.at((size_t) j).states[0].pos == 60, "the later state goes");
    check(st.at((size_t) j).chunks.size() == 2, "the chunk across the cut stays");
    // a worker that shares only the first 20 tokens: a record of its own
    auto worker = seq(20);
    for (int k = 0; k < 50; ++k) worker.push_back(5000 + k);
    const int w = st.attach(worker, 70, "w");
    check(w != i && w >= 0 && st.size() == 2, "a request that parts far back makes a new record");
    check(st.at((size_t) i).rows == 82, "and leaves the other as it was");
    fs::remove_all(root);
}

void victims() {
    rs::Record r;
    check(rs::Store::victim(r) == 0, "a free slot first");
    r.states = {{0, rs::kPrompt, 10, 0}, {1, rs::kReply, 20, 0}};
    check(rs::Store::victim(r) == 2, "then the free one");
    r.states.push_back({2, rs::kReply, 30, 0});
    check(rs::Store::victim(r) == 1, "never the newest nor the prompt state");
    r.states = {{0, rs::kPrompt, 10, 0}, {1, rs::kPrompt, 20, 0}, {2, rs::kReply, 30, 0}};
    check(rs::Store::victim(r) == 0, "of prompt states, the oldest");
}

void writer_and_reopen() {
    const fs::path root = fresh("writer");
    rs::Options o;
    o.fsync = true;
    {
        rs::Store st(root, o, kBinds, kRow, kState);
        std::string why;
        check(st.open(why), "the folder opens");
        const auto ids = seq(12);
        const int i = st.attach(ids, 8, "req-7");
        rs::Record& r = st.at((size_t) i);
        const auto a = rows(0, 10);
        st.append_rows(r, 0, 10, a.data(), why);
        r.ids = ids;
        rs::Writer wr;
        rs::Job j;
        j.dir = r.dir;
        j.rows = r.rows_path();
        j.state_slot = (int) rs::Store::victim(r);
        j.state = wr.buffer(kState);
        for (size_t k = 0; k < kState; ++k) j.state[k] = (uint8_t) k;
        r.states.push_back({(uint32_t) j.state_slot, rs::kReply, 10, rs::hash64(j.state.data(), j.state.size())});
        r.updated = rs::unix_now();
        j.meta = rs::encode_meta(r);
        check(wr.put(std::move(j), true), "the writer takes a job");
        wr.wait_idle();
        check(wr.failures() == 0, "and writes it");
        check(fs::exists(r.dir / "meta") && !fs::exists(r.dir / "meta.tmp"), "the meta is in place");
    }
    rs::Store again(root, o, kBinds, kRow, kState);
    std::string why;
    check(again.open(why) && again.size() == 1, "a new process finds the record");
    check(again.usable(again.at(0)) && again.at(0).rows == 10 && again.at(0).request == "req-7", "whole");
    check(again.find_request("req-7") == 0 && again.find_request("nope") < 0, "by its request id");
    rs::Store other(root, o, kBinds + 1, kRow, kState);
    check(other.open(why) && !other.usable(other.at(0)), "another model's engine does not use it");
    // the deepest state a prompt can go on from
    auto prompt = seq(12);
    prompt.push_back(77);
    rs::Store::Pick p = again.best(prompt);
    check(p.rec == 0 && p.pos == 10, "the state at 10 for a prompt that goes on", p.pos);
    auto short_prompt = seq(10);
    p = again.best(short_prompt);
    check(p.rec < 0, "not for a prompt with no token left to read after it");
    auto parted = seq(12);
    parted[5] = 900;
    check(again.best(parted).rec < 0, "nor for one that parts before it");
    fs::remove_all(root);
}

void compaction() {
    const fs::path root = fresh("compact");
    rs::Options o;
    rs::Store st(root, o, kBinds, 1 << 20, kState);   // 1 MiB rows, so a few cuts pass the 256 MiB slack
    std::string why;
    check(st.open(why), "the folder opens");
    std::vector<int32_t> ids = seq(400);
    const int i = st.attach(ids, 300, "c");
    rs::Record& r = st.at((size_t) i);
    std::vector<uint8_t> big((size_t) 100 << 20, 1);
    for (int round = 0; round < 4; ++round) {   // write 100 rows, cut back to 10, again: the file grows, the record not
        rs::Store::cut(r, 10);
        if (r.rows < 10) st.append_rows(r, 0, 10, big.data(), why);
        st.append_rows(r, 10, 90, big.data(), why);
    }
    rs::Store::cut(r, 10);
    check(r.file_end > 2 * r.used_bytes() + (256ull << 20), "the file outgrew its chunks", (long long) (r.file_end >> 20));
    std::vector<fs::path> remove;
    const fs::path old = r.rows_path();
    check(st.compact(r, remove, why), "compaction copies the chunks");
    check(r.rows_gen == 1 && r.file_end == r.used_bytes() && remove.size() == 1 && remove[0] == old, "to the next gen");
    std::vector<uint8_t> got(10u << 20);
    check(rs::read_at(r.rows_path(), r.chunks[0].off, got.data(), got.size()) && rs::hash64(got.data(), got.size()) == r.chunks[0].hash,
          "and the chunk reads back with its hash");
    fs::remove_all(root);
}

void limits() {
    const fs::path root = fresh("limits");
    rs::Options o;
    o.keep = 2;
    o.days = 7;
    rs::Store st(root, o, kBinds, kRow, kState);
    std::string why;
    check(st.open(why), "the folder opens");
    for (int k = 0; k < 4; ++k) {
        const int i = st.attach(seq(20, 1000 * k), 10, "r" + std::to_string(k));
        st.at((size_t) i).updated = rs::unix_now() - 100 + k;
    }
    st.at(0).updated = rs::unix_now() - 8 * 86400;   // past the days
    std::vector<fs::path> dirs;
    for (size_t k = 0; k < st.size(); ++k) dirs.push_back(st.at(k).dir);
    const int at = st.prune(1);   // the one being written stays
    check(st.size() == 2, "the count comes down to keep", (long long) st.size());
    check(at == 0 && st.at(0).dir == dirs[1], "and prune says where it is now", at);
    check(!fs::exists(dirs[0]), "the old one went");
    check(fs::exists(dirs[1]), "the one being written stayed although it is older");
    check(fs::exists(dirs[3]) && !fs::exists(dirs[2]), "then the least recently written went");
    // a folder that is not a record is never removed
    fs::create_directories(root / "keepme");
    rs::Record fake;
    fake.dir = root / "keepme";
    st.remove_record(fake);
    check(fs::exists(root / "keepme"), "a folder not named c-<16 hex> stays");
    rs::Store rel(fs::path("relative/dir"), o, kBinds, kRow, kState);
    check(!rel.open(why), "a relative folder is refused");
    fs::remove_all(root);
}

}  // namespace

int main() {
    meta_round_trip();
    append_and_read();
    attach_cut_or_new();
    victims();
    writer_and_reopen();
    compaction();
    limits();
    std::printf("resume_store_test: %d checks passed\n", checks);
    return 0;
}
