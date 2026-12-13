// cjd_store_test: CjdStore proposals, bounds, file round trip and rejection of bad files.
#include "cjd_store.hpp"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
using strata::poly::CjdStore;
static int fails = 0;
static void check(bool ok, const char* what) { if (!ok) { std::printf("FAIL %s\n", what); ++fails; } }
int main() {
    const std::string path = "cjd_store_test.bin";
    std::remove(path.c_str());
    CjdStore s(5, 1000);
    const std::vector<int32_t> a = {10, 11, 12, 13, 14, 15, 16, 17, 18};
    s.add(a.data(), a.size());
    int32_t out[8]; int m = 0;
    const std::vector<int32_t> c5 = {99, 10, 11, 12, 13, 14};
    check(s.propose(c5.data(), c5.size(), 3, out, m) == 3 && out[0] == 15 && out[2] == 17 && m == 5, "5-token match proposes");
    const std::vector<int32_t> c4 = {99, 98, 11, 12, 13, 14};
    check(s.propose(c4.data(), c4.size(), 3, out, m) == 0 && m == 0, "4-token match proposes nothing");
    check(s.propose(c5.data(), c5.size(), 8, out, m) == 4, "proposal stops at the request's end");
    const std::vector<int32_t> b = {20, 21, 22, 23, 24, 25, 26};
    s.add(b.data(), b.size());
    const std::vector<int32_t> cx = {16, 17, 18, 20, 21, 22};   // spans the separator: no match
    check(s.propose(cx.data(), cx.size(), 3, out, m) == 0, "no match across requests");
    check(s.save(path, 500), "save");
    CjdStore l(5, 1000); std::string why;
    check(l.load(path, 500, why) && l.size() == s.size(), "load round trip");
    check(l.propose(c5.data(), c5.size(), 3, out, m) == 3 && out[0] == 15, "loaded store proposes");
    CjdStore v(5, 1000); why.clear();
    check(!v.load(path, 501, why) && v.size() == 0, "other vocabulary rejected");
    {   // flip a token byte: checksum
        std::FILE* f = std::fopen(path.c_str(), "r+b"); std::fseek(f, 40, SEEK_SET); std::fputc(0x7f, f); std::fclose(f);
        CjdStore x(5, 1000); why.clear();
        check(!x.load(path, 500, why) && x.size() == 0, "corrupt file rejected");
    }
    {   // truncated
        check(s.save(path, 500), "save again");
        std::FILE* f = std::fopen(path.c_str(), "rb"); std::vector<char> buf(4096); size_t n = std::fread(buf.data(), 1, buf.size(), f); std::fclose(f);
        f = std::fopen(path.c_str(), "wb"); std::fwrite(buf.data(), 1, n - 8, f); std::fclose(f);
        CjdStore x(5, 1000); why.clear();
        check(!x.load(path, 500, why), "truncated file rejected");
    }
    CjdStore missing(5, 1000); why.clear();
    check(missing.load("no_such_cjd_file.bin", 500, why) && missing.size() == 0, "missing file is empty, not an error");
    CjdStore small(5, 40);   // bounded: oldest half dropped
    for (int r = 0; r < 20; ++r) { std::vector<int32_t> t(9); for (int i = 0; i < 9; ++i) t[i] = r * 10 + i; small.add(t.data(), t.size()); }
    check(small.size() <= 40, "store stays within its limit");
    const std::vector<int32_t> last = {190, 191, 192, 193, 194};
    check(small.propose(last.data(), last.size(), 2, out, m) == 2 && out[0] == 195, "newest request still proposes");
    std::remove(path.c_str());
    std::printf(fails ? "cjd_store_test: %d failed\n" : "cjd_store_test: all passed\n", fails);
    return fails ? 1 : 0;
}
