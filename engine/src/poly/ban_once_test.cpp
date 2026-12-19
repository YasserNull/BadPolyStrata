// ban_once: the parser of the GEN key and the copy of the logits the first token is picked from (no model, no GPU)
#include "ban_once.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

int main() {
    using namespace strata::poly;
    auto check = [](bool ok, const char* what) {
        if (!ok) {
            std::fprintf(stderr, "ban_once_test: %s\n", what);
            std::exit(1);
        }
    };
    int32_t id = 7;
    check(parse_ban_once("42", id) && id == 42, "42 reads as 42");
    check(parse_ban_once("0", id) && id == 0, "0 is a token");
    for (const char* bad : {"", "-1", "x", "4x", "1,2", "99999999999"}) {
        check(!parse_ban_once(bad, id) && id == -1, "a bad value is refused and leaves -1");
    }
    const std::vector<float> logits{0.5f, 3.0f, 1.0f};
    std::vector<float> buf;
    check(ban_once_logits(logits.data(), 3, -1, buf) == logits.data(), "-1 leaves the logits");
    check(ban_once_logits(logits.data(), 3, 3, buf) == logits.data(), "outside the vocabulary leaves the logits");
    const float* b = ban_once_logits(logits.data(), 3, 1, buf);
    check(b == buf.data() && std::isinf(b[1]) && b[1] < 0 && b[0] == 0.5f && b[2] == 1.0f, "the top token is banned");
    check(logits[1] == 3.0f, "the engine's own logits are not changed");
    int top = 0;
    for (int i = 1; i < 3; ++i) if (b[i] > b[top]) top = i;
    check(top == 2, "the greedy pick is the second likeliest");
    const std::vector<float> one{1.0f};
    check(ban_once_logits(one.data(), 1, 0, buf) == one.data(), "a one-token vocabulary is left as it is");
    std::puts("ban_once_test: passed");
}
