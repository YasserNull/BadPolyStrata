// live_env.hpp - switches read from the environment that the ENV command of --serve can change between requests.
//
// A switch read once (static const x = [] { getenv(...) }()) keeps its first value for the run.  POLY_LIVE(T, f)
// keeps it too, until the ENV command (main.cpp) sets the variable and calls poly_live::changed(): the next read
// runs f again.  ENV comes between requests, with no answer being written, so no kernel or CPU thread reads a switch
// while it changes.  The recorded launches (CUDA graphs) hold the kernels a switch chose, so ENV also drops them.
#pragma once

#include <atomic>

namespace poly_live {

inline std::atomic<unsigned> gen{1};

inline void changed() { gen.fetch_add(1, std::memory_order_acq_rel); }

template <class T, class F>
T read(std::atomic<unsigned>& seen, std::atomic<T>& value, F&& f) {
    const unsigned g = gen.load(std::memory_order_acquire);
    if (seen.load(std::memory_order_acquire) != g) {
        value.store(f(), std::memory_order_relaxed);
        seen.store(g, std::memory_order_release);
    }
    return value.load(std::memory_order_relaxed);
}

}  // namespace poly_live

// T: bool, an integer or a floating type; F: a lambda with no captures that reads the environment.
#define POLY_LIVE(T, ...)                                       \
    ([]() -> T {                                                \
        static std::atomic<unsigned> poly_live_seen_{0};        \
        static std::atomic<T> poly_live_value_{};               \
        return poly_live::read<T>(poly_live_seen_, poly_live_value_, __VA_ARGS__); \
    }())
