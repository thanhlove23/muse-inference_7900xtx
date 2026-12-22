#pragma once
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace vd510 {
constexpr size_t mib = 1u << 20;
constexpr size_t minimum_free = 2048 * mib;
constexpr size_t reuse_free = minimum_free + 512 * mib;

// The serial best-fit allocator takes the smallest sufficient buffer each time.
// Count distinct idle buffers, assigning each to the largest outstanding need.
template<class Buffers>
bool fits(const Buffers &buffers, size_t packed, size_t meta, size_t flags) {
    if (meta > packed || flags > packed) return false;
    if (meta < flags) {
        const size_t tmp = meta;
        meta = flags;
        flags = tmp;
    }
    for (const auto &b : buffers) {
        if (!b.ptr) continue;
        if (packed && b.size >= packed) packed = 0;
        else if (meta && b.size >= meta) meta = 0;
        else if (flags && b.size >= flags) flags = 0;
        if (!(packed | meta | flags)) return true;
    }
    return false;
}

// State belongs to one device/stream pool, never a process-wide free-byte cache.
struct Gate {
    using Clock = std::chrono::steady_clock;
    int64_t last_k = 0;
    unsigned remaining = 0;
    Clock::time_point deadline{};

    template<class Fits, class Query>
    bool allow(int64_t k, Clock::time_point now, Fits fits_pool, Query query_free) {
        if (remaining && last_k == k && now < deadline && fits_pool()) {
            --remaining;
            return true;
        }
        remaining = 0;
        const size_t bytes = query_free();
        if (bytes >= reuse_free) {
            last_k = k;
            remaining = 11; // At most 12 eligible layers per sample.
            deadline = now + std::chrono::milliseconds(500);
        }
        return bytes >= minimum_free;
    }
};
}
