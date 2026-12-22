#pragma once
#include "vd_abi.hpp"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace w3vd {
constexpr int physical_owners=4, pool_capacity=cap*physical_owners;
static_assert(pool_capacity==278528 && pitch==17825792);
inline int mode() noexcept {
    static const int x=[] {
        const char *s=std::getenv("MUSE_W3_VD_ENDPOINT");
        return !s || !*s ? 0 : !std::strcmp(s,"A") ? 1 : !std::strcmp(s,"B") ? 2 : -1;
    }();
    return x;
}
inline bool env_yes(const char *key) noexcept {
    const char *s=std::getenv(key);
    return s && !std::strcmp(s,"1");
}
template<class T> struct Keep {
    T *&slot;
    T *before;
    Keep(T *&slot_, T *value) noexcept : slot(slot_), before(slot_) { slot=value; }
    ~Keep() { slot=before; }
    Keep(const Keep&)=delete;
    Keep& operator=(const Keep&)=delete;
};
struct Endpoint {
    Counts counts{};
    unsigned attempted=0, preplace=0, bound=0, drained=0, live=0, terminal=0;
};
struct Request {
    Endpoint ends[endpoint_count]{};
    std::uint64_t sid=0;
    bool cold=false;
};
inline void receipt(const Request& r, std::uint64_t sid) noexcept {
    for (int i=0;i<endpoint_count;++i) {
        const auto& e=r.ends[i]; const auto& c=e.counts;
        std::fprintf(stderr,
          "[r3-vd-request-v2] sid=%llu arm=%c k=%d attempted=%u preplace=%u bound=%u drained=%u live=%u terminal=%u seen=%u valid=%u old=%u tuned=%u declined=%u diag=%u packed=%llu\n",
          static_cast<unsigned long long>(sid), mode()==1?'A':'B', min_k+i*q_rows,
          e.attempted,e.preplace,e.bound,e.drained,e.live,e.terminal,c.seen,c.valid,c.old,c.tuned,
          c.declined,c.diag, static_cast<unsigned long long>(c.packed));
    }
}
struct Pulse {
    Request *total=nullptr;
    std::uint64_t sid=0;
    const std::atomic<bool> *cancel_flag=nullptr, *open_flag=nullptr;
    int q=0, start=0;
    bool cancelled() const noexcept {
        return !open_flag || !cancel_flag ||
            !open_flag->load(std::memory_order_acquire) ||
            cancel_flag->load(std::memory_order_acquire);
    }
};
struct Startup { bool proved=false; };
struct Frame {
    Pulse *pulse=nullptr;
    const void *body=nullptr;
    Endpoint *stats=nullptr;
    int logical_end=0;
    bool live=false, placed=false, allowed=false;
    bool global_group=false, physical_writes=false, owner_rows=false;
};
inline thread_local Startup *startup=nullptr;
inline thread_local Pulse *outer=nullptr;
inline thread_local Frame *frame=nullptr;
}
