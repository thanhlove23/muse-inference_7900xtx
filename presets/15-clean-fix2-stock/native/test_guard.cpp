#include "mem_guard.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <limits>

struct ggml_cuda_pool { virtual ~ggml_cuda_pool() = default; };
struct Buffer { bool ptr; size_t size; };
struct ggml_cuda_pool_leg : ggml_cuda_pool {
    vd510::Gate vd510_gate;
    std::array<Buffer, 4> buffer_pool{};
};
int queries = 0;
size_t free_bytes = vd510::reuse_free;
constexpr int hipSuccess = 0;
bool failed = false;
int hipMemGetInfo(size_t *available, size_t *) {
    ++queries;
    *available = free_bytes;
    return failed ? 1 : hipSuccess;
}
#include "pool_guard.inc"

// Independent reference for the legacy best-fit allocation order.
bool can_allocate(std::array<Buffer,4> pool, size_t packed, size_t meta, size_t flags) {
    for (auto size : {meta, flags, packed}) {
        if (!size) continue;
        Buffer *best = nullptr;
        for (auto &b : pool)
            if (b.ptr && b.size >= size && (!best || b.size < best->size)) best = &b;
        if (!best) return false;
        best->ptr = false;
    }
    return true;
}

int main() {
    ggml_cuda_pool_leg pool;
    int count = 0;
    for (int code = 0; code < 6561; ++code) {
        int x = code;
        for (auto &b : pool.buffer_pool) {
            size_t value = x % 9;
            x /= 9;
            b = {value != 8, value};
        }
        for (size_t meta=0; meta<=7; ++meta)
            for (size_t flags=1; flags<=7; ++flags) {
                assert(vd510::fits(pool.buffer_pool,7,meta,flags) ==
                       can_allocate(pool.buffer_pool,7,meta,flags));
                ++count;
            }
    }

    constexpr size_t packed=32*vd510::mib, meta=240*64*66*8;
    pool.buffer_pool = {{{true,packed},{true,meta},{true,65536},{false,0}}};
    auto run = [&](int k) {return vd510_allow(pool,k,packed,meta,k);};
    int calls = 0;
    for(int end=510*32; end<=65536; end+=510)
        for(int layer=0; layer<12; ++layer) {
            assert(run((end+255)/256*256));
            ++calls;
        }
    assert(queries == 97 && calls == 1164);
    printf("best-fit cases %d, simulated calls %d, queries %d\n",count,calls,queries);
    assert(run(65280) && queries == 98);
    assert(run(65024) && queries == 99);
    pool.buffer_pool[0].ptr = false;
    free_bytes = vd510::minimum_free - 1;
    assert(!run(65024) && queries == 100);
    pool.buffer_pool[0].ptr = true;
    free_bytes = vd510::minimum_free;
    assert(run(65024) && queries == 101);
    assert(run(65024) && queries == 102);
    failed = true;
    free_bytes = vd510::reuse_free;
    assert(!run(65024) && queries == 103);
    failed = false;
    ggml_cuda_pool debug;
    assert(vd510_allow(debug,65024,packed,meta,65024) && queries == 104);
    assert(vd510_allow(debug,65024,packed,meta,65024) && queries == 105);

    vd510::Gate gate;
    int samples = 0;
    auto check = [&](int ms) {
        auto now=vd510::Gate::Clock::time_point{} + std::chrono::milliseconds(ms);
        return gate.allow(16384,now,[]{return true;},[&]{++samples;return free_bytes;});
    };
    assert(check(0) && check(499) && samples==1);
    assert(check(500) && samples==2);
    puts("thresholds, expiry, error and fallback PASS");
}
