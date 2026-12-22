// Only the serial, dense 510 G2 route calls this, before any device submission.
__attribute__((visibility("hidden")))
bool vd510_allow(ggml_cuda_pool &pool, int64_t k, size_t packed, size_t meta, size_t flags) {
    const auto query_free = []() -> size_t {
        size_t available = 0, total = 0;
        return hipMemGetInfo(&available, &total) == hipSuccess ? available : 0;
    };
    auto *legacy = dynamic_cast<ggml_cuda_pool_leg *>(&pool);
    if (!legacy) return query_free() >= vd510::minimum_free;
    return legacy->vd510_gate.allow(k, vd510::Gate::Clock::now(), [&] {
        return vd510::fits(legacy->buffer_pool, packed, meta, flags);
    }, query_free);
}
