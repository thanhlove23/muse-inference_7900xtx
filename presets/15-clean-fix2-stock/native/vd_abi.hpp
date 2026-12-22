#pragma once
#include <cstddef>
#include <cstdint>

struct ggml_backend;
struct ggml_backend_buffer;
struct ggml_tensor;

namespace w3vd {
constexpr std::uint32_t abi_version=2;
constexpr std::size_t slab_bytes=32u<<20, reserve_bytes=1536ull<<20;
constexpr int cap=69'632, q_rows=1024, layers=52, global=13;
constexpr std::size_t pitch=std::size_t(cap)*256u;
inline constexpr int min_k=16384,max_k=65536;
inline constexpr int endpoint_count=(max_k-min_k)/q_rows+1;
constexpr int endpoint(std::int64_t k) noexcept {
    return k>=min_k && k<=max_k && k%q_rows==0 ? int((k-min_k)/q_rows) : -1;
}
constexpr bool frame_shape(std::int64_t k,bool live) noexcept {
    return endpoint(k)>=0 && live==(k==max_k);
}
constexpr int layer_at(int i) noexcept { return 3+4*i; }
constexpr bool expected_fa(int layer,bool live) noexcept { return live || layer!=layers-1; }
static_assert(layer_at(global-1)==layers-1 && 512u*max_k==slab_bytes);
struct Counts {
    std::uint32_t seen=0, valid=0, old=0, tuned=0, declined=0, diag=0;
    std::uint64_t packed=0;
};
struct Roots {
    const ggml_tensor *k=nullptr, *v=nullptr;
    int layer=-1;
    const ggml_tensor *op=nullptr;
};
struct Binding {
    std::uint32_t version=abi_version, size=sizeof(Binding);
    ggml_backend *backend=nullptr;
    ggml_backend_buffer *slab=nullptr;
    const void *body=nullptr, *request=nullptr, *graph=nullptr, *storage=nullptr;
    const std::uint64_t *storage_epoch=nullptr;
    std::uint64_t storage_stamp=0, sid=0;
    const ggml_tensor *mask=nullptr;
    Roots roots[global]{};
    const char *diagnostic_dir=nullptr;
    void *cancel={};
    bool (*cancelled)(void*) noexcept=nullptr;
    int k=0, mode=0;
    bool live=false, force_fallback=false;
};
struct Api {
    std::uint32_t version, size, binding_size, counts_size;
    // All statuses 0 are pre-submit refusal; end(false) must drain or abort.
    bool (*inspect)(ggml_backend*) noexcept;
    bool (*begin)(const Binding*) noexcept;
    Counts (*end)(const Binding*, bool completed) noexcept;
};
using GetApi = const Api* (*)() noexcept;
}
