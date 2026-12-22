#pragma once
#include <cstddef>
#include <cstdint>

namespace w3_vfrag_scope {
constexpr std::int64_t q_width=510, min_k=16384, max_k=65536, scan_align=256;
constexpr std::size_t row_bytes=256;
constexpr int head_dim=128, group_q=32, group_heads=2, k_tile=64, threads=128,
              wave_size=32, dyn_lds=22016, max_cta=240, logical_tiles=256;
constexpr bool physical_shape(std::int64_t q, std::int64_t k) {
    return q==q_width && k>=min_k && k<=max_k && !(k%scan_align);
}
constexpr bool native_config(int device_wave,int device_threads,int nbatch_kv,
                             int nbatch_k2,int nbatch_v2,int combine,int nstages,
                             bool q_in_registers, bool swizzled) {
    return device_wave==wave_size && device_threads==threads && nbatch_kv==k_tile &&
           nbatch_k2==64 && nbatch_v2==64 && combine==64 &&
           nstages==0 && q_in_registers && !swizzled;
}
}
