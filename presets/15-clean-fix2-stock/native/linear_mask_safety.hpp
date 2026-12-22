#pragma once
#include <cstddef>
#include <executorch/extension/llm/cache/gpu_mask.h>

namespace muse_mask {
// Only muse_mask_fill_linear_v3 can emit this non-HIP status. No work was submitted.
inline constexpr int linear_clean_refusal = -1;

inline void write_linear_mask(const Cell* cells, int used, int queries,
                              const Target& t, uint16_t* out) noexcept {
  for (int i = 0; i < queries; ++i)
    for (int j = 0; j < t.keys; ++j)
      out[std::size_t(i) * t.keys + j] = bias(cells, used, i, t.first + j, t.window, t.ring_rows);
}
} // namespace muse_mask
