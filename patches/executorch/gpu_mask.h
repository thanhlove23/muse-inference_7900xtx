#pragma once
#include <stdint.h>

namespace muse_mask {
// Fixed 12-byte wire layout, including the high 32 sequence bits.
struct Cell {
  int32_t pos;
  uint32_t lo, hi;
};
static_assert(sizeof(Cell) == 12);

struct Target {
  void* data;
  int first, keys, window, ring_rows;
};
using Fill = int (*)(int, const Cell*, int, int, const Target*, int);

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint16_t bias(const Cell* cells, int used, int query, int slot, int window, int ring_rows) {
  const Cell q = cells[used + query];
  if (ring_rows) {
    // Single writer: age in the full physical ring, not the cropped view.
    int age = q.pos % ring_rows - slot;
    if (age < 0) age += ring_rows;
    return age <= q.pos && age < window ? 0 : 0xfc00;
  }
  if (slot >= used) return 0xfc00;
  const Cell k = cells[slot];
  return k.pos >= 0 && ((k.lo & q.lo) | (k.hi & q.hi)) &&
          k.pos <= q.pos && (window <= 0 || q.pos - k.pos < window)
      ? 0 : 0xfc00;
}
} // namespace muse_mask
