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

namespace muse_mask {
// Separate ABI. Query Cell.pos holds logical RoPE position, never the KV slot.
constexpr int tree_limit = 32;
struct TreeTarget {
  Target target;
  int low, high;
  int slots[tree_limit];
  uint32_t ancestors[tree_limit]; // includes self, filtered by logical window
};
using TreeFill = int (*)(int, const Cell*, int, int, const TreeTarget*, int);

#ifdef __HIPCC__
__host__ __device__
#endif
inline uint16_t tree_bias(const Cell* cells, int used, int queries, int row,
                          int slot, const TreeTarget& tree) {
  if (slot >= tree.low && slot <= tree.high) {
    for (int j = queries - 1; j >= 0; --j) {
      if (tree.slots[j] == slot)
        return (tree.ancestors[row] & (1u << j)) ? 0 : 0xfc00;
    }
  }
  return bias(cells, used, row, slot, tree.target.window, tree.target.ring_rows);
}
} // namespace muse_mask

namespace muse_mask {
template<class Frame>
inline bool describe_tree(TreeTarget& tree, const Frame& frame, Cell* queries,
                          const int32_t* slots, int n) {
  if (n < 1 || n > tree_limit) return false;
  tree.low = tree.high = slots[0];
  for (int i = 0; i < n; ++i) {
    int slot = slots[i];
    if (slot < tree.target.first || slot - tree.target.first >= tree.target.keys)
      return false;
    tree.slots[i] = slot;
    if (slot < tree.low) tree.low = slot;
    if (slot > tree.high) tree.high = slot;
    queries[i].pos = frame.rope.at(i);
    tree.ancestors[i] = 0;
    for (int j = 0; j <= i; ++j)
      if (frame.visible(i, j, tree.target.window)) tree.ancestors[i] |= 1u << j;
  }
  return true;
}
} // namespace muse_mask
