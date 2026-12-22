#pragma once
#include <cstdint>
namespace mt {
struct Pair { float x; int32_t id; };
static_assert(sizeof(Pair)==8);
constexpr int lanes=128, blocks=128;
#ifdef __HIPCC__
__host__ __device__
#endif
inline bool better(Pair a, Pair b) {
  // -1 is empty, NaN poisons a whole verify (CPU heap has no NaN ordering).
  if (a.id<0 || b.id<0) return a.id>b.id;
  if (a.x!=a.x || b.x!=b.x) return b.x==b.x;
  return a.x>b.x || (a.x==b.x && a.id<b.id);
}
}
