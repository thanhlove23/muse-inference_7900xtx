#pragma once
#include <cstdint>
static constexpr bool muse_pair_shape(int64_t k, int64_t n, int64_t m, int j, int threads) {
    return (m == 510 || m == 2048) && j == 128 && threads == 128 &&
        ((k == 6656 && n == 19968) || (k == 19968 && n == 6656));
}
static_assert(muse_pair_shape(6656,19968,510,128,128) && muse_pair_shape(19968,6656,510,128,128));
static_assert(muse_pair_shape(6656,19968,2048,128,128));
static_assert(!muse_pair_shape(6656,19968,8,128,128) && !muse_pair_shape(6656,19968,509,128,128));
static_assert(!muse_pair_shape(6656,4096,510,128,128) && !muse_pair_shape(6656,19968,510,64,128));
