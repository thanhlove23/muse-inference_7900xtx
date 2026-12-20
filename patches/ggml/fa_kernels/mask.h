#pragma once
#ifdef __HIPCC__
#define FA_HD __host__ __device__
#else
#define FA_HD
#endif
FA_HD static inline bool fa_visible(unsigned short bits) { return bits != 0xfc00u; }
FA_HD static inline int fa_extent(int start, int width, int size) {
    return start >= size ? 0 : size-start < width ? size-start : width;
}
#undef FA_HD
