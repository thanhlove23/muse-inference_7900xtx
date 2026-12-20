#pragma once
#include <cstdint>
#ifdef __HIPCC__
__host__ __device__
#endif
inline bool nonuniform_scales(const uint8_t *s) {
    unsigned a=s[0]&63, b=s[4]&63, x,y,z;
    __builtin_memcpy(&x,s,4);
    __builtin_memcpy(&y,s+4,4);
    __builtin_memcpy(&z,s+8,4);
    constexpr unsigned rep=0x01010101;
    return (x!=rep*(a|((a&48)<<2)) || y!=rep*(b|((b&48)<<2)) ||
        z!=rep*((a&15)|((b&15)<<4)));
}
