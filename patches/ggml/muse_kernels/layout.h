#pragma once
#include <stdint.h>
#ifdef __HIPCC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif
struct alignas(16) Block {
    _Float16 d, dm;
    uint8_t s[12], q[128];
    HD int scale(int g) const {
        return g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    }
    HD int minimum(int g) const {
        return g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    }
};
static_assert(sizeof(Block)==144);
HD int token(int lane,int i) { return 2*i+lane/16; }
HD int chunk16(int t) { return 2*(t/4)+(t&1); }
HD int local_k(bool general,int l,int j){
    return general?32*l+j:64*(l/2)+16*(l%2)+32*(j/16)+j%16;
}
HD unsigned pair_bits(unsigned x,int i) {
    unsigned z=x>>(16*(i&1));
    return 0x64006400u|(z&15)|((z&0xf00)<<8);
}
// 8 uint4 per row, bank quad = col xor low three row bits.
HD int slot(int row,int col){return row*8+(col^(row&7));}
HD int base_row(int wg,int wave,int tiles){return (4*wg+wave)*tiles*16;}
