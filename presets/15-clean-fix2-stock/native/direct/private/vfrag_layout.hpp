#pragma once
#ifdef __HIPCC__
#define W3_VFRAG_HD __host__ __device__
#else
#define W3_VFRAG_HD
#endif
// [KV 16-token tile][feature 32-wide tile][KV quartet][feature parity][lane][word]
W3_VFRAG_HD constexpr int w3_vfrag_lds(int pair, int feat_pair, int parity) {
    return (((pair/8*4 + feat_pair/16)*2 + (pair%8)/4)*2 + parity)*64
         + (feat_pair%16)*4 + pair%4;
}
#undef W3_VFRAG_HD
