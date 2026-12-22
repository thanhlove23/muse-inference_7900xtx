#pragma once
#include "private/vfrag_layout.hpp"
#include "vdirect_scope.hpp"

// Scope is one native physical K64 x D128 tile per CTA, one head per y.
// Preserve unsigned FP16 bits; only the one-off producer uses LDS.
static __global__ void w3_vpack_transpose(const uint32_t *__restrict__ src,
                                         uint32_t *__restrict__ out,int64_t head_words) {
    __shared__ __align__(16) uint32_t plane[vd::tile_words];
    const int tile=blockIdx.x, head=blockIdx.y;
    const auto *v=src + int64_t(head)*head_words + int64_t(tile)*vd::tile_words;
    const int p0=2*threadIdx.y + threadIdx.x/16, fd=(threadIdx.x%16)*4;
    #pragma unroll
    for (int b=0;b<32;b+=8) {
        const int p=p0+b;
        alignas(16) uint32_t r0[4],r1[4];
        ggml_cuda_memcpy_1<16>(r0,v + 2*p*64 + fd);
        ggml_cuda_memcpy_1<16>(r1,v + (2*p+1)*64 + fd);
        #pragma unroll
        for(int x=0;x<4;++x) {
            plane[w3_vfrag_lds(p,fd+x,0)]=(r0[x]&0xffffu)|(r1[x]<<16);
            plane[w3_vfrag_lds(p,fd+x,1)]=(r0[x]>>16)|(r1[x]&0xffff0000u);
        }
    }
    __syncthreads();
    uint32_t *dst=out+(int64_t(head)*gridDim.x+tile)*vd::tile_words;
    const int t=32*threadIdx.y+threadIdx.x;
    #pragma unroll
    for(int v128=t;v128<int(vd::tile_words/4);v128+=128)
        ggml_cuda_memcpy_1<16>(dst+4*v128,plane+4*v128);
}
