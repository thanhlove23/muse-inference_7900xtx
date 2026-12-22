#include "vfrag_layout.hpp"

static __device__ __forceinline__ void w3_vfrag_stage(
        const half2 * __restrict__ v, half2 * __restrict__ scratch, int stride, int k_first) {
    const int fd = (threadIdx.x % 16)*4;
    const int p0 = 2*threadIdx.y + threadIdx.x/16;
#pragma unroll
    for (int b=0; b<32; b+=8) {
        const int p=p0+b;
        const half2 *row0=v + int64_t(k_first + 2*p)*stride + fd;
        alignas(16) half2 ab[4], cd[4];
        ggml_cuda_memcpy_1<16>(ab, row0);
        ggml_cuda_memcpy_1<16>(cd, row0 + stride);
#pragma unroll
        for (int x=0;x<4;++x) {
            scratch[w3_vfrag_lds(p,fd+x,0)]=__lows2half2(ab[x],cd[x]);
            scratch[w3_vfrag_lds(p,fd+x,1)]=__highs2half2(ab[x],cd[x]);
        }
    }
}

template<class T>
static __device__ __forceinline__ void w3_vfrag_read(T &out, const half2 *scratch, int d, int pair) {
    static_assert(T::I == 32 && T::J == 8 && T::ne == 16);
    const int f = d/2 + (threadIdx.x % 16);
    ggml_cuda_memcpy_1<16>(out.x + 0, scratch + w3_vfrag_lds(pair,   f,0));
    ggml_cuda_memcpy_1<16>(out.x + 4, scratch + w3_vfrag_lds(pair+4, f,0));
    ggml_cuda_memcpy_1<16>(out.x + 8, scratch + w3_vfrag_lds(pair,   f,1));
    ggml_cuda_memcpy_1<16>(out.x +12, scratch + w3_vfrag_lds(pair+4, f,1));
}
