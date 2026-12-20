#pragma once
#ifdef CPU_ONLY
#include <cstddef>
struct uint4 { unsigned x,y,z,w; };
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif
#include <cstdint>

inline bool q4k_is_uniform(const uint8_t* raw,size_t nblocks) {
    for(size_t i=0;i<nblocks;i++) {
        const auto s=raw+144*i+4;
        unsigned a=s[0]&63,b=s[4]&63;
        unsigned x,y,z;
        __builtin_memcpy(&x,s,4);
        __builtin_memcpy(&y,s+4,4);
        __builtin_memcpy(&z,s+8,4);
        constexpr unsigned rep=0x01010101;
        if(x!=rep*(a|((a&48)<<2)) || y!=rep*(b|((b&48)<<2)) ||
           z!=rep*((a&15)|((b&15)<<4))) return false;
    }
    return true;
}

// Shared by CPU emulation and device. Binary16 * 6 bits * 4 bits fits FP32.
template<bool uniform>
#ifndef CPU_ONLY
__host__ __device__
#endif
inline uint4 unpack8(uint4 header,uint4 data,unsigned lane) {
    unsigned shift=uniform?0:8*((lane/4)%4);
    unsigned x=header.y>>shift, y=header.z>>shift, z=header.w>>shift;
    bool upper=!uniform && lane>=16;
    unsigned sc=upper?((z&15)|((x>>2)&48)):(x&63);
    unsigned mn=upper?(((z>>4)&15)|((y>>2)&48)):(y&63);
    float a=float(__builtin_bit_cast(_Float16,uint16_t(header.x)))*sc;
    float b=float(__builtin_bit_cast(_Float16,uint16_t(header.x>>16)))*mn;
    unsigned words[4]={data.x,data.y,data.z,data.w};
    unsigned out[4];
    #pragma unroll
    for(int i=0;i<4;i++) {
        unsigned v=words[2*(lane&1)+i/2]>>((lane&4)+8*(i%2)*2);
        auto lo=_Float16(a*(v&15)-b);
        auto hi=_Float16(a*((v>>8)&15)-b);
        out[i]=__builtin_bit_cast(uint16_t,lo)|(unsigned(__builtin_bit_cast(uint16_t,hi))<<16);
    }
    return {out[0],out[1],out[2],out[3]};
}

#ifndef CPU_ONLY
template<bool uniform>
__device__ inline void expand(const uint4* __restrict__ src,uint4* __restrict__ dst,unsigned count) {
    unsigned t=blockIdx.x*blockDim.x+threadIdx.x, block=t/32, lane=t%32;
    if(block>=count) return;
    auto p=src+9*block;
    // Four lanes share a 16-byte payload (two halves, two nibble planes).
    uint4 header=p[0];
#if defined(__HIP_DEVICE_COMPILE__)
    asm("" : : "v"(header.w)); // retain aligned 128-bit header transaction
#endif
    dst[t]=unpack8<uniform>(header,p[1+2*(lane/8)+(lane%4)/2],lane);
}

extern "C" __global__ void dequant_q4k_uniform_to_f16(const uint4* p,uint4* y,unsigned blocks) {
    expand<true>(p,y,blocks);
}
extern "C" __global__ void dequant_q4k_general_to_f16(const uint4* p,uint4* y,unsigned blocks) {
    expand<false>(p,y,blocks);
}
extern "C" __global__ void f32_to_f16_vec(const float4* x,uint2* y,unsigned vectors) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<vectors) {
        auto a=x[i];
        y[i]={__builtin_bit_cast(unsigned,__floats2half2_rn(a.x,a.y)),
              __builtin_bit_cast(unsigned,__floats2half2_rn(a.z,a.w))};
    }
}
extern "C" __global__ void f16_to_f32_vec(const uint2* x,float4* y,unsigned vectors) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<vectors) {
        auto a=x[i];
        auto l=__half22float2(__builtin_bit_cast(__half2,a.x));
        auto h=__half22float2(__builtin_bit_cast(__half2,a.y));
        y[i]={l.x,l.y,h.x,h.y};
    }
}
#endif
