#pragma once
#include <hip/hip_runtime.h>
namespace decode {
#include "layout.h"
#define DEV __device__ __forceinline__
using H2=_Float16 __attribute__((ext_vector_type(2)));
using H=_Float16 __attribute__((ext_vector_type(16)));
using F=float __attribute__((ext_vector_type(8)));
using Q=unsigned __attribute__((ext_vector_type(4)));
using A4=float __attribute__((ext_vector_type(4)));
using H4=_Float16 __attribute__((ext_vector_type(4)));

DEV H2 pair_q(unsigned x,int i) {
    unsigned u=pair_bits(x,i);
    return __builtin_bit_cast(H2,u)-H2{1024,1024};
}
// One lane owns two 16-element runs. Store block-major for reuse across N.
__global__ void pack_a_wmma(const float *a,H *h,float *s,int M,int B) {
    int t=blockIdx.x*128+threadIdx.x,b=t/128,m=t/8%16,l=t%8;
    float sum=0;
    #pragma unroll
    for(int j=0;j<2;j++){
        int k=local_k(false,l,16*j)/16;
        #pragma unroll
        for(int i=0;i<4;i++){
            A4 x={};
            if(m<M) x=reinterpret_cast<const A4*>(a)[(size_t(m)*B+b)*64+k*4+i];
            H4 v=__builtin_convertvector(x,H4);
            reinterpret_cast<H4*>(h)[(size_t(b)*16+m)*64+k*4+i]=v;
            #pragma unroll
            for(int r=0;r<4;r++) sum+=float(v[r]);
        }
    }
    for(int i=4;i;i/=2) sum+=__shfl_xor(sum,i,8);
    if(!l) s[b*16+(m%2)*8+m/2]=sum;
}
struct Coef {float d,m;};
DEV Coef decode_header(Q hdr){
    H2 dm=__builtin_bit_cast(H2,hdr[0]);
    return {float(dm[0])*(hdr[1]&63),float(dm[1])*(hdr[2]&63)};
}
struct Row {Q q[4],hdr; Coef c;};
DEV Row read_row(const Block &b,int halfwave){
    Row x{};
    #pragma unroll
    for(int i=0;i<4;i++) x.q[i]=reinterpret_cast<const Q*>(b.q)[2*i+halfwave];
    x.hdr=*reinterpret_cast<const Q*>(&b);
    return x;
}
DEV H expand(Q q,int shift){
    H h;
    #pragma unroll
    for(int i=0;i<8;i++){
        H2 p=pair_q(q[i/2]>>shift,i);
        h[2*i]=p[0]; h[2*i+1]=p[1];
    }
    return h;
}
DEV Q replicate(Q q,int h){
    Q r;
    #pragma unroll
    for(int i=0;i<4;i++) r[i]=__shfl(q[i],threadIdx.x%16+16*h);
    return r;
}
template<bool Fused>
__global__ __launch_bounds__(128) void wmma_v2_pipe(const H *__restrict__ a,const float *__restrict__ s,
        const Block *__restrict__ w,float *y,int M,int N,int B){
    int l=threadIdx.x%32,r=l%16,n=blockIdx.x*64+threadIdx.x/32*16+r;
    int start=B*blockIdx.z/gridDim.z,end=B*(blockIdx.z+1)/gridDim.z;
    static_assert(!Fused);
    F gate={};
    Row cur=read_row(w[size_t(n)*B+start],l/16);
    #pragma unroll 1
    for(int b=start;b<end;b++){
        Row x=cur;
        int next=b+1<end?b+1:b;
        x.c=decode_header(x.hdr);
        F sums=reinterpret_cast<const F*>(s)[2*b+l/16];
        F g={};
        H tail{};
        #pragma unroll
        for(int t=0;t<16;t++){
            H h=t==15?tail:a[size_t((b*16+r)*16)+t];
            if(t==14){
                tail=a[size_t((b*16+r)*16)+15];
                asm volatile("" ::: "memory");
                cur=read_row(w[size_t(n)*B+next],l/16);
                asm volatile("" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }
            H q=expand(replicate(x.q[t/4],t%2),4*(t/2%2));
            g=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h,q,g);
        }
        #pragma unroll
        for(int i=0;i<8;i++){
            float sum=sums[i];
            gate[i]=__builtin_fmaf(x.c.d,g[i],__builtin_fmaf(-x.c.m,sum,gate[i]));
        }
        // Keep the full raw header live until the arithmetic tail is done.
        asm volatile("" :: "v"(cur.hdr),"v"(gate[7]));
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        int m=token(l,i);
        if(m<M) y[size_t(blockIdx.z*M+m)*N+n]=gate[i];
    }
}
__global__ void reduce_parts(const float4 *p,float4 *y,size_t vectors,int parts) {
    size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=vectors) return;
    float4 v=p[i];
    for(int z=1;z<parts;++z) {
        float4 a=p[z*vectors+i];
        v.x+=a.x; v.y+=a.y; v.z+=a.z; v.w+=a.w;
    }
    y[i]=v;
}
#undef DEV
#undef HD
#define DEV __device__ __forceinline__
#define ORDER() do {asm volatile("" ::: "memory"); __builtin_amdgcn_sched_barrier(0);} while(0)
DEV Row load_16rows_coal(const Block *w,int n,int B,int b,int l){
    Row x{};
    #pragma unroll
    for(int i=0;i<4;i++)
        x.q[i]=reinterpret_cast<const Q*>(w[size_t(n+4*i+l/8)*B+b].q)[l%8];
    x.hdr=*reinterpret_cast<const Q*>(&w[size_t(n+l%16)*B+b]);
    return x;
}
DEV Row transpose(Row x,Q *buf,int l){
    #pragma unroll
    for(int i=0;i<4;i++) buf[slot(4*i+l/8,l%8)]=x.q[i];
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    #pragma unroll
    for(int i=0;i<4;i++) x.q[i]=buf[slot(l%16,2*i+l/16)];
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    x.c=decode_header(x.hdr);
    return x;
}
DEV H weight(Row &x,int t){
    return expand(replicate(x.q[t/4],t%2),4*(t/2%2));
}
DEV void apply(F &out,Coef c,F g,F sums){
    #pragma unroll
    for(int i=0;i<8;i++) out[i]=__builtin_fmaf(c.d,g[i],__builtin_fmaf(-c.m,sums[i],out[i]));
}
DEV H broadcast_h(H h,int half,int lane){
    using U=unsigned __attribute__((ext_vector_type(8)));
    U u=__builtin_bit_cast(U,h);
    #pragma unroll
    for(int j=0;j<8;j++) u[j]=__shfl(u[j],lane+16*half);
    return __builtin_bit_cast(H,u);
}
#define ARGS const H *__restrict__ a,const float *__restrict__ s,const Block *__restrict__ w,float *y,int M,int N,int B
template<int T,bool paired=false>
DEV void compute(ARGS){
    __shared__ Q buf[4][128];
    int l=threadIdx.x%32,wave=threadIdx.x/32,n=base_row(blockIdx.x,wave,T);
    if(n>=N) return;
    int start=B*blockIdx.z/gridDim.z,end=B*(blockIdx.z+1)/gridDim.z;
    F out[T]={};
    Row cur=load_16rows_coal(w,n,B,start,l),other{};
    if constexpr(paired) other=load_16rows_coal(w,n+16,B,start,l);
    #pragma unroll 1
    for(int b=start;b<end;b++){
        int next=b+1<end?b+1:b;
        F sums=reinterpret_cast<const F*>(s)[2*b+l/16];
        H ah[8];
        #pragma unroll
        for(int i=0;i<8;i++) ah[i]=a[(b*16+l%16)*16+2*i+l/16];
        #pragma unroll
        for(int j=0;j<(paired?1:T);j++){
            Row x=transpose(cur,buf[wave],l),z{};
            if constexpr(paired) z=transpose(other,buf[wave],l);
            ORDER();
            bool mid=!paired && j+1<T;
            cur=load_16rows_coal(w,n+(mid?16:0),B,mid?b:next,l);
            if constexpr(paired) other=load_16rows_coal(w,n+16,B,next,l);
            ORDER();
            F g={},f={};
            int lane=l%16; if constexpr(T==2 && !paired) asm volatile("" : "+v"(lane));
            #pragma unroll
            for(int t=0;t<16;t++){
                H h=broadcast_h(ah[t/2],t%2,lane);
                g=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h,weight(x,t),g);
                if constexpr(paired) f=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h,weight(z,t),f);
            }
            apply(out[j],x.c,g,sums);
            if constexpr(paired) apply(out[1],z.c,f,sums);
            ORDER();
        }
    }
    #pragma unroll
    for(int j=0;j<T;j++) for(int i=0;i<8;i++){
        int m=token(l,i);
        if(m<M) y[size_t(blockIdx.z*M+m)*N+n+j*16+l%16]=out[j][i];
    }
}
#define KERNEL(name,...) __global__ __launch_bounds__(128) void name(ARGS){compute<__VA_ARGS__>(a,s,w,y,M,N,B);}
KERNEL(wmma_v3_coal_n64,1)
KERNEL(wmma_v3_coal_n128,2,true)
#undef KERNEL
#undef ARGS
#undef ORDER
#undef DEV
}

namespace decode {
// Each wave owns every eighth superblock. A lane visits the same byte
// position in all four 64-element groups, sharing eight FP32 loads across R rows.
template<int R>
__global__ __launch_bounds__(256) void kv256_w4a16_single(
        const float *__restrict__ x,const Block *__restrict__ w,float *out,int M) {
    constexpr int B=26;
    const int wave=threadIdx.x/32,l=threadIdx.x%32,n=blockIdx.x*R;
    __shared__ float partial[8][16][R];
    // Reuse dequantized weights for four tokens without staging a packed A.
    for(int base=0;base<M;base+=4) {
        A4 acc[R]={};
        #pragma unroll 1
        for(int b=wave;b<B;b+=8) {
            A4 a[8]={};
            #pragma unroll
            for(int j=0;j<4;j++) {
                if(base+j<M) {
                    #pragma unroll
                    for(int i=0;i<8;i++) a[i][j]=x[((base+j)*B+b)*256+32*i+l];
                }
            }
            #pragma unroll
            for(int r=0;r<R;r++) {
                const Block &v=w[(n+r)*B+b];
                float d=float(v.d)*(v.s[0]&63), bias=float(v.dm)*(v.s[4]&63);
                #pragma unroll
                for(int i=0;i<8;i++) {
                    unsigned q=(v.q[32*(i/2)+l]>>(4*(i%2)))&15;
                    float weight=__builtin_fmaf(d,float(q),-bias);
                    #pragma unroll
                    for(int j=0;j<4;j++) acc[r][j]=__builtin_fmaf(a[i][j],weight,acc[r][j]);
                }
            }
        }
        #pragma unroll
        for(int r=0;r<R;r++) {
            #pragma unroll
            for(int j=0;j<4;j++) {
                float t=acc[r][j];
                for(int i=16;i;i>>=1) t+=__shfl_down(t,i,32);
                if(!l) partial[wave][base+j][r]=t;
            }
        }
    }
    __syncthreads();
    int m=threadIdx.x/R,r=threadIdx.x%R;
    if(m<M) {
        float y=0;
        #pragma unroll
        for(int i=0;i<8;i++) y+=partial[i][m][r];
        out[m*256+n+r]=y;
    }
}
}
