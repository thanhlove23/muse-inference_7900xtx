#pragma once
#include <cstdint>
#include <cstddef>
struct alignas(16) Q4 {
    _Float16 d, dm;
    uint8_t s[12], q[128];
    int sc(int g) const { return g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4); }
    int mn(int g) const { return g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4); }
    int at(int k) const { return (q[k/64*32+k%32]>>(k/32%2*4))&15; }
};
static_assert(sizeof(Q4)==144);
inline bool q4k_is_uniform(const Q4* w,size_t count){
    for(size_t i=0;i<count;i++)
        for(int g=1;g<8;g++)
            if(w[i].sc(g)!=w[i].sc(0)||w[i].mn(g)!=w[i].mn(0)) return false;
    return true;
}
// Each 64-row panel contains four K16 planes. Optional 80-byte row stride for comparison.
#ifdef DEVICE_LIB
#define BOTH __host__ __device__
#else
#define BOTH
#endif
#ifdef PADDED
constexpr int panel=320;
BOTH constexpr int slot(int t){return t/256*panel+t%64*5+t%256/64;}
#else
constexpr int panel=256;
BOTH constexpr int slot(int t){return t;}
#endif
// Convert a global N tile to an original weight/output pair and local column.
BOTH inline int segment_column(int &n,int &stride) {
    int j=n<4096?0:n<8192?1:n<8448?2:3;
    n-=j<2?4096*j:8192+(j-2)*256;
    stride=j<2?4096:256;
    return j;
}
BOTH constexpr int kv_slot(int t){ return 256+t%32+t/32*64; }
#undef BOTH
#ifdef DEVICE_LIB
#include <hip/hip_runtime.h>
using I4=int __attribute__((ext_vector_type(4)));
using I8=int __attribute__((ext_vector_type(8)));
extern "C" __global__ void quantize_a8_k256(const float* x,int8_t* q,float2* meta,int blocks){
    int r=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x%32;
    if(r>=blocks)return;
    int p=r*256+l;
    float v[8],mx=0;
    #pragma unroll
    for(int i=0;i<8;i++)mx=fmaxf(mx,fabsf(v[i]=x[p+i*32]));
    for(int i=16;i;i/=2)mx=fmaxf(mx,__shfl_xor(mx,i,32));
    float d=mx/127.f;
    int sum=0;
    #pragma unroll
    for(int i=0;i<8;i++){
        int z=d?int(nearbyintf(v[i]/d)):0;
        sum+=q[p+i*32]=min(127,max(-127,z));
    }
    for(int i=16;i;i/=2)sum+=__shfl_xor(sum,i,32);
    if(!l)meta[r]=make_float2(d,d*sum);
}
template<int C> struct Stage {
    I4 a[2],w[(C+1)/2];
    __device__ void fetch(const I4* x,const Q4* b,int s,int k,int m,int n,int M,int S){
        int t=threadIdx.x,r=t%64,h=t/64;
        // Invalid rows reuse the last valid input. Their output stores are masked.
        #pragma unroll
        for(int i=0;i<2;i++)a[i]=x[(min(m+r,M-1)*S+s)*16+k*4+h+2*i];
        #pragma unroll
        for(int i=0;i<C/2;i++)
            __builtin_memcpy(&w[i],b[(n+r+i*64)*S+s].q+k*32+h*16,16);
        if constexpr(C==1) {
            if(t<64) __builtin_memcpy(&w[0],b[(n+t%32)*S+s].q+k*32+t/32*16,16);
        }
    }
    __device__ void put(I4* l){
        int t=threadIdx.x;
        if constexpr(C==1) {
            if(t<64) {
                int u=kv_slot(t);
                l[slot(u)]=w[0]&0x0f0f0f0f;
                l[slot(u+128)]=(w[0]>>4)&0x0f0f0f0f;
            }
        }
        l[slot(t)]=a[0];l[slot(t+128)]=a[1];
        #pragma unroll
        for(int i=0;i<C/2;i++){
            l[slot(256+i*256+t)]=w[i]&0x0f0f0f0f;
            l[slot(384+i*256+t)]=(w[i]>>4)&0x0f0f0f0f;
        }
    }
};
struct P4Segments { const Q4 *w[4]; float *y[4]; };
template<int C,bool DB,bool PF=false,bool Group=false>
__device__ __forceinline__ void gemm(const I4* x,const float2* meta,const Q4* w,float* y,int M,int N,int S,P4Segments seg={}){
    constexpr int L=panel*(1+(C+1)/2);
    __shared__ I4 lds[DB?2:1][L];
    int t=threadIdx.x,l=t%16,halfLane=t/16%2;
    int mt=(M+63)/64,base=blockIdx.y*8,width=min(8,mt-base);
    if(blockIdx.x>=width*(N/(32*C)))return;
    int m=(base+blockIdx.x%width)*64,n=blockIdx.x/width*(32*C);
    if constexpr(Group) {
        int j=segment_column(n,N);
        w=seg.w[j];
        y=seg.y[j];
    }
    int ar=t/64*32+l,br=t/32%2*C*16+l;
    float acc[2][C][8]{};
    // Rotate raw headers and row metadata through registers, never through LDS.
    struct Header { _Float16 d, dm; uint8_t sc[5]; };
    Header next[C];
    float2 rows[2];
    auto ahead=[&](int s) {
        #pragma unroll
        for(int j=0;j<C;j++)
            __builtin_memcpy(&next[j],&w[(n+br+j*16)*S+s],9);
        #pragma unroll
        for(int i=0;i<2;i++) rows[i]=meta[min(m+ar+i*16,M-1)*S+s];
    };
    if constexpr(PF) ahead(0);
    #pragma clang loop unroll(disable)
    for(int s=0;s<S;s++){
        Header cur[C];
        float2 current[2];
        if constexpr(PF) {
            #pragma unroll
            for(int j=0;j<C;j++) cur[j]=next[j];
            current[0]=rows[0]; current[1]=rows[1];
        }
        I8 dot[2][C]{};
        Stage<C> stage;
        if(DB)stage.fetch(x,w,s,0,m,n,M,S);
        #pragma unroll
        for(int k=0;k<4;k++){
            if(!DB){
                stage.fetch(x,w,s,k,m,n,M,S);
                __syncthreads();
            }
            I4* buf=lds[DB?k%2:0];
            // DB writes the next panel after p=0. The barrier also retires previous readers.
            if(!DB||k==0)stage.put(buf);
            __syncthreads();
            if constexpr(PF) {
                if(k==3) ahead(min(s+1,S-1));
            }
            if(DB&&k<3)stage.fetch(x,w,s,k+1,m,n,M,S);
            #pragma unroll
            for(int p=0;p<4;p++){
                I4 a[2]={buf[slot(p*64+ar)],buf[slot(p*64+ar+16)]};
                #pragma unroll
                for(int j=0;j<C;j++){
                    int r=br+j*16;
                    I4 b=buf[slot(256+(r/64)*256+p*64+r%64)];
                    #pragma unroll
                    for(int i=0;i<2;i++)
                        dot[i][j]=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a[i],false,b,dot[i][j],false);
                }
                __builtin_amdgcn_sched_barrier(0);
                if(DB&&k<3&&p==0)stage.put(lds[(k+1)%2]);
            }
        }
        float d[C],h[C];
        #pragma unroll
        for(int j=0;j<C;j++){
            auto &b=w[(n+br+j*16)*S+s];
            if constexpr(PF) {
                d[j]=float(cur[j].d)*(cur[j].sc[0]&63);
                h[j]=float(cur[j].dm)*(cur[j].sc[4]&63);
            } else {
                d[j]=float(b.d)*(b.s[0]&63);h[j]=float(b.dm)*(b.s[4]&63);
            }
        }
        #pragma unroll
        for(int i=0;i<2;i++){
            int r=m+ar+i*16;
            float2 f=PF?current[i]:r<M?meta[r*S+s]:make_float2(0,0);
            #pragma unroll
            for(int z=0;z<8;z++){
                float da=__shfl(f.x,z*2+halfLane,32),sum=__shfl(f.y,z*2+halfLane,32);
                #pragma unroll
                for(int j=0;j<C;j++)
                    acc[i][j][z]=fmaf(d[j]*da,float(dot[i][j][z]),fmaf(-h[j],sum,acc[i][j][z]));
            }
        }
    }
    #pragma unroll
    for(int i=0;i<2;i++)
        #pragma unroll
        for(int z=0;z<8;z++){
            int r=m+t/64*32+i*16+z*2+halfLane;
            if(r<M){
                #pragma unroll
                for(int j=0;j<C;j++)y[r*N+n+br+j*16]=acc[i][j][z];
            }
        }
}
#define ENTRY(name,C,DB) extern "C" __global__ __launch_bounds__(128) void name( \
 const I4*x,const float2*a,const Q4*w,float*y,int M,int N,int S){gemm<C,DB>(x,a,w,y,M,N,S);}
ENTRY(tile64x128_k64,4,false)
ENTRY(p4_down64,2,false)
ENTRY(p4_kv32,1,false)
extern "C" __global__ __launch_bounds__(128) void p4_ahead(
 const I4*x,const float2*a,const Q4*w,float*y,int M,int N,int S){
    gemm<4,false,true>(x,a,w,y,M,N,S);
}
template<bool PF>
__global__ __launch_bounds__(128) void p4_qgkv(const I4*x,const float2*a,P4Segments seg,int M){
    gemm<4,false,PF,true>(x,a,nullptr,nullptr,M,8704,26,seg);
}
#endif
