#include <hip/hip_runtime.h>
#include "src/executorch/muse_pair.h"
#include <cstring>
#include <mutex>
using namespace mt;

// First pass: one sorted list per stripe. Only the winning lane
// rescans its strided sequence. Second pass: merge 128 sorted heads.
template<bool merge, bool greedy>
__global__ void select_rows(const float* input, int v, int k, Pair* lists, Pair* result) {
  const int t=threadIdx.x, b=blockIdx.x, m=blockIdx.y;
  const int start=b*lanes+t;
  Pair* row=lists+size_t(m)*blocks*k;
  Pair best{0,-1};
  int cursor=0;
  if constexpr (merge) best=row[t*k];
  else {
    for (long i=start;i<v;i+=blocks*lanes) {
      Pair p{input[size_t(m)*v+i],int(i)};
      if (better(p,best)) best=p;
    }
  }
  __shared__ Pair heads[4];
  __shared__ Pair winner;
  for (int j=0;j<(greedy?1:k);++j) {
    Pair a=best;
    #pragma unroll
    for (int d=16;d;d/=2) {
      Pair q{__shfl_xor(a.x,d,32),__shfl_xor(a.id,d,32)};
      if (better(q,a)) a=q;
    }
    if (!(t%32)) heads[t/32]=a;
    __syncthreads();
    if (!t) {
      #pragma unroll
      for(int i=1;i<4;i++) if(better(heads[i],a)) a=heads[i];
      winner=a;
      (merge?result+size_t(m)*k:row+b*k)[j]=a;
    }
    __syncthreads();
    if (j+1<k && best.id>=0 && best.id==winner.id) {
      if constexpr (merge) best=row[t*k+(++cursor)];
      else {
        Pair prev=best;
        best={0,-1};
        for(long i=start;i<v;i+=blocks*lanes) {
          Pair p{input[size_t(m)*v+i],int(i)};
          if (better(prev,p) && better(p,best)) best=p;
        }
      }
    }
  }
}

struct Workspace {
  Pair *dev=nullptr,*host=nullptr;
  int device=-1;
  std::mutex lock;
  ~Workspace() {
    int old;
    if(device<0 || hipGetDevice(&old)!=hipSuccess) return;
    if(hipSetDevice(device)==hipSuccess) {
      if(dev) (void)hipFree(dev);
      if(host) (void)hipHostFree(host);
      (void)hipSetDevice(old);
    }
  }
};
extern "C" int muse_topk(int device,const float* x,int m,int v,int k,Pair* out) {
  int current;
  if(!x || !out || m<1 || m>16 || k<1 || k>64 || k>v ||
     hipGetDevice(&current)!=hipSuccess || current!=device) return 1;
  static Workspace w;
  std::lock_guard<std::mutex> guard(w.lock);
  if(w.device!=-1 && w.device!=device) return 2;
  w.device=device;
  constexpr size_t bytes=16*64*sizeof(Pair);
  if(!w.host && hipHostMalloc(&w.host,bytes)!=hipSuccess) return 3;
  if(!w.dev && hipMalloc(&w.dev,bytes*(blocks+1))!=hipSuccess) return 4;
  Pair* result=w.dev+blocks*16*64;
  auto s=hipStreamPerThread;
  auto launch=[&](auto greedy) {
    select_rows<false,decltype(greedy)::value><<<dim3(blocks,m),lanes,0,s>>>(x,v,k,w.dev,result);
    if(hipGetLastError()!=hipSuccess) return false;
    select_rows<true,decltype(greedy)::value><<<dim3(1,m),lanes,0,s>>>(x,v,k,w.dev,result);
    return hipGetLastError()==hipSuccess;
  };
  size_t n=m*k*sizeof(Pair);
  bool ok=(k==1?launch(std::true_type{}):launch(std::false_type{})) &&
          hipMemcpyAsync(w.host,result,n,hipMemcpyDeviceToHost,s)==hipSuccess;
  if(hipStreamSynchronize(s)!=hipSuccess || !ok) return 5;
  std::memcpy(out,w.host,n);
  return 0;
}
