#include <hip/hip_runtime.h>
#include "src/executorch/muse_pair.h"
#include <executorch/muse_topk_status.h>
#include <cstring>
#include <cstdlib>
#include <rocprim/block/block_radix_sort.hpp>
#include <mutex>
using namespace mt;

// First pass: one sorted list per stripe. Only the winning lane
// rescans its strided sequence. Second pass: merge 128 sorted heads.
template<bool merge, bool greedy>
__device__ __forceinline__ void select_rows_impl(const float* input, int v, int k, Pair* lists, Pair* result) {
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

template<bool merge, bool greedy>
__global__ void select_rows(const float* input, int v, int k, Pair* lists, Pair* result) {
  select_rows_impl<merge,greedy>(input,v,k,lists,result);
}

namespace {
using Rank=unsigned long long;
// Higher key is better. Canonicalize signed zero for tie order; reload original
// bits only after selection. A NaN wins deliberately: native Verify::validate()
// then rejects this row and uses the same full-logit CPU fallback as before.
__device__ __forceinline__ Rank key(float x, int id) {
  unsigned bits=__float_as_uint(x);
  unsigned f=(bits<<1)==0 ? 0x80000000u
             : (bits&0x7fffffffu)>0x7f800000u ? 0xffffffffu
             : (bits>>31 ? ~bits : bits^0x80000000u);
  return (Rank(f)<<32) | (~static_cast<unsigned>(id));
}

// Greedy fast path maps four contiguous floats to a lane. The packed rank
// provides one integer comparison (value, then token id) and an unconditional
// wave reduction. Re-read the exact selected FP32 value to retain signed zero.
__global__ void wide_argmax(const float* x, int v, Pair* lists) {
  const int t=threadIdx.x, b=blockIdx.x, m=blockIdx.y;
  const float* row=x+size_t(m)*v;
  Rank a=0;
  for (int p=b*lanes+t;p<v/4;p+=blocks*lanes) {
    float4 q=reinterpret_cast<const float4*>(row)[p];
    Rank r0=key(q.x,4*p), r1=key(q.y,4*p+1),r2=key(q.z,4*p+2),r3=key(q.w,4*p+3);
    Rank a0=r0>r1?r0:r1, a1=r2>r3?r2:r3, r=a0>a1?a0:a1; a=a>r?a:r;
  }
  #pragma unroll
  for(int d=16;d;d/=2) { Rank q=__shfl_xor(a,d,32); a=a>q?a:q; }
  __shared__ Rank h[4];
  if(t%32==0) h[t/32]=a;
  __syncthreads();
  if(t==0) {
    #pragma unroll
    for(int j=1;j<4;j++) a=h[j]>a?h[j]:a;
    int id=int(~static_cast<unsigned>(a));
    lists[size_t(m)*blocks+b]=a? Pair{row[id],id} : Pair{0,-1};
  }
}

// Every stripe has disjoint ids per lane. Keep four per lane and the largest
// discarded key, radix-sort the kept keys, and certify the kth cutoff. If a
// discarded keys could beat it, certify and merge its exact high tail;
// severely skewed inputs fall back to the original exact selector. Nothing is inferred from the distribution; skew and ties are safe.
__global__ void small_lists(const float* x, int v, int k, Pair* lists, Pair* result) {
  const int t=threadIdx.x, b=blockIdx.x, m=blockIdx.y;
  Rank a[4]={}, discarded=0;
  for (int i=b*lanes+t;i<v;i+=blocks*lanes) {
    Rank r=key(x[size_t(m)*v+i],i);
    #pragma unroll
    for (int j=0;j<4;++j) {
      Rank prev=a[j]; a[j]=r>prev?r:prev; r=r<prev?r:prev;
    }
    discarded=discarded>r?discarded:r;
  }
  using Sort=rocprim::block_radix_sort<Rank,lanes,4>;
  __shared__ typename Sort::storage_type s;
  const Rank lane_fourth=a[3];
  Sort().sort_desc(a,s);
  __shared__ Rank cut;
  if(t==(k-1)/4) cut=a[(k-1)%4];
  __syncthreads();
  Pair* row=lists+(size_t(m)*blocks+b)*k;
  if(__syncthreads_or(discarded>cut)) {
    // Only the high end of discarded lane tails can displace a kept token.
    // In particular no addition can be equal to cutoff (ids make keys unique).
    // Re-read just this overflowing stripe and merge the exact excess with the
    // first k, rather than doing k serialized rounds for one excess candidate.
    __shared__ unsigned count;
    __shared__ Rank extra[lanes];
    if(t==0) count=0;
    #pragma unroll
    for(int j=0;j<4;++j) if(4*t+j<k) extra[4*t+j]=a[j];
    __syncthreads();
    if(discarded>cut) for(int i=b*lanes+t;i<v;i+=blocks*lanes) {
      Rank q=key(x[size_t(m)*v+i],i);
      if(q<lane_fourth && q>cut) {
        unsigned idx=atomicAdd(&count,1u);
        if(idx<unsigned(lanes-k)) extra[k+idx]=q;
      }
    }
    __syncthreads();
    if(count>unsigned(lanes-k)) {
      select_rows_impl<false,false>(x,v,k,lists,result);
      return;
    }
    Rank value=t<k+count ? extra[t] : 0;
    // A sorting network with the same value/id ordering, no atomics in output.
    #pragma unroll
    for(unsigned span=2;span<=lanes;span*=2) {
      #pragma unroll
      for(unsigned step=span/2;step;step/=2) {
        Rank q;
        if(step<32) q=__shfl_xor(value,step,32);
        else {
          __syncthreads(); extra[t]=value; __syncthreads(); q=extra[t^step];
        }
        bool high=(!bool(t&span)) != bool(t&step);
        value=high?(value>q?value:q):(value<q?value:q);
      }
    }
    if(t<k) {
      int id=int(~static_cast<unsigned>(value));
      row[t]=value?Pair{x[size_t(m)*v+id],id}:Pair{0,-1};
    }
    return;
  }
  #pragma unroll
  for (int j=0;j<4;++j) if(4*t+j<k) {
    const int id=static_cast<int>(~static_cast<unsigned>(a[j]));
    row[4*t+j]=a[j] ? Pair{x[size_t(m)*v+id],id} : Pair{0,-1};
  }
}
} // namespace

struct Workspace {
  Pair *dev=nullptr,*host=nullptr;
  int device=-1;
  bool quarantined=false;
  std::mutex lock;
  ~Workspace() {
    int old;
    if(quarantined || device<0 || hipGetDevice(&old)!=hipSuccess) return;
    if(hipSetDevice(device)==hipSuccess) {
      if(dev) (void)hipFree(dev);
      if(host) (void)hipHostFree(host);
      (void)hipSetDevice(old);
    }
  }
};
extern "C" int muse_topk(int device,const float* x,int m,int v,int k,Pair* out) {
  using namespace muse_topk_status;
  static Workspace w;
  std::lock_guard<std::mutex> guard(w.lock);
  const auto finish=[&](Code code) {
    if(route(int(code))==Route::Stop) w.quarantined=true;
    return int(code);
  };
  if(w.quarantined) return int(Code::PreflightFault);
  int current;
  if(hipGetDevice(&current)!=hipSuccess || hipPeekAtLastError()!=hipSuccess)
    return finish(Code::PreflightFault);
  if(!x || !out || m<1 || m>16 || k<1 || k>64 || k>v ||
      current!=device || (w.device!=-1 && w.device!=device))
    return int(Code::Declined);
  w.device=device;
  auto s=hipStreamPerThread;
  hipStreamCaptureStatus captured{};
  if(hipStreamIsCapturing(s,&captured)!=hipSuccess || captured!=hipStreamCaptureStatusNone)
    return finish(Code::PreflightFault);
  auto drain=[&] {
    return hipStreamSynchronize(s)==hipSuccess && hipPeekAtLastError()==hipSuccess;
  };
  // A provider allocation has submitted no Top-K work. Only the synchronous
  // allocation refusal and a healthy stream admit the original logits read.
  auto allocation_failure=[&](hipError_t status) {
    if(status!=hipErrorOutOfMemory) return finish(Code::AllocationFault);
    const auto pending=hipGetLastError();
    if(pending!=hipSuccess && pending!=hipErrorOutOfMemory)
      return finish(Code::AllocationFault);
    return finish(drain() ? Code::Declined : Code::SyncFault);
  };
  constexpr size_t bytes=16*64*sizeof(Pair);
  if(!w.host) {
    Pair* host=nullptr;
    const auto rc=hipHostMalloc(&host,bytes);
    if(rc!=hipSuccess) return allocation_failure(rc);
    w.host=host;
  }
  if(!w.dev) {
    Pair* dev=nullptr;
    const auto rc=hipMalloc(&dev,bytes*(blocks+1));
    if(rc!=hipSuccess) return allocation_failure(rc);
    w.dev=dev;
  }
  Pair* result=w.dev+blocks*16*64;
  auto launch=[&](auto greedy,int stage) -> hipError_t {
    Pair* lists=w.dev;
    void* args[]={&x,&v,&k,&lists,&result};
    if(stage==1) {
      return hipLaunchKernel(
          reinterpret_cast<const void*>(select_rows<true,decltype(greedy)::value>),
          dim3(1,m),dim3(lanes),args,0,s);
    }
    static const bool shortlist=[] {
      const char* opt=std::getenv("MUSE_VERIFY_SHORTLIST");
      return opt && !std::strcmp(opt,"1");
    }();
    const auto grid=dim3(blocks,m);
    if(decltype(greedy)::value && shortlist && v%4==0 && (uintptr_t(x)&15)==0) {
      void* wide_args[]={&x,&v,&lists};
      return hipLaunchKernel(reinterpret_cast<const void*>(wide_argmax),grid,
                             dim3(lanes),wide_args,0,s);
    }
    if(!decltype(greedy)::value && shortlist && k>=16)
      return hipLaunchKernel(reinterpret_cast<const void*>(small_lists),grid,
                             dim3(lanes),args,0,s);
    return hipLaunchKernel(
        reinterpret_cast<const void*>(select_rows<false,decltype(greedy)::value>),
        grid,dim3(lanes),args,0,s);
  };
  const size_t n=m*k*sizeof(Pair);
  const auto code=transfer(
      [&](int stage) {
        if(hipPeekAtLastError()!=hipSuccess) return Launch::Unknown;
        const auto rc=k==1?launch(std::true_type{},stage):launch(std::false_type{},stage);
        if(rc==hipSuccess) return Launch::Accepted;
        // Use the direct launch return, not a possibly stale last-error value.
        // Only explicitly unsubmitted work and a verified healthy drain may retry.
        if(rc==hipErrorInvalidConfiguration || rc==hipErrorLaunchOutOfResources) {
          const auto pending=hipGetLastError();
          if(pending==hipSuccess || pending==rc) return Launch::NotSubmitted;
        }
        return Launch::Unknown;
      },
      [&] {
        return hipPeekAtLastError()==hipSuccess &&
               hipMemcpyAsync(w.host,result,n,hipMemcpyDeviceToHost,s)==hipSuccess;
      },
      drain);
  if(code==Code::Ok) std::memcpy(out,w.host,n);
  return finish(code);
}
