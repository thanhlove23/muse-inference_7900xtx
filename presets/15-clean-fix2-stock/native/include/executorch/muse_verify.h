#pragma once
#include "muse_pair.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <vector>

namespace mt {
inline bool on(const char* key) {
  auto p=std::getenv(key);
  return p && !std::strcmp(p,"1");
}
inline const bool direct=on("MUSE_LOGITS_DIRECT"), enabled=on("MUSE_GPU_TOPK");
enum Reason { Unsupported, Layout, Device, Missing, Launch, Numeric, Count };
inline std::atomic<unsigned long long> failures[Count]{}, hits{}, one{}, sixtyfour{}, saved{}, copies{};
inline void report() {
  if (enabled || direct)
    std::fprintf(stderr,"[muse-topk] hits=%llu k1=%llu k64=%llu saved=%llu direct=%llu policy=%llu layout=%llu device=%llu missing=%llu launch=%llu numeric=%llu\n",
      hits.load(),one.load(),sixtyfour.load(),saved.load(),copies.load(),
      failures[Unsupported].load(),failures[Layout].load(),failures[Device].load(),
      failures[Missing].load(),failures[Launch].load(),failures[Numeric].load());
}
struct Policy {
  float temperature,p;
  int k,keep;
  uint64_t seed;
};
inline int effective(const Policy* rows,int m,int v) {
  if(m<1 || m>16 || v<1) return 0;
  int k=1;
  bool greedy=true;
  for(int i=0;i<m;i++) {
    auto r=rows[i];
    if(r.k<1 || r.k>64) return 0;
    k=std::max(k,r.k);
    if(r.temperature>0) {
      // Without nucleus sorting the CPU draws in implementation-specific heap order.
      if(r.k>=v || !(r.p>0 && r.p<1)) return 0;
      greedy=false;
    }
  }
  return greedy?1:std::min(v,k);
}
inline bool layout(bool fp32,bool contiguous,int64_t cols,int64_t rows,
                   size_t n,int v,size_t m,const void* dst) {
  return fp32 && contiguous && v>0 && cols==v && rows>0 && size_t(rows)==m &&
         n==m*v*sizeof(float) && dst && uintptr_t(dst)%alignof(float)==0;
}
using Run=int(*)(int,const float*,int,int,int,Pair*);
inline Run load(const char* path) {
  void* h=dlopen(path,RTLD_LOCAL|RTLD_NOW);
  return h?reinterpret_cast<Run>(dlsym(h,"muse_topk")):nullptr;
}
inline bool eligible(bool host,bool gpu,const char* registry) {
  return !host && gpu && !std::strcmp(registry,"ROCm");
}
struct Verify {
  Policy policy[16];
  Pair pairs[16*64];
  size_t m=0;
  int v=0,k=0;
  const void* target=nullptr;
  std::vector<float>* dest=nullptr;
  bool compact=false,written=false;
  Reason reason=Unsupported;
  template<class Copy>
  void copy_direct(bool match, Copy copy) {
    if (!match || !direct || written) return;
    dest->resize(m * v);
    copy(dest->data());
    written = true;
    ++copies;
  }
  bool validate() {
    for(int i=0;i<int(m);i++) {
      auto a=pairs+i*k;
      auto& r=policy[i];
      if(std::isnan(a[0].x)) return false;
      r.keep=1;
      if(!(r.temperature>0) || !std::isfinite(a[0].x)) continue;
      // CPU sums in heap order before sorting. Bound double rounding across
      // all permutations of <=64 nonnegative terms. Refuse ambiguous cuts.
      double mass[64],sum=0;
      for(int j=0;j<r.k;j++)
        mass[j]=sum+=std::exp(double(a[j].x-a[0].x));
      double target=sum*r.p;
      for(int j=0;j<r.k;j++) {
        if(std::abs(mass[j]-target)<=1e-12*sum) return false;
        if(mass[j]>=target) { r.keep=j+1; break; }
      }
    }
    return true;
  }
};
inline thread_local Verify* active=nullptr;
struct Scope {
  Verify* prev=active;
  explicit Scope(Verify* p) { active=p; }
  ~Scope() { active=prev; }
};
}
namespace executorch::extension::llm::batching::util {
uint64_t compact_draw(const mt::Pair*,mt::Policy,int32_t);
}
