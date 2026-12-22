#pragma once
#include "causal2.h"
#include <ggml.h>
#include <cstring>

namespace draft2 {
inline constexpr char capability[] = "muse_draft_causal2_exact_v1";
inline thread_local bool permitted=false;
struct Scope {
  bool before;
  explicit Scope(bool v) : before(permitted) { permitted=v; }
  ~Scope() { permitted=before; }
  Scope(const Scope&)=delete;
};
inline bool shape(const ggml_tensor* q,int n0,int t) {
  return q && q->type==GGML_TYPE_F32 && q->ne[0]==n0 && q->ne[1]==groups &&
    q->ne[2]==t && q->ne[3]==1 && q->nb[0]==sizeof(float) &&
    q->nb[1]%sizeof(float)==0 && q->nb[2]%sizeof(float)==0 &&
    q->nb[1]>=size_t(n0)*q->nb[0] &&
    (t==1 || q->nb[2]>=size_t(groups-1)*q->nb[1]+size_t(n0)*q->nb[0]);
}
inline bool inputs(ggml_tensor* const* p) {
  return shape(p[0],16,16) && shape(p[1],16,1) && shape(p[2],1,16) &&
         shape(p[3],16,1) && shape(p[4],1,16);
}
inline bool support(const ggml_tensor* dst) {
  return dst && dst->op==GGML_OP_CUSTOM && std::strcmp(ggml_get_name(dst),op_name)==0 &&
         shape(dst,16,16) && ggml_is_contiguous(dst) && inputs(dst->src);
}
inline View view(const ggml_tensor* q) {
  return {static_cast<const float*>(q->data),static_cast<int64_t>(q->nb[1]/sizeof(float)),
          static_cast<int64_t>(q->nb[2]/sizeof(float))};
}
inline void cpu(ggml_tensor* dst,int ith,int nth,void*) {
  const int n=16*hidden;
  auto* y=static_cast<float*>(dst->data);
  for(int t=(n*ith)/nth, end=(n*(ith+1))/nth;t<end;++t)
    y[t]=causal(view(dst->src[0]),view(dst->src[1]),view(dst->src[2]),
                view(dst->src[3]),view(dst->src[4]),t);
}
}
