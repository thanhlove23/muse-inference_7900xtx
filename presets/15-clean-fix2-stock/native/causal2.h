#pragma once
#include <cstdint>

namespace draft2 {
constexpr int width=16;
constexpr int groups=416;
constexpr int hidden=width*groups;
constexpr char op_name[] = "muse_draft_causal2_exact.v1";

struct View {
  const float* data;
  int64_t group;
  int64_t time;
};

#ifdef __HIPCC__
#define DRAFT2_H_D __host__ __device__
#else
#define DRAFT2_H_D
#endif

DRAFT2_H_D inline float add_f32(float x,float y) {
#ifdef __HIP_DEVICE_COMPILE__
  return __fadd_rn(x,y);
#else
  // External graph nodes round after every operation. Do not contract.
  volatile float z=x+y; return z;
#endif
}
DRAFT2_H_D inline float mul_f32(float x,float y) {
#ifdef __HIP_DEVICE_COMPILE__
  return __fmul_rn(x,y);
#else
  volatile float z=x*y; return z;
#endif
}
DRAFT2_H_D inline float causal(View x, View b0, View d0, View b1, View d1, int tid) {
  const int pos=tid/hidden;
  const int g=tid/width%groups;
  const int j=tid%width;
  const int64_t xcol=g*x.group+j;
  const float prev=pos>0?x.data[(pos-1)*x.time+xcol]:0.f;
  const float p0=add_f32(b0.data[g*b0.group+j], d0.data[pos*d0.time+g*d0.group]);
  const float p1=add_f32(b1.data[g*b1.group+j], d1.data[pos*d1.time+g*d1.group]);
  return add_f32(mul_f32(p0,x.data[pos*x.time+xcol]),mul_f32(p1,prev));
}
#undef DRAFT2_H_D
}
