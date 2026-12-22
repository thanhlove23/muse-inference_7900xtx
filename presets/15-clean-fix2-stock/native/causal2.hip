#include <hip/hip_runtime.h>
#include "causal2.h"

__global__ void draft2_pair(draft2::View x, draft2::View b0, draft2::View d0,
                            draft2::View b1, draft2::View d1, float* out, int elems) {
  const int j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j<elems) out[j]=draft2::causal(x,b0,d0,b1,d1,j);
}

extern "C" hipError_t muse_draft_causal2_exact_v1(
    hipStream_t stream, draft2::View x, draft2::View b0, draft2::View d0,
    draft2::View b1, draft2::View d1, float* out, int positions) {
  if(positions!=16 || !x.data || !b0.data || !d0.data || !b1.data || !d1.data || !out ||
     x.group<16 || b0.group<16 || b1.group<16 || d0.group<1 || d1.group<1 ||
     x.time<x.group*415+16 || d0.time<d0.group*415+1 || d1.time<d1.group*415+1)
    return hipErrorInvalidValue;
  constexpr int threads=256;
  int n=positions*draft2::hidden;
  void* args[] = {&x, &b0, &d0, &b1, &d1, &out, &n};
  // This is the launch result, not the thread's possibly stale last error.
  return hipLaunchKernel(reinterpret_cast<const void*>(draft2_pair),
      dim3((n+threads-1)/threads), dim3(threads), args, 0, stream);
}
