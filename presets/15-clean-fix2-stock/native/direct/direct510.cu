#define flash_attn_ext_f16 w3_v510_kernel
#define flash_attn_ext_f16_process_tile w3_v510_tile
#define launch_fattn w3_v510_launch
#define ggml_cuda_flash_attn_ext_mma_f16_case w3_v510_case_unused
#include "private/fattn-mma-f16.cuh"
#include "ggml-backend-impl.h"
#include "graph.cuh"
#include "vfrag_scope.hpp"

__attribute__((visibility("hidden"))) void cert_fallback(ggml_backend_cuda_context &,ggml_tensor *);

namespace {
using namespace w3_vfrag_scope;
constexpr int q_rows=q_width;
constexpr int d=head_dim, cols=group_q*group_heads;
fattn_kernel_t tuned_kernel() noexcept {
    return w3_v510_kernel<d,d,group_q,group_heads,false,false,false,GGML_TYPE_F16,GGML_TYPE_F16>;
}
bool owns(const ggml_tensor *t,int device) noexcept {
    return t && t->buffer && ggml_backend_buffer_get_type(t->buffer)==ggml_backend_cuda_buffer_type(device) &&
        vd::region(reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer)),
                   ggml_backend_buffer_get_size(t->buffer),reinterpret_cast<uintptr_t>(t->data),ggml_nbytes(t));
}
bool gfx_shape(const ggml_backend_cuda_context &ctx) noexcept {
    const auto &info=ggml_cuda_info().devices[ctx.device];
    const auto cc=info.cc;
    return GGML_CUDA_CC_IS_RDNA3_0(cc) &&
        native_config(info.warp_size,ggml_cuda_fattn_mma_get_nthreads(d,d,cols,cc),
                       ggml_cuda_fattn_mma_get_nbatch_fa(d,d,cols,cc),
                       ggml_cuda_fattn_mma_get_nbatch_K2(d,d,cols,cc),
                       ggml_cuda_fattn_mma_get_nbatch_V2(d,d,cols,cc),
                       ggml_cuda_fattn_mma_get_nbatch_combine(d,d,cols,cc),
                       ggml_cuda_fattn_mma_get_nstages(d,d,group_q,group_heads,cc),
                       ggml_cuda_fattn_mma_get_Q_in_reg(d,d,cols,cc),
                       ggml_cuda_fattn_mma_get_swizzled(d,d,cols,cc));
}
bool serial(ggml_backend_cuda_context &ctx,hipStream_t stream) noexcept {
    hipStreamCaptureStatus capturing=hipStreamCaptureStatusInvalidated;
    return stream && ctx.curr_stream_no==0 &&
        ctx.streams[ctx.device][0] == stream &&
        ctx.stream_context().concurrent_events.empty() &&
        hipStreamIsCapturing(stream,&capturing)==hipSuccess && capturing==hipStreamCaptureStatusNone;
}
bool query_layout(const ggml_tensor *q) noexcept {
    // G2 accepts strided Q; require nonoverlapping heads/rows and original
    // F32 feature rows. No transpose/copy in either arm.
    if (!q || q->type!=GGML_TYPE_F32 || q->ne[0]!=d || q->ne[1]!=q_rows ||
        q->ne[2]!=32 || q->ne[3]!=1 || q->nb[0]!=4) return false;
    for (int i=1;i<4;++i)
        if (!q->nb[i] || q->nb[i]%16 || q->nb[i]/8>INT32_MAX) return false;
    const auto s=q->nb[1],h=q->nb[2];
    if (s<512 || h<512 || s>1u<<20 || h>1u<<26) return false;
    return (h>=(q_rows-1)*s+512 || s>=31*h+512) && ggml_nbytes(q)==(q_rows-1)*s+31*h+512;
}
// The caller already checks G2, dense F16 K/V, global mask, and zero bias.
bool eligible(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *q=dst->src[0], *k=dst->src[1], *v=dst->src[2], *mask=dst->src[3];
    if (!physical_shape(q->ne[1],k->ne[1]) || !gfx_shape(ctx) ||
        !serial(ctx,ctx.stream()) || !query_layout(q) ||
        !ggml_is_contiguous(dst) || dst->type!=GGML_TYPE_F32 ||
        dst->ne[0]!=d || dst->ne[1]!=32 || dst->ne[2]!=q_rows || dst->ne[3]!=1 ||
        ggml_flash_attn_ext_get_prec(dst)!=GGML_PREC_F32 ||
        mask->ne[0]!=k->ne[1] || mask->ne[1]!=q_rows || !ggml_is_contiguous(mask))
        return false;
    for (int i : {1,2,4,5,6})
        if (ggml_get_op_params_i32(dst,i)) return false;
    for (int i=4;i<GGML_MAX_SRC;++i)
        if (dst->src[i]) return false;
    for (auto *t : {k,v})
        if (t->ne[3]!=1 || t->nb[0]!=2 || t->nb[1]!=row_bytes ||
            t->nb[2]<row_bytes*t->ne[1] || t->nb[2]>INT32_MAX) return false;
    for (auto *t : {q,k,v,mask,static_cast<const ggml_tensor*>(dst)})
        if (!owns(t,ctx.device)) return false;
    return true;
}
}

__attribute__((visibility("hidden"))) void w3_cert(ggml_backend_cuda_context &ctx,ggml_tensor *dst) {
    static const bool enabled=[]{
        const char *v=getenv("MUSE_VDIRECT_510");
        return v && !strcmp(v,"1");
    }();
    if (!enabled || !eligible(ctx,dst)) return cert_fallback(ctx,dst);
    if (!w3_v510_launch<d,group_q,group_heads,half2,half2>(
        ctx,dst,tuned_kernel(),threads/wave_size,dyn_lds,k_tile,true,true,true,false,wave_size,false))
        return cert_fallback(ctx,dst);
    static thread_local int64_t last_k=0;
    const auto k=dst->src[1]->ne[1];
    if (last_k!=k) {
        fprintf(stderr,"[vd510-hit] q=510 k=%ld\n",long(k));
        last_k=k;
    }
}
