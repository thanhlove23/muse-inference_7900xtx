// Private instantiations. Keep the original WMMA code objects in the link.
#define MUSE_SKIP_BUILD
#define flash_attn_ext_f16 muse_skip_kernel
#define flash_attn_ext_f16_process_tile muse_skip_tile
#define launch_fattn muse_skip_launch
#define ggml_cuda_flash_attn_ext_mma_f16_case muse_skip_case
#include "mask.h"
#include "private/fattn-mma-f16.cuh"
DECL_FATTN_MMA_F16_CASE(128,128,32,2,GGML_TYPE_F16,GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128,128,16,4,GGML_TYPE_F16,GGML_TYPE_F16);
DECL_FATTN_MMA_F16_CASE(128,128,8,8,GGML_TYPE_F16,GGML_TYPE_F16);
__attribute__((visibility("hidden")))
void muse_skip(ggml_backend_cuda_context &ctx, ggml_tensor *dst, int g) {
    if (g==2) muse_skip_case<128,128,32,2>(ctx,dst);
    else if (g==4) muse_skip_case<128,128,16,4>(ctx,dst);
    else muse_skip_case<128,128,8,8>(ctx,dst);
}

#undef ggml_cuda_flash_attn_ext_mma_f16_case
#include "fa_policy.h"
#include "fattn.cuh"
static_assert(FATTN_KQ_STRIDE == 256);

extern "C" __attribute__((visibility("hidden")))
void muse_r5_fattn(ggml_backend_cuda_context &, ggml_tensor *);
template<int DKQ,int DV,int N,int G,ggml_type K,ggml_type V>
void ggml_cuda_flash_attn_ext_mma_f16_case(ggml_backend_cuda_context &, ggml_tensor *);

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context &ctx, ggml_tensor *dst) {
    const auto *q = dst->src[0], *k = dst->src[1], *v = dst->src[2], *mask = dst->src[3];
    if (q->ne[1] < 510) return muse_r5_fattn(ctx,dst);
    static const int mode = fa_mode(), threshold = fa_min();
    static const bool skip = fa_skip();
    if (!mode && !skip) return muse_r5_fattn(ctx,dst);
    float bias;
    memcpy(&bias, (const float *)dst->op_params+1, sizeof bias);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3_0(cc) || !amd_wmma_available(cc) ||
        q->ne[0]!=128 || k->ne[0]!=128 || v->ne[0]!=128 || q->ne[3]!=1 ||
        q->ne[2]!=32 || k->ne[2]!=2 || v->ne[2]!=2 || k->ne[1]!=v->ne[1] ||
        k->type!=GGML_TYPE_F16 || v->type!=GGML_TYPE_F16 || dst->src[5] ||
        !mask || mask->type!=GGML_TYPE_F16 || mask->ne[2]!=1 || bias!=0 ||
        mask->ne[0]<k->ne[1] || mask->ne[1]<q->ne[1] ||
        !fa_aligned(k->ne[1]) || ggml_flash_attn_ext_has_indexed_bias(dst))
        return muse_r5_fattn(ctx,dst);
    for (auto *t : {q,k,v,mask})
        for (int i=1;i<GGML_MAX_DIMS;++i)
            if (t->nb[i]%16) return muse_r5_fattn(ctx,dst);
    const int g = fa_group(mode,threshold,q->ne[1],k->ne[1]);
    if (!g || (!skip && !fa_scan_safe(q->ne[1]))) return muse_r5_fattn(ctx,dst);
    ggml_cuda_set_device(ctx.device);
    if (skip) return muse_skip(ctx,dst,g);
    if (g==2) return ggml_cuda_flash_attn_ext_mma_f16_case<128,128,32,2,GGML_TYPE_F16,GGML_TYPE_F16>(ctx,dst);
    if (g==4) return ggml_cuda_flash_attn_ext_mma_f16_case<128,128,16,4,GGML_TYPE_F16,GGML_TYPE_F16>(ctx,dst);
    if (g==8) return ggml_cuda_flash_attn_ext_mma_f16_case<128,128,8,8,GGML_TYPE_F16,GGML_TYPE_F16>(ctx,dst);
    return muse_r5_fattn(ctx,dst);
}
