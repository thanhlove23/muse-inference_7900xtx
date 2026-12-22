#pragma once
// Included immediately after fusion.h. Specialized for two F32 contiguous
// vectorized RMS reductions, each with its own epsilon and reduction storage.
namespace r3_norm {
constexpr int HIDDEN = 6656;
constexpr int BLOCK_SIZE = 1024;
constexpr int MAX_ROWS = 1024;
constexpr int VECTOR_WIDTH = sizeof(float4) / sizeof(float);
constexpr int ITEMS_PER_THREAD = (HIDDEN / VECTOR_WIDTH + BLOCK_SIZE - 1) / BLOCK_SIZE;
constexpr int SCRATCH_SIZE = BLOCK_SIZE / 32; // RDNA3 wave32
static_assert(HIDDEN % VECTOR_WIDTH == 0);

static __global__ __launch_bounds__(BLOCK_SIZE) void pair_kernel(
    const float4 *x,const float4 *skip,const float4 *w0,const float4 *w1,
    float4 *res,float4 *dst,float eps0,float eps1) {
    __shared__ float scratch0[SCRATCH_SIZE],scratch1[SCRATCH_SIZE];
    constexpr int W=HIDDEN/VECTOR_WIDTH;
    const int row=blockIdx.x*W;
    float4 v[ITEMS_PER_THREAD];
    float sum=0;
    #pragma unroll
    for(int k=0;k<ITEMS_PER_THREAD;k++){
        int j=threadIdx.x+k*BLOCK_SIZE;
        if(j<W){
            float4 a=x[row+j]; v[k]=a;
            sum+=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
        }
    }
    float scale=rsqrtf(block_reduce<block_reduce_method::SUM,BLOCK_SIZE>(sum,scratch0)/HIDDEN+eps0);
    sum=0;
    #pragma unroll
    for(int k=0;k<ITEMS_PER_THREAD;k++){
        int j=threadIdx.x+k*BLOCK_SIZE;
        if(j<W){
            float4 a=v[k], b=w0[j], c=skip[row+j];
            a=make_float4(scale*a.x,scale*a.y,scale*a.z,scale*a.w);
            a.x*=b.x; a.y*=b.y; a.z*=b.z; a.w*=b.w;
            a.x+=c.x; a.y+=c.y; a.z+=c.z; a.w+=c.w;
            v[k]=a; res[row+j]=a;
            sum+=a.x*a.x+a.y*a.y+a.z*a.z+a.w*a.w;
        }
    }
    scale=rsqrtf(block_reduce<block_reduce_method::SUM,BLOCK_SIZE>(sum,scratch1)/HIDDEN+eps1);
    #pragma unroll
    for(int k=0;k<ITEMS_PER_THREAD;k++){
        int j=threadIdx.x+k*BLOCK_SIZE;
        if(j<W){
            float4 a=v[k], b=w1[j];
            dst[row+j]=make_float4(scale*a.x*b.x,scale*a.y*b.y,scale*a.z*b.z,scale*a.w*b.w);
        }
    }
}
static bool try_pair(ggml_backend_cuda_context *ctx,ggml_cgraph *g,int i){
    static const bool enabled=[](){
        auto a=getenv("MUSE_R3_NORM_PAIR"), b=getenv("GGML_CUDA_DISABLE_GRAPHS");
        return a && b && !strcmp(a,"1") && !strcmp(b,"1");
    }();
    if(!enabled || i+4>=g->n_nodes || ctx->curr_stream_no!=0 ||
       !ctx->stream_context().concurrent_events.empty() ||
       ggml_cuda_info().devices[ctx->device].cc!=GGML_CUDA_CC_RDNA3) return false;
    auto n=g->nodes+i;
    if(n[0]->ne[0]!=HIDDEN || !ggml_can_fuse_subgraph(g,i,
         {GGML_OP_RMS_NORM,GGML_OP_MUL,GGML_OP_ADD,GGML_OP_RMS_NORM,GGML_OP_MUL},{i+2,i+4})) return false;
    auto x=n[0]->src[0], a=n[2], y=n[4];
    if(!x || n[1]->src[0]!=n[0] || n[3]->src[0]!=a || y->src[0]!=n[3])return false;
    auto skip=a->src[0]==n[1]?a->src[1]:a->src[1]==n[1]?a->src[0]:nullptr;
    auto w0=n[1]->src[1],w1=y->src[1];
    const int64_t rows=x->ne[1];
    if(rows<1 || rows>MAX_ROWS)return false;
    auto valid=[&](const ggml_tensor *t,int64_t m){
        return t && t->type==GGML_TYPE_F32 && t->ne[0]==HIDDEN && t->ne[1]==m &&
            t->ne[2]==1 && t->ne[3]==1 && ggml_is_contiguous(t) &&
            t->data && !(uintptr_t(t->data)&15) && t->buffer &&
            t->buffer->buft==ggml_backend_cuda_buffer_type(ctx->device);
    };
    for(int j=0;j<5;j++){
        if(!valid(n[j],rows) || !(n[j]->flags&GGML_TENSOR_FLAG_COMPUTE) ||
            ((j!=2 && j!=4) && (n[j]->flags&GGML_TENSOR_FLAG_OUTPUT)))return false;
    }
    if(!valid(x,rows)||!valid(skip,rows)||!valid(w0,1)||!valid(w1,1))return false;
    for(auto t:{x,skip,w0,w1})for(int j=0;j<5;j++)if(t==n[j])return false;
    auto overlaps=[](const ggml_tensor *p,const ggml_tensor *q){
        uintptr_t u=uintptr_t(p->data),v=uintptr_t(q->data);
        return u<=v?v-u<ggml_nbytes(p):u-v<ggml_nbytes(q);
    };
    if(overlaps(a,y))return false;
    // Only the observed exact in-place pair. Each thread reads its own aligned
    // float4 before storing and no other thread consumes those addresses.
    for(auto t:{w0,w1})if(overlaps(a,t)||overlaps(y,t))return false;
    bool inplace=a->data==skip->data && y->data==x->data;
    if(!inplace && (overlaps(a,x)||overlaps(a,skip)||overlaps(y,x)||overlaps(y,skip)))return false;
    float e0=ggml_get_op_params_f32(n[0],0),e1=ggml_get_op_params_f32(n[3],0);
    if(!(e0>0 && e0<1 && e1>0 && e1<1))return false;
    hipStreamCaptureStatus status;
    if(hipStreamIsCapturing(ctx->stream(),&status)!=hipSuccess || status!=hipStreamCaptureStatusNone)return false;
    auto ptr=[](ggml_tensor *t){return static_cast<float4*>(t->data);};
    pair_kernel<<<rows,BLOCK_SIZE,0,ctx->stream()>>>(ptr(x),ptr(skip),ptr(w0),ptr(w1),ptr(a),ptr(y),e0,e1);
    CUDA_CHECK(hipGetLastError()); { static const int seen=fprintf(stderr,"[port-hit] norm\n"); (void)seen; }
    return true;
}
}
