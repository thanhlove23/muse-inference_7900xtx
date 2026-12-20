#include "uniform.h"
#include "lt.h"
#include "common.cuh"
#include "dispatch.h"
#include "q4k_to_f16.cuh"
#define DEVICE_LIB
#include "w4a8_k256.cuh"
#include "muse_decode_w4a16_v3.cuh"
#include "ggml-backend-impl.h"
#include <mutex>
#include <map>
#include <unordered_map>

extern "C" __global__ void muse_q4k_check_uniform_kernel(const uint8_t* w, size_t nblocks,
                                                         int* non_uniform_flag) {
    size_t i = blockIdx.x*256 + threadIdx.x;
    if (i >= nblocks) return;
    if (nonuniform_scales(w+144*i+4)) atomicExch(non_uniform_flag,1);
}

namespace {
struct WeightKey {
    const void *data;
    int64_t k,n;
    ggml_backend_buffer_t buffer;
    size_t size;
    const void *context;
    bool operator==(const WeightKey &o) const {
        return data==o.data && k==o.k && n==o.n && buffer==o.buffer &&
               size==o.size && context==o.context;
    }
    struct Hash {
        size_t operator()(const WeightKey &a) const {
            return (uintptr_t(a.data)>>4) ^ uintptr_t(a.buffer) ^ (size_t(a.k)<<16) ^ a.n ^
                   a.size ^ uintptr_t(a.context);
        }
    };
};
// One immutable model per worker. Clear before unloading weights or disable
// caching for reloads, since the allocator can reuse every key field.
std::mutex mutex;
std::unordered_map<WeightKey,bool,WeightKey::Hash> cache;
extern "C" __attribute__((visibility("hidden"))) void muse_uniform_cache_clear() {
    std::lock_guard<std::mutex> lock(mutex);
    cache.clear();
}
bool uniform(ggml_cuda_pool &pool, const ggml_tensor *w, hipStream_t stream, bool capturing) {
    const char *option=getenv("MUSE_UNIFORM_CACHE");
    // ggml_backend_buffer_get_size returns buffer->size. Avoid a new ABI import.
    WeightKey key{w->data,w->ne[0],w->ne[1],w->buffer,
                  w->buffer ? w->buffer->size : 0, w->buffer ? w->buffer->context : nullptr};
    bool stable=(!option || strcmp(option,"0")) && w->buffer &&
                ggml_backend_buffer_get_usage(w->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    std::unique_lock<std::mutex> lock(mutex,std::defer_lock);
    if (stable) {
        lock.lock();
        auto it=cache.find(key);
        if (it!=cache.end()) return it->second;
    }
    if (capturing) return false;
    size_t count=key.k*key.n/256;
    ggml_cuda_pool_alloc<int> flag(pool,1);
    int bad=1;
    CUDA_CHECK(hipMemsetAsync(flag.get(),0,sizeof(int),stream));
    muse_q4k_check_uniform_kernel<<<(count+255)/256,256,0,stream>>>(
        static_cast<const uint8_t*>(key.data),count,flag.get());
    CUDA_CHECK(hipGetLastError());
    CUDA_CHECK(hipMemcpyAsync(&bad,flag.get(),sizeof(int),hipMemcpyDeviceToHost,stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    if (stable) cache.emplace(key,!bad);
    return !bad;
}

constexpr size_t budget=32u<<20;
struct Plan {
    LtApi &api;
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t w{},a{},y{};
    hipblasLtMatmulPreference_t pref{};
    hipblasLtMatmulHeuristicResult_t best{};
    bool ready=false;
    explicit Plan(LtApi &api):api(api){}
    ~Plan() {
        if (pref) api.MatmulPreferenceDestroy(pref);
        for (auto d:{w,a,y}) if (d) api.MatrixLayoutDestroy(d);
        if (op) api.MatmulDescDestroy(op);
    }
    void init(hipblasLtHandle_t handle,int m,int k,int n) {
        int count=0;
        hipblasLtMatmulHeuristicResult_t algos[16]{};
#define CHECK(expr) if ((expr)!=HIPBLAS_STATUS_SUCCESS) return
        CHECK(api.MatmulDescCreate(&op,HIPBLAS_COMPUTE_32F,HIP_R_32F));
        hipblasOperation_t t=HIPBLAS_OP_T,id=HIPBLAS_OP_N;
        CHECK(api.MatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSA,&t,sizeof t));
        CHECK(api.MatmulDescSetAttribute(op,HIPBLASLT_MATMUL_DESC_TRANSB,&id,sizeof id));
        // Column-major Y[N,M] = transpose(W[K,N]) * A[K,M].
        CHECK(api.MatrixLayoutCreate(&w,HIP_R_16F,k,n,k));
        CHECK(api.MatrixLayoutCreate(&a,HIP_R_16F,k,m,k));
        CHECK(api.MatrixLayoutCreate(&y,HIP_R_16F,n,m,n));
        CHECK(api.MatmulPreferenceCreate(&pref));
        uint64_t bytes=budget;
        CHECK(api.MatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &bytes,sizeof bytes));
        CHECK(api.MatmulAlgoGetHeuristic(handle,op,w,a,y,y,pref,16,algos,&count));
#undef CHECK
        if (count && algos[0].state==HIPBLAS_STATUS_SUCCESS && algos[0].workspaceSize<=budget) {
            best=algos[0];
            ready=true;
        }
    }
};
struct Device {
    LtApi api;
    hipblasLtHandle_t handle{};
    std::map<std::tuple<int,int,int>,Plan> plans;
    Device() {
        if (api.load() && api.Create(&handle)!=HIPBLAS_STATUS_SUCCESS) handle=nullptr;
    }
    ~Device() {
        plans.clear();
        if (handle) api.Destroy(handle);
    }
};
bool run_lt(ggml_backend_cuda_context &ctx, const uint4 *raw, const float *x, float *out,
            int m,int k,int n,bool fast,hipStream_t stream) {
    static std::mutex mutex;
    static std::map<int,Device> devices;
    std::lock_guard<std::mutex> lock(mutex);
    auto &d=devices[ctx.device];
    if (!d.handle) return false;
    auto [it,fresh]=d.plans.try_emplace(std::make_tuple(m,k,n),d.api);
    auto &p=it->second;
    if (fresh) p.init(d.handle,m,k,n);
    if (!p.ready) return false;
    auto &pool=ctx.pool();
    ggml_cuda_pool_alloc<uint4> w(pool,k*n/8);
    ggml_cuda_pool_alloc<uint2> a(pool,m*k/4),y(pool,m*n/4);
    ggml_cuda_pool_alloc<char> scratch(pool);
    size_t bytes=p.best.workspaceSize;
    if (bytes) scratch.alloc(bytes);
    unsigned blocks=k*n/256;
    if (fast) dequant_q4k_uniform_to_f16<<<(blocks+7)/8,256,0,stream>>>(raw,w.get(),blocks);
    else dequant_q4k_general_to_f16<<<(blocks+7)/8,256,0,stream>>>(raw,w.get(),blocks);
    f32_to_f16_vec<<<(m*k+1023u)/1024,256,0,stream>>>(reinterpret_cast<const float4*>(x),a.get(),m*k/4);
    CUDA_CHECK(hipGetLastError());
    const float one=1,zero=0;
    if (d.api.Matmul(d.handle,p.op,&one,w.get(),p.w,a.get(),p.a,&zero,y.get(),p.y,
                     y.get(),p.y,&p.best.algo,scratch.get(),bytes,stream)!=HIPBLAS_STATUS_SUCCESS)
        return false;
    f16_to_f32_vec<<<(m*n+1023u)/1024,256,0,stream>>>(y.get(),reinterpret_cast<float4*>(out),m*n/4);
    return true;
}
}

static void p4_tile(const I4 *x,const float2 *a,const Q4 *w,float *y,int m,int n,int k,hipStream_t stream) {
    bool down=m>=64 && k==19968 && n==6656 && muse::tile_option("MUSE_PREFILL_DOWN_SPLIT");
    bool kv=m>=64 && k==6656 && n==256 && muse::tile_option("MUSE_PREFILL_KV_TILE");
    bool pf=m>=64 && muse::tile_option("MUSE_PREFILL_PREFETCH");
    int tile=down?64:kv?32:128;
    dim3 grid(8*(n/tile),(m+511)/512);
    if(down) p4_down64<<<grid,128,0,stream>>>(x,a,w,y,m,n,k/256);
    else if(kv) p4_kv32<<<grid,128,0,stream>>>(x,a,w,y,m,n,k/256);
    else if(pf) p4_ahead<<<grid,128,0,stream>>>(x,a,w,y,m,n,k/256);
    else tile64x128_k64<<<grid,128,0,stream>>>(x,a,w,y,m,n,k/256);
    CUDA_CHECK(hipGetLastError());
    if(down || kv || pf) {
        static std::once_flag seen[3];
        std::call_once(seen[down?0:kv?1:2],[&]{
            fprintf(stderr,"[muse-prefill-fuse] %s=1 M=%d\n",down?"down":kv?"kv":"prefetch",m);
        });
    }
}

bool muse_run(ggml_backend_cuda_context &ctx,muse::Mode mode,const ggml_tensor *w,
              const float *x,float *out,int m,hipStream_t stream,muse::Decode d) {
    if ((uintptr_t(w->data)|uintptr_t(x)|uintptr_t(out))&15) return false;
    int k=w->ne[0],n=w->ne[1];
    hipStreamCaptureStatus cap;
    CUDA_CHECK(hipStreamIsCapturing(stream,&cap));
    bool fast=uniform(ctx.pool(),w,stream,cap!=hipStreamCaptureStatusNone);
    if (mode==muse::Decode16) {
        if (!fast) return false;
        const auto plan=muse::decode_plan(d.mode,n,k,d.force_parts);
        const auto kind=plan.kind;
        const int parts=plan.parts;
        if (kind==muse::Kernel::None) return false;
        const bool kv=n==256 && k==6656;
        const bool qgo=(n==4096 && k==6656) || (n==6656 && k==4096);
        if (kv || qgo) {
            static std::once_flag kv_seen,qgo_seen;
            std::call_once(kv?kv_seen:qgo_seen,[&] {
                const char *name=kind==muse::Kernel::KV_SINGLE?"single":
                                 kind==muse::Kernel::V3_N64?"v3":"v2";
                fprintf(stderr,"[muse-ab] %s %s P%d M%d K%d N%d\n",
                        kv?"kv":"qgo",name,parts,m,k,n);
            });
        }
        if (kind==muse::Kernel::KV_SINGLE) {
            if (m<5 || m>16 || n!=256 || k!=6656) return false;
            static const long rows=muse::number(getenv("MUSE_DECODE_KV_ROWS"),4);
            auto v=static_cast<const decode::Block*>(w->data);
            if (rows==16) decode::kv256_w4a16_single<16><<<16,256,0,stream>>>(x,v,out,m);
            else if (rows==8) decode::kv256_w4a16_single<8><<<32,256,0,stream>>>(x,v,out,m);
            else decode::kv256_w4a16_single<4><<<64,256,0,stream>>>(x,v,out,m);
            CUDA_CHECK(hipGetLastError());
            return true;
        }
        int b=k/256;
        GGML_ASSERT(parts>=1 && parts<=b);
        auto weights=static_cast<const decode::Block*>(w->data);
        if ((n==19968 && k==6656) || (n==6656 && k==19968)) {
            static std::once_flag gate_up,down;
            std::call_once(n==6656?down:gate_up,[&] {
                fprintf(stderr,"[muse-ab] ffn %d N%d P%d\n",muse::ffn_mode(),n,parts);
            });
        }
        if (kind==muse::Kernel::V4_DIRECT) {
            decode::wmma_v4_direct<<<n/16,32,0,stream>>>(x,weights,out,m,n,b);
            CUDA_CHECK(hipGetLastError());
            return true;
        }
        size_t size=size_t(m)*n;
        auto &pool=ctx.pool();
        ggml_cuda_pool_alloc<decode::H> h(pool,size_t(b)*256);
        ggml_cuda_pool_alloc<float> sums(pool,size_t(b)*16), partial(pool);
        if (parts>1) partial.alloc(size*parts);
        decode::pack_a_wmma<<<b,128,0,stream>>>(x,h.get(),sums.get(),m,b);
        CUDA_CHECK(hipGetLastError());
        auto y=parts>1 ? partial.get() : out;
        const dim3 grid(n/64,1,parts);
        static std::once_flag v2,n64,n128;
        auto log_kind=[&](std::once_flag &once,const char *label) {
            std::call_once(once,[&] {
                fprintf(stderr,"[muse-decode] kind=%s mode=%d M=%d K=%d N=%d parts=%d uniform=%d\n",
                        label,int(d.mode),m,k,n,parts,fast);
            });
        };
        if (kind==muse::Kernel::V4_N32) {
            decode::wmma_v4_n32<<<n/32,64,0,stream>>>(h.get(),sums.get(),weights,y,m,n,b);
        } else if (kind==muse::Kernel::V4_NT) {
            decode::wmma_v4_nt<<<grid,128,0,stream>>>(h.get(),sums.get(),weights,y,m,n,b);
        } else if (kind==muse::Kernel::V3_N128) {
            decode::wmma_v3_coal_n128<<<dim3((n+127)/128,1,parts),128,0,stream>>>(h.get(),sums.get(),weights,y,m,n,b);
        } else if (kind==muse::Kernel::V3_N64) {
            decode::wmma_v3_coal_n64<<<grid,128,0,stream>>>(h.get(),sums.get(),weights,y,m,n,b);
        } else {
            decode::wmma_v2_pipe<false><<<grid,128,0,stream>>>(h.get(),sums.get(),weights,y,m,n,b);
        }
        CUDA_CHECK(hipGetLastError());
        if (parts>1) {
            decode::reduce_parts<<<(size+1023)/1024,256,0,stream>>>(
                reinterpret_cast<const float4*>(partial.get()),reinterpret_cast<float4*>(out),size/4,parts);
            CUDA_CHECK(hipGetLastError());
        }
        if (kind==muse::Kernel::V3_N128) log_kind(n128,"v3n128");
        else if (kind==muse::Kernel::V3_N64) log_kind(n64,"v3n64");
        else if (kind==muse::Kernel::V2_PIPE) log_kind(v2,"v2");
        return true;
    }
    if (mode==muse::K256) {
        if (!fast) return false;
        int blocks=m*(k/256);
        ggml_cuda_pool_alloc<int8_t> q(ctx.pool(),m*k);
        ggml_cuda_pool_alloc<float2> meta(ctx.pool(),blocks);
        quantize_a8_k256<<<(blocks+3)/4,128,0,stream>>>(x,q.get(),meta.get(),blocks);
        p4_tile(reinterpret_cast<I4*>(q.get()),meta.get(),static_cast<const Q4*>(w->data),out,m,n,k,stream);
    } else if (!run_lt(ctx,static_cast<const uint4*>(w->data),x,out,m,k,n,fast,stream)) return false;
    CUDA_CHECK(hipGetLastError());
    static std::once_flag once;
    std::call_once(once,[=] {
        fprintf(stderr,"[muse-prefill] mode=%s M=%d K=%d N=%d uniform=%d\n",
                mode==muse::Lt?"1a":"1b",m,k,n,fast);
    });
    return true;
}

bool muse_launch_group(ggml_backend_cuda_context &ctx,ggml_tensor **nodes,bool glu,int parts) {
    auto stream=ctx.stream();
    hipStreamCaptureStatus cap;
    CUDA_CHECK(hipStreamIsCapturing(stream,&cap));
    auto &pool=ctx.pool();
    decode::Segments seg{};
    for(int j=0;j<(glu?2:4);j++) {
        auto w=nodes[j]->src[0];
        if(!uniform(pool,w,stream,cap!=hipStreamCaptureStatusNone)) return false;
        seg.w[j]=static_cast<const decode::Block*>(w->data);
        seg.dst[j]=static_cast<float*>(nodes[j]->data);
    }
    auto x=nodes[0]->src[1];
    int m=x->ne[1],size=m*19968;
    if(m>=64) {
        ggml_cuda_pool_alloc<int8_t> q(pool,m*6656);
        ggml_cuda_pool_alloc<float2> meta(pool,m*26);
        quantize_a8_k256<<<(m*26+3)/4,128,0,stream>>>(static_cast<const float*>(x->data),q.get(),meta.get(),m*26);
        CUDA_CHECK(hipGetLastError());
        auto a=reinterpret_cast<const I4*>(q.get());
        P4Segments group{};
        for(int j=0;j<(glu?2:4);j++) {
            group.w[j]=static_cast<const Q4*>(nodes[j]->src[0]->data);
            group.y[j]=seg.dst[j];
            if(glu) p4_tile(a,meta.get(),group.w[j],group.y[j],m,19968,6656,stream);
        }
        if(!glu) {
            dim3 grid(8*68,(m+511)/512);
            if(muse::tile_option("MUSE_PREFILL_PREFETCH"))
                p4_qgkv<true><<<grid,128,0,stream>>>(a,meta.get(),group,m);
            else p4_qgkv<false><<<grid,128,0,stream>>>(a,meta.get(),group,m);
            CUDA_CHECK(hipGetLastError());
        }
        return true;
    }
    bool correct=glu && muse::glu_mode()==1;
    ggml_cuda_pool_alloc<decode::H> h(pool,(correct?2:1)*26*256);
    ggml_cuda_pool_alloc<float> sums(pool,26*16),p(pool);
    if(parts>1) p.alloc((glu?2*size:8704*m)*parts);
    if(correct) decode::pack_a_corrected<<<26,128,0,stream>>>(static_cast<float*>(x->data),h.get(),sums.get(),m,26);
    else decode::pack_a_wmma<<<26,128,0,stream>>>(static_cast<float*>(x->data),h.get(),sums.get(),m,26);
    CUDA_CHECK(hipGetLastError());
    if(!glu) {
        decode::wmma_v3_qgkv<<<dim3(136,1,parts),128,0,stream>>>(h.get(),sums.get(),seg,parts>1?p.get():nullptr,m);
        CUDA_CHECK(hipGetLastError());
        if(parts>1) decode::reduce_parts_qgkv<<<34*m,256,0,stream>>>(seg,p.get(),m,parts);
    } else {
        auto dst=static_cast<float*>(nodes[2]->data);
        if(parts==1) {
            if(correct) decode::wmma_glu_direct<true><<<312,128,0,stream>>>(h.get(),sums.get(),seg.w[0],seg.w[1],dst,m);
            else decode::wmma_glu_direct<false><<<312,128,0,stream>>>(h.get(),sums.get(),seg.w[0],seg.w[1],dst,m);
        } else {
            for(int j=0;j<2;j++) {
                if(correct) decode::wmma_glu_corrected<<<dim3(312,1,parts),128,0,stream>>>(
                    h.get(),sums.get(),seg.w[j],p.get()+j*size*parts,m);
                else decode::wmma_v3_coal_n64<<<dim3(312,1,parts),128,0,stream>>>(
                    h.get(),sums.get(),seg.w[j],p.get()+j*size*parts,m,19968,26);
                CUDA_CHECK(hipGetLastError());
            }
            decode::reduce_parts_glu<<<size/256,256,0,stream>>>(p.get(),dst,size,parts);
        }
    }
    CUDA_CHECK(hipGetLastError());
    return true;
}
