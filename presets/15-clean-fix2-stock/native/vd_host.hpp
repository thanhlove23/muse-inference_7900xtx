#pragma once
#include "vd_request.hpp"
#include <ggml-backend.h>
#include <ggml.h>
#include <dlfcn.h>
#include <initializer_list>
#include <sys/stat.h>
#include <stdexcept>

namespace w3vd {
struct Module {
    void *handle=nullptr;
    const Api *api=nullptr;
    ~Module() { if (handle) dlclose(handle); }
    Module()=default;
    Module(const Module&)=delete;
    Module& operator=(const Module&)=delete;

    void load(ggml_backend_dev_t dev) {
        const char *path=std::getenv("MUSE_W3_VD_HIP_PATH");
        const auto reg=ggml_backend_dev_backend_reg(dev);
        // Resolve only from the DSO already owning this real ROCm registry.
        const auto anchor=ggml_backend_reg_get_proc_address(reg,"ggml_backend_get_features");
        Dl_info source{}, symbols{};
        struct stat actual{}, intended{};
        if (!path || *path!='/' || !anchor || !dladdr(anchor,&source) || !source.dli_fname ||
            ::stat(path,&intended) || ::stat(source.dli_fname,&actual) ||
            actual.st_dev!=intended.st_dev || actual.st_ino!=intended.st_ino)
            throw std::runtime_error("r3-vd: active backend is not the pinned private DSO");
        handle=dlopen(source.dli_fname,RTLD_NOW|RTLD_LOCAL|RTLD_NOLOAD);
        if (!handle) throw std::runtime_error("r3-vd: the pinned HIP backend is not resident");
        void *symbol=dlsym(handle,"muse_w3_model_vd_api_v2");
        if (!symbol || !dladdr(symbol,&symbols) || source.dli_fbase!=symbols.dli_fbase)
            throw std::runtime_error("r3-vd: exact loaded HIP ABI missing");
        api=reinterpret_cast<GetApi>(symbol)();
        if (!api || !dladdr(api,&symbols) || source.dli_fbase!=symbols.dli_fbase ||
            api->version!=abi_version || api->size!=sizeof(Api) ||
            api->binding_size!=sizeof(Binding) || api->counts_size!=sizeof(Counts) ||
            !api->inspect || !api->begin || !api->end)
            throw std::runtime_error("r3-vd: HIP ABI identity/version/size");
        for (const void *fn:{reinterpret_cast<const void*>(api->inspect),
                             reinterpret_cast<const void*>(api->begin),
                             reinterpret_cast<const void*>(api->end)})
            if (!dladdr(fn,&symbols) || source.dli_fbase!=symbols.dli_fbase)
                throw std::runtime_error("r3-vd: HIP callback origin mismatch");
    }
};
inline void drain(ggml_backend_sched_t scheduler) noexcept {
    if (scheduler) ggml_backend_sched_synchronize(scheduler);
}
struct GraphScope {
    const Api& api;
    const Binding& binding;
    Endpoint& stats;
    ggml_backend_sched_t scheduler;
    bool active;
    GraphScope(const Api& a,const Binding& b, Endpoint& t,ggml_backend_sched_t graph_sched)
        : api(a),binding(b),stats(t),scheduler(graph_sched),active(a.begin(&b)) {
        if (active) ++stats.bound;
    }
    ~GraphScope() { finish(false); }
    GraphScope(const GraphScope&)=delete;
    GraphScope& operator=(const GraphScope&)=delete;
    void finish(bool ran) noexcept {
        if (!active) return;
        active=false;
        const auto c=api.end(&binding,ran);
        if (!ran) drain(scheduler); // FA + any original copies/uploads before reset/free.
        else ++stats.drained;       // synchronous scheduler already drained.
        stats.counts.seen+=c.seen; stats.counts.valid+=c.valid;
        stats.counts.old+=c.old; stats.counts.tuned+=c.tuned;
        stats.counts.declined+=c.declined; stats.counts.diag+=c.diag;
        stats.counts.packed+=c.packed;
    }
};
// A/B both reserve one standalone buffer, before any request; not galloc/pool temporaries.
inline ggml_backend_buffer_t reserve(ggml_backend_t backend,ggml_backend_dev_t dev) {
    std::size_t before=0, after=0, total=0;
    ggml_backend_dev_memory(dev,&before,&total);
    if (before < slab_bytes+reserve_bytes)
        throw std::runtime_error("r3-vd: startup reserve would pass protected floor");
    auto *buft=ggml_backend_get_default_buffer_type(backend);
    auto *buffer=ggml_backend_buft_alloc_buffer(buft,slab_bytes);
    if (!buffer) throw std::runtime_error("r3-vd: standalone 32MiB reserve failed");
    ggml_backend_dev_memory(dev,&after,&total);
    if (after<reserve_bytes || ggml_backend_buffer_get_type(buffer)!=buft ||
        ggml_backend_buffer_get_size(buffer)!=slab_bytes ||
        !ggml_backend_buffer_get_base(buffer) ||
        (reinterpret_cast<std::uintptr_t>(ggml_backend_buffer_get_base(buffer))%16)) {
        ggml_backend_buffer_free(buffer);
        throw std::runtime_error("r3-vd: reserved slab is not exact or free floor declined");
    }
    std::fprintf(stderr,"[r3-vd-start-v2] arm=%c reserve=%zu before_free=%zu after_free=%zu floor=%zu\n",
         mode()==1?'A':'B',slab_bytes,before,after,reserve_bytes);
    return buffer;
}
}
