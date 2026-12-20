#pragma once
#include <dlfcn.h>
#include <hipblaslt/hipblaslt.h>
struct LtApi {
#define LT_FUNCTIONS(F) F(Create) F(Destroy) F(MatmulDescCreate) F(MatmulDescDestroy) \
    F(MatmulDescSetAttribute) F(MatrixLayoutCreate) F(MatrixLayoutDestroy) \
    F(MatmulPreferenceCreate) F(MatmulPreferenceDestroy) F(MatmulPreferenceSetAttribute) \
    F(MatmulAlgoGetHeuristic) F(Matmul)
#define FIELD(name) decltype(&hipblasLt##name) name{};
    LT_FUNCTIONS(FIELD)
#undef FIELD
    bool load(bool absolute=false) {
        constexpr int flags=RTLD_LAZY|RTLD_LOCAL;
        void *lib=absolute ? nullptr : dlopen("libhipblaslt.so.1",flags);
        if (!lib) lib=dlopen("/opt/rocm/lib/libhipblaslt.so.1",flags);
        if (!lib) return false;
#define LOAD(name) if (!(name=reinterpret_cast<decltype(name)>(dlsym(lib,"hipblasLt" #name)))) return false;
        LT_FUNCTIONS(LOAD)
#undef LOAD
#undef LT_FUNCTIONS
        return true;
    }
};
