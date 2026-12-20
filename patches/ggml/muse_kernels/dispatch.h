#pragma once
#include <cstdlib>
#include <cstring>
#include <cstdint>
namespace muse {
enum Mode { Base, Lt, K256, Decode16 };
inline Mode parse(const char *s) {
    if (!s || !*s) return K256;
    return s && !strcmp(s,"1a") ? Lt : s && !strcmp(s,"1b") ? K256 : Base;
}
inline long minimum(const char *s) {
    char *end;
    long m = s ? strtol(s,&end,10) : 64;
    return m > 64 && !*end ? m : 64;
}
inline bool eligible(Mode mode, long threshold, int64_t m, int64_t k, int64_t n,
                     bool rdna3, bool q4k, bool q8, bool fusion, bool fallback,
                     bool ids, bool flat, bool contiguous) {
    return (mode==Lt || mode==K256) && rdna3 && q4k && q8 && !fusion && !fallback && !ids &&
        flat && contiguous && m >= 64 && m >= threshold && k>0 && n>0 &&
        k%256==0 && n%128==0 && k<=INT32_MAX/m && n<=INT32_MAX/m && n<=INT32_MAX/k;
}
}

#include <algorithm>
#include <cassert>
namespace muse {
enum class DecodeMode { Off, Full, Hybrid };
enum class Kernel { None, KV_SINGLE, V2_PIPE, V3_N64, V3_N128, V4_NT, V4_N32, V4_DIRECT };
struct DecodePlan { Kernel kind; int parts; };
struct Decode {
    DecodeMode mode;
    long min_m, max_m, min_n, force_parts;
};
inline long number(const char *s, long fallback) {
    if (!s || !*s) return fallback;
    char *end;
    long v=strtol(s,&end,10);
    return *end ? fallback : v;
}
inline Decode decode_config(const char *enable,const char *lo,const char *hi,
                            const char *nmin,const char *parts=nullptr) {
    auto mode=(!enable || !*enable || !strcmp(enable,"1")) ? DecodeMode::Full :
              enable && !strcmp(enable,"2") ? DecodeMode::Hybrid : DecodeMode::Off;
    long m=std::clamp(number(lo,5),1L,16L);
    return {mode,m,std::clamp(number(hi,16),m,16L),
            std::max(1L,number(nmin,1024)),number(parts,0)};
}
inline long kv_mode() {
    static const long v=number(getenv("MUSE_DECODE_KV256"),1);
    return v>=1 && v<=3 ? v : 0;
}
inline int ffn_mode() {
    static const long v=number(getenv("MUSE_DECODE_FFN_V4"),0);
    return v>=1 && v<=5 ? int(v) : 0;
}
inline DecodePlan decode_plan(DecodeMode mode,int64_t n,int64_t k,long force=0) {
    const auto b=k/256;
    if (mode==DecodeMode::Off || b<1 || n<1 ||
        (mode==DecodeMode::Hybrid && n>=16384 && n<65536)) return {Kernel::None,1};
    if (n==256 && k==6656) {
        static const long p=number(getenv("MUSE_DECODE_KV_PARTS"),26);
        switch (kv_mode()) {
            case 1: return {Kernel::KV_SINGLE,1};
            case 2: return {Kernel::V3_N64,p==13?13:26};
            case 3: return {Kernel::V2_PIPE,p==13?13:26};
            default: return {Kernel::None,1};
        }
    }
    if ((n==4096 && k==6656) || (n==6656 && k==4096)) {
        static const long q=number(getenv("MUSE_DECODE_QGO"),0);
        if (q==1 || q==2) return {Kernel::V3_N64,q==1?4:2};
        if (q==3) return {Kernel::V2_PIPE,8};
    }
    if ((n==19968 && k==6656) || (n==6656 && k==19968)) {
        switch (ffn_mode()) {
            case 1: return {Kernel::V3_N64,1};
            case 2: return {Kernel::V3_N128,n==6656?2:1};
            case 3: return {Kernel::V4_NT,1};
            case 4: return {Kernel::V4_N32,1};
            case 5: return {Kernel::V4_DIRECT,1};
        }
    }
    Kernel kind=n>=65536 ? Kernel::V3_N128 :
                (n>=16384 || k>=12288) ? Kernel::V3_N64 : Kernel::V2_PIPE;
    int p=n>=65536 ? 1 : n<16384 && b>=16 ? 4 : b>=8 ? 2 : 1;
    if ((force==1 || force==2 || force==4) && force<=b) p=int(force);
    assert(p>=1 && p<=b);
    return {kind,p};
}
inline bool eligible_decode(Decode d,int64_t m,int64_t k,int64_t n,
        bool rdna3,bool q4k,bool q8,bool fusion,bool ids,
        bool flat,bool contiguous,uintptr_t addresses) {
    // MMQ fallback for N%128==64 is valid here, including the lm_head tail.
    return d.mode!=DecodeMode::Off && rdna3 && q4k && q8 && !fusion && !ids &&
        flat && contiguous && !(addresses&15) && m>=1 && m>=d.min_m && m<=d.max_m &&
        m<=16 && k>0 && ((n==256 && k==6656) ? m>=5 : n>=d.min_n) && k%256==0 && n%64==0 &&
        k<=INT32_MAX/m && n<=INT32_MAX/m && n<=INT32_MAX/(k/256) &&
        decode_plan(d.mode,n,k,d.force_parts).kind!=Kernel::None;
}
}

namespace muse {
inline int fusion_parts(bool glu) {
    auto p=number(getenv(glu?"MUSE_FUSE_GLU_PARTS":"MUSE_FUSE_QGKV_PARTS"),2);
    return p>=1 && p<=26 ? int(p):2;
}
inline long glu_mode() {
    static const long mode=number(getenv("MUSE_FUSE_GLU"),0);
    return mode==1 || mode==2?mode:0;
}
inline bool fusion_enabled(bool glu) {
    static const bool g=glu_mode()!=0;
    static const bool q=number(getenv("MUSE_FUSE_QGKV"),0)==1;
    return glu?g:q;
}
}

namespace muse {
inline bool prefill_group(bool glu,int64_t m) {
    return m>=minimum(getenv("MUSE_PREFILL_MIN_M")) && m<=INT32_MAX/19968 &&
        parse(getenv("MUSE_PREFILL_MODE"))==K256 &&
        number(getenv(glu?"MUSE_PREFILL_FUSE_GLU":"MUSE_PREFILL_FUSE_QGKV"),0)==1;
}
inline bool group_enabled(bool glu,int64_t m) {
    return (m>=5 && m<=16 && fusion_enabled(glu)) || prefill_group(glu,m);
}
inline bool tile_option(const char *key) {
    return number(getenv("MUSE_PREFILL_OPT_TILES"),0)==1 && number(getenv(key),0)==1;
}
}
