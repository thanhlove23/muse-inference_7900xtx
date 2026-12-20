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
enum class Kernel { None, V2_PIPE, V3_N64, V3_N128 };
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
inline DecodePlan decode_plan(DecodeMode mode,int64_t n,int64_t k,long force=0) {
    const auto b=k/256;
    if (mode==DecodeMode::Off || b<1 || n<1 ||
        (mode==DecodeMode::Hybrid && n>=16384 && n<65536)) return {Kernel::None,1};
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
        m<=16 && k>0 && n>=d.min_n && k%256==0 && n%64==0 &&
        k<=INT32_MAX/m && n<=INT32_MAX/m && n<=INT32_MAX/(k/256) &&
        decode_plan(d.mode,n,k,d.force_parts).kind!=Kernel::None;
}
}
