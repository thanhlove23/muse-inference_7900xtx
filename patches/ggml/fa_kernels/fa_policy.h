#pragma once
#include <cstdlib>
#include <cstring>

static inline int fa_mode() {
    const char *s = getenv("MUSE_FA_MODE");
    return s && *s >= '1' && *s <= '3' && !s[1] ? *s-'0' : 0;
}
static inline int fa_min() {
    const char *s = getenv("MUSE_FA_MIN_KV");
    int v = 0;
    if (s) for (; *s; ++s) {
        if (*s < '0' || *s > '9' || v > (2147483647-(*s-'0'))/10) return 32768;
        v = 10*v + (*s-'0');
    }
    return v ? v : 32768;
}
static inline bool fa_skip() {
    const char *s = getenv("MUSE_FA_MASK_SKIP");
    return s && !strcmp(s,"1");
}
// Zero delegates to the unmodified RDNA chooser (G8 on eligible shapes).
static inline int fa_group(int mode, int threshold, long long q, long long kv) {
    if (!mode) return (q==510 || q==511) && kv>=32768 ? 2 : 0;
    return q>=510 && kv>=threshold ? 1<<mode : 0;
}
static inline bool fa_aligned(long long kv) { return kv>0 && kv%256==0; }
// The stock mask scanner needs whole tiles beyond the legacy 510/511 shapes.
static inline bool fa_scan_safe(long long q) { return q<=511 || q%32==0; }
