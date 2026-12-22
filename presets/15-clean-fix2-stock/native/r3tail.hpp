#pragma once
#include <cstdlib>
#include <cstring>
#include <cstdint>
namespace muse_r3_state_only {
inline bool enabled() noexcept {
 static const bool on = []{const char*s=std::getenv("MUSE_R3_PREFILL_NOLOGITS");return s&&std::strcmp(s,"1")==0;}();
 return on;
}
template <class T> struct Scope {
 T &slot, old;
 Scope(T &slot, T value):slot(slot),old(slot){slot=value;}
 ~Scope(){slot=old;}
 Scope(const Scope&)=delete;
 Scope& operator=(const Scope&)=delete;
};
// Single statically linked executable; no ABI/vtable changes. Thread and executable scoped.
extern thread_local const void* request;
extern thread_local bool building;
struct Info {const void *target;int64_t n;bool live;};
extern thread_local const Info* info;
inline bool allow(bool on,bool raw,bool any_live,int64_t n,bool verifier,bool tree) noexcept {
 return on && raw && !any_live && n>=64 && !verifier && !tree;
}
}
