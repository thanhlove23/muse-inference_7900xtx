#pragma once
#include <cstdlib>
#include <cstring>

namespace muse_draft_diag {
inline bool enabled() {
    static const bool on=[] {
        const char* v=std::getenv("MUSE_SPEC_OWNER_DIAG");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}
// Optional diagnostic only. A synchronous native operation may provide a static reason.
inline thread_local const char** receiver=nullptr;
class Scope {
    const char** prior_;
 public:
    explicit Scope(const char*& reason) : prior_(receiver) {
        receiver = enabled() ? &reason : nullptr;
    }
    ~Scope() { receiver=prior_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};
inline void note(const char* reason) {
    if (receiver) *receiver=reason;
}
} // namespace muse_draft_diag
