#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace muse_draft_finish {
using Tokens = std::vector<std::uint64_t>;
enum class End { none, cap, stop };
struct Cut {
    std::size_t kept;
    End end;
};

inline Cut cut(std::int32_t remaining, const Tokens& stops, const Tokens& burst) {
    for (std::size_t i = 0; i < burst.size(); ++i) {
        // Runner keeps the EOS token and gives it precedence over the cap.
        if (std::find(stops.begin(), stops.end(), burst[i]) != stops.end())
            return {i + 1, End::stop};
        if (remaining <= 1) return {i + 1, End::cap};
        --remaining;
    }
    return {burst.size(), End::none};
}

struct VerifyCount {
    std::size_t accepted = 0;
    bool ran = false;
};
struct Window {
    std::int32_t remaining = 0;
    const Tokens* stops = nullptr;
    const std::atomic<bool>* cancel = nullptr;
    const std::atomic<bool>* open = nullptr;
    VerifyCount* verified = nullptr;
};
struct Hook {
    void* ctx;
    Window (*get)(void*, std::int64_t);
};
// Only the synchronous Runner execute owns the backing generation/status.
inline thread_local const Hook* active = nullptr;
class Scope {
    const Hook* prior_;
 public:
    explicit Scope(const Hook& hook) : prior_(active) { active = &hook; }
    ~Scope() { active = prior_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline bool worth_drafting(std::int64_t sid, const Tokens& burst) {
    if (!active) return true;
    const auto w = active->get(active->ctx, sid);
    return !(w.cancel && w.cancel->load(std::memory_order_acquire)) &&
        !(w.open && !w.open->load(std::memory_order_acquire)) &&
        (!w.stops || cut(w.remaining, *w.stops, burst).end == End::none);
}

inline void note_verify(std::int64_t sid, std::size_t accepted) {
    if (!active) return;
    if (auto* v=active->get(active->ctx,sid).verified) *v={accepted,true};
}
} // namespace muse_draft_finish
