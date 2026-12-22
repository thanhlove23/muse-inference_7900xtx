#pragma once

#include <atomic>
#include <exception>

namespace muse_verify_health {
enum class Disposition {
  Unreported,
  RefusedUntouched,
  RolledBack,
  StateUnknown,
  DeviceUnsafe,
  Verified,
};

enum class Origin { None, TopK, Settle, Latched };
struct Report {
  Disposition disposition{Disposition::Unreported};
  Origin origin{Origin::None};
  int code{0};
};

inline thread_local Report* active = nullptr;
class Scope {
 public:
  explicit Scope(Report& report) noexcept : previous_(active) {
    active = &report;
  }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  ~Scope() { active = previous_; }
 private:
  Report* previous_;
};

inline void publish(Disposition d, Origin origin=Origin::None, int code=0) noexcept {
  if (active) *active = {d, origin, code};
}

// The pinned native worker owns one device. Do not reuse the GPU in this
// process after an unknown/submitted fault; only worker teardown may reclaim it.
inline std::atomic_bool quarantine{false};
inline bool unusable() noexcept {
  return quarantine.load(std::memory_order_relaxed);
}
class DeviceFault final : public std::exception {
 public:
  DeviceFault(Origin o, int c) noexcept : origin(o), code(c) {}
  const char* what() const noexcept override {
    return "native verify quarantined device; restart worker";
  }
  Origin origin;
  int code;
};
[[noreturn]] inline void stop_device(Origin origin, int code) {
  quarantine.store(true, std::memory_order_relaxed);
  throw DeviceFault(origin, code);
}

constexpr Disposition rollback_result(bool abandon_ok, bool same_frontiers) noexcept {
  return abandon_ok && same_frontiers ? Disposition::RolledBack : Disposition::StateUnknown;
}
inline bool can_retry(Disposition d, bool legacy_refused, bool same_frontiers) noexcept {
  // Native publishes on all exits. A separate legacy target may use the
  // public untouched/refused contract, but the flag must be from this call.
  return !unusable() && same_frontiers &&
      (d == Disposition::RefusedUntouched || d == Disposition::RolledBack ||
       (d == Disposition::Unreported && legacy_refused));
}

template <typename SameFrontiers, typename Retry>
bool retry_if_unchanged(
    Disposition d, bool legacy_refused, SameFrontiers same, Retry retry) {
  return can_retry(d, legacy_refused, true) && same() && !unusable() && retry();
}
} // namespace muse_verify_health
