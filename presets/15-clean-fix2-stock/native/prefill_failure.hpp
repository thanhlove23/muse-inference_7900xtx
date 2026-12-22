#pragma once

namespace prefill_failure {
// The native forward is synchronous; the marker belongs only to this executable.
class Scope {
  const void* owner_;
  bool& placement_entered_;
  Scope* previous_;
  static inline thread_local Scope* active_ = nullptr;

 public:
  Scope(const void* owner, bool& placement_entered) noexcept
      : owner_(owner), placement_entered_(placement_entered), previous_(active_) {
    active_ = this;
  }
  ~Scope() { active_ = previous_; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;

  static void enter_placement(const void* owner) noexcept {
    if (active_ && active_->owner_ == owner) active_->placement_entered_ = true;
  }
};

inline constexpr bool clean_refusal(bool ran, bool truncated, bool placement_entered) noexcept {
  return !ran && !truncated && !placement_entered;
}
} // namespace prefill_failure
