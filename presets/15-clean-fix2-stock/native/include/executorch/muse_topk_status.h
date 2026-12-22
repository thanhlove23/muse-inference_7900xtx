#pragma once

namespace muse_topk_status {

// Shared with the host. No legacy nonzero rc certifies a safe fallback.
enum class Code : int {
  Ok = 0,
  Declined = 16,
  LaunchDeclined = 17,
  PreflightFault = 32,
  AllocationFault = 33,
  SubmitFault = 34,
  CopyFault = 35,
  SyncFault = 36,
};
enum class Route { Pairs, Logits, Stop };
enum class Launch { Accepted, NotSubmitted, Unknown };

constexpr Route route(int rc) noexcept {
  switch (static_cast<Code>(rc)) {
    case Code::Ok:
      return Route::Pairs;
    case Code::Declined:
    case Code::LaunchDeclined:
      return Route::Logits;
    default:
      return Route::Stop;
  }
}

// After a confirmed unsubmitted launch, a prior stage may still be queued.
// Only a successful drain makes the original logits safe to read. A failed
// submission with unknown completion or a failed copy is not retried/drained.
template <typename Submit, typename Copy, typename Drain>
Code transfer(Submit submit, Copy copy, Drain drain) {
  for (int stage = 0; stage < 2; ++stage) {
    switch (submit(stage)) {
      case Launch::Accepted:
        break;
      case Launch::NotSubmitted:
        return drain() ? Code::LaunchDeclined : Code::SyncFault;
      default:
        return Code::SubmitFault;
    }
  }
  if (!copy()) return Code::CopyFault;
  return drain() ? Code::Ok : Code::SyncFault;
}
} // namespace muse_topk_status
