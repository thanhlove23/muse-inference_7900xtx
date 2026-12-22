#pragma once
#include <exception>

namespace draft2 {
inline constexpr char refusal_proc[] = "muse_draft_causal2_take_refusal_v1";
enum class LaunchState { submitted, declined, unsafe };

template <class Error>
struct LaunchResult {
    LaunchState state;
    Error error;
};

template <class Error, class Peek, class Launch, class IsRefusal, class Clear, class Drain>
LaunchResult<Error> guard_launch(bool can_drain, Error ok, Peek peek, Launch launch,
                                IsRefusal rejected, Clear clear, Drain drain) {
    if (const auto before = peek(); before != ok) return {LaunchState::unsafe, before};
    const auto rc = launch();
    if (rc == ok) return {LaunchState::submitted, ok};
    if (!can_drain || !rejected(rc)) return {LaunchState::unsafe, rc};
    const auto sticky = clear();
    if (sticky != ok && sticky != rc) return {LaunchState::unsafe, sticky};
    if (const auto pending = drain(); pending != ok) return {LaunchState::unsafe, pending};
    if (const auto after = peek(); after != ok) return {LaunchState::unsafe, after};
    return {LaunchState::declined, rc};
}

struct RecoverableCausal2Reject final : std::exception {
    const char* what() const noexcept override { return "draft Causal2 launch declined; graph drained"; }
};
} // namespace draft2
