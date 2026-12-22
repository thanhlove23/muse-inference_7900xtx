#pragma once
#include "settle_plan.hpp"
#include <cstdlib>
#include <memory>
#include <string_view>
namespace ptn { class RowsBuffer; }
namespace muse_settle {
struct Stage {
  const void* frame;
  std::shared_ptr<const ptn::RowsBuffer> tap;
  bool combined=false;
};
// Weak registration between the verifier's same-thread native callbacks;
// only their existing Frame owns the KV closure and keeps the ticket alive.
inline thread_local std::weak_ptr<Stage> ticket;
inline std::shared_ptr<Stage> open(const void* frame) {
  static const bool enabled=[] {
    const auto s=std::getenv("MUSE_R3_SETTLE_BATCH");
    return s && std::string_view(s)=="1";
  }();
  if(!enabled) return {};
  auto stage=std::make_shared<Stage>();
  stage->frame=frame;
  ticket=stage;
  return stage;
}
inline std::shared_ptr<Stage> get(const void* frame) {
  auto s=ticket.lock();
  if(!s || s->frame!=frame) return {};
  return s;
}
}
