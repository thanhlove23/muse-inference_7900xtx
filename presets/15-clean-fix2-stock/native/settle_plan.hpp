#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace muse_settle {
constexpr unsigned local_planes = 4*39, planes = 4*52, max_moves = 15;
constexpr unsigned kv_row_words = 64, max_tap_words = 65536;
struct Bank { std::uintptr_t base; std::uint32_t rows; };
struct RowMoves { std::uint32_t src[max_moves], dst[max_moves]; };
struct Plan {
  std::uintptr_t base[planes], tap_base;
  RowMoves rows[3];
  std::uint32_t tap_words, moves;
};
static_assert(sizeof(std::uintptr_t)==8 && sizeof(Plan)<4096 && std::is_trivially_copyable_v<Plan>);
using Launch = int(*)(int,const Plan*);
enum class Qualification { Incompatible, Identity, Ready };

// All arrays describe one transactional native tree; there is no physical
// dependency between columns or distinct banks. A later source logical row
// is larger than all earlier destination rows. Ring slots must be injective.
inline Qualification make_plan(Plan& result,
    const std::vector<std::int32_t>& path, const std::vector<std::int32_t>& local,
    const std::vector<std::int32_t>& global, const std::array<Bank, planes>& banks,
    Bank tap,std::uint32_t tapwords) {
  using Q=Qualification;
  if(path.empty() || path.front()!=0 || path.size()>max_moves+1 ||
     local.size()!=global.size() || path.size()>local.size() || local.size()>max_moves+1)
    return Q::Incompatible;
  Plan p{};
  for(std::size_t j=1;j<path.size();++j) {
    if(path[j]<=path[j-1] || std::size_t(path[j])>=local.size())
      return Q::Incompatible;
    if(path[j]==int(j)) continue;
    const auto k=p.moves++;
    for(unsigned g=0;g<2;++g) {
      const auto& cells=g==0?local:global;
      if(cells[path[j]]<0 || cells[j]<0) return Q::Incompatible;
      p.rows[g].src[k]=cells[path[j]];
      p.rows[g].dst[k]=cells[j];
    }
    p.rows[2].src[k]=path[j];
    p.rows[2].dst[k]=j;
  }
  if(!p.moves) { result=p; return Q::Identity; }

  auto unique_valid=[](const auto& a,std::uint32_t n) {
    for(std::size_t i=0;i<a.size();++i) {
      if(a[i]<0 || std::uint32_t(a[i])>=n) return false;
      for(std::size_t j=0;j<i;++j) if(a[j]==a[i]) return false;
    }
    return true;
  };
  std::uint32_t minrows[2]={UINT32_MAX,UINT32_MAX};
  for(unsigned i=0;i<planes;++i) {
    auto& m=minrows[i>=local_planes];
    m=std::min(m,banks[i].rows);
  }
  if(!unique_valid(local,minrows[0]) || !unique_valid(global,minrows[1]) ||
     tap.rows<local.size() || tapwords==0 || tapwords>max_tap_words)
    return Q::Incompatible;

  std::array<std::array<std::uintptr_t,2>,planes+1> interval{};
  auto range=[&](unsigned i,Bank t,std::uint32_t w) {
    const auto bytes=std::uint64_t(t.rows)*w*sizeof(std::uint32_t);
    if(!t.base || t.base%alignof(std::uint32_t) || !bytes || t.base>UINTPTR_MAX-bytes)
      return false;
    interval[i]={t.base,t.base+bytes};
    return true;
  };
  for(unsigned i=0;i<planes;++i) {
    if(!range(i,banks[i],kv_row_words)) return Q::Incompatible;
    p.base[i]=banks[i].base;
  }
  if(!range(planes,tap,tapwords)) return Q::Incompatible;
  std::sort(interval.begin(),interval.end());
  for(unsigned i=1;i<interval.size();++i)
    if(interval[i-1][1]>interval[i][0]) return Q::Incompatible;
  p.tap_base=tap.base;
  p.tap_words=tapwords;
  result=p;
  return Q::Ready;
}

#if defined(__HIPCC__)
__host__ __device__
#endif
inline void copy_column(std::uint32_t* base,unsigned pitch,unsigned col,
                        const RowMoves& rows,unsigned moves) {
  for(unsigned j=0;j<moves;++j)
    base[std::size_t(rows.dst[j])*pitch+col]=base[std::size_t(rows.src[j])*pitch+col];
}
} // namespace muse_settle
