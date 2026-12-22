#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <chrono>
#include <cstdio>

namespace msa {
using Path = std::vector<int32_t>;
inline bool enabled(const char* key) {
  auto v = std::getenv(key);
  return v && std::string_view(v) == "1";
}
inline double option(const char* key,double fallback,double lo,double hi) {
  auto v = std::getenv(key);
  if (!v) return fallback;
  char* end;
  double x = std::strtod(v,&end);
  return *end || x<lo || x>hi || !std::isfinite(x) ? fallback : x;
}
struct Node {
  int64_t token_id;
  int parent_idx, depth, column;
  double log_score, draft_q_prob;
};
template<class Draft>
std::vector<Node> tree(const Draft& d,int children,int depth,double temp) {
  std::vector<Node> nodes, frontier;
  auto expand = [&](int parent,int t,int prev,double score) {
    if (t>=depth || t>=d.length) return;
    auto row = d.scores.data()+(t*d.top_k+prev)*d.top_k;
    Path order;
    for(int i=0;i<d.top_k;i++) order.push_back(i);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return row[a]>row[b];});
    double sum=0;
    for(int i:order) sum+=std::exp((double(row[i])-row[order.front()])/temp);
    std::vector<int64_t> seen;
    for(int i:order) {
      auto token=d.candidate_ids[t*d.top_k+i];
      if(std::find(seen.begin(),seen.end(),token)!=seen.end()) continue;
      seen.push_back(token);
      double logq=(double(row[i])-row[order.front()])/temp-std::log(sum);
      frontier.push_back({token,parent,t+1,i,score+logq,std::exp(logq)});
      if(int(seen.size())==children) break;
    }
  };
  expand(-1,0,0,0);
  while(!frontier.empty() && nodes.size()<15) {
    auto it=std::max_element(frontier.begin(),frontier.end(),
      [](auto& a,auto& b){return a.log_score<b.log_score;});
    Node n=*it;
    frontier.erase(it);
    nodes.push_back(n);
    expand(int(nodes.size())-1,n.depth,n.column,n.log_score);
  }
  return nodes;
}

// The target uses a 24-bit coin and a strict comparison against each CDF.
// Count the exact number of coins in each interval, including the endpoint 0.
constexpr int mass=1<<24;
struct Atom { uint64_t token; int count; };
using Law=std::vector<Atom>;
inline int boundary(double cdf,double total) {
  int n=std::clamp(int(std::ceil(cdf/total*mass)),0,mass);
  if(n && double(n-1)/mass*total>=cdf) --n;
  if(n<mass && double(n)/mass*total<cdf) ++n;
  return n;
}
template<class R> int ticket(R& rng,int n) {
  if(n<=0) throw std::logic_error("empty probability law");
  return std::uniform_int_distribution<int>(0,n-1)(rng);
}
inline int weight(const Law& law,uint64_t x) {
  int n=0;
  for(auto a:law) if(a.token==x) n+=a.count;
  return n;
}
inline uint64_t pick(const Law& law,int u) {
  for(auto a:law) if((u-=a.count)<0) return a.token;
  throw std::logic_error("probability deficit");
}
template<class R>
uint64_t reject(Law p,const Law& q,uint64_t d,R& rng) {
  if(ticket(rng,weight(q,d))<weight(p,d)) return d;
  int sum=0;
  for(auto& a:p) sum+=a.count=std::max(0,a.count-weight(q,a.token));
  return pick(p,ticket(rng,sum));
}
struct Coupling {
  Law q;
  uint64_t token;
  std::mt19937_64 rng;
};
inline thread_local Coupling* coupling=nullptr;
struct Frame {
  Path parent{-1}, depth{0};
  std::vector<int64_t> rope;
  std::function<void(const Path&)> kv,taps;
  void init(const Path& parents,int base) {
    rope.push_back(base);
    for(int p:parents) {
      parent.push_back(p);
      int d=depth.at(p)+1;
      depth.push_back(d);
      rope.push_back(base+d);
    }
  }
  bool visible(int query,int key,int window) const {
    if(window && depth[query]-depth[key]>=window) return false;
    while(query>key) query=parent[query];
    return query==key;
  }
};
inline int32_t target_position(int32_t frontier, const Frame* tree, size_t row) {
  return frontier + 1 + (tree ? tree->depth[row] : static_cast<int32_t>(row));
}
inline thread_local Frame* active=nullptr;
template<class T> struct Scope {
  T*& slot;
  T* old;
  Scope(T*& s,T* v):slot(s),old(s){slot=v;}
  ~Scope(){slot=old;}
};
template<class F> void gather(const Path& path,F copy) {
  for(int j=1;j<int(path.size());++j) {
    if(path[j]<=path[j-1]) throw std::logic_error("invalid path");
    if(path[j]!=j) copy(path[j],j);
  }
}
inline int child(const Path& parents,const std::vector<uint64_t>& tokens,int row,uint64_t token) {
  if(parents.empty()) return row<int(tokens.size()) && tokens[row]==token ? row+1 : -1;
  for(int i=row;i<int(tokens.size());i++)
    if(parents[i]==row && tokens[i]==token) return i+1;
  return -1;
}
}

namespace msa {
template<class Cell,class Bias>
void mask(const Frame& frame,Cell* metadata,int used,const Path& slots,
          int first,int keys,int window,int ring,uint16_t* dst,Bias bias) {
  for(int i=0;i<int(slots.size());i++) {
    metadata[used+i].pos=frame.rope.at(i);
    auto row=dst+i*keys;
    for(int j=0;j<keys;j++) row[j]=bias(metadata,used,i,first+j,window,ring);
    for(int j=0;j<int(slots.size());j++) {
      int at=slots[j]-first;
      if(at<0 || at>=keys) throw std::logic_error("tree slot outside mask");
      row[at]=frame.visible(i,j,window)?0:0xfc00;
    }
  }
}
}

namespace msa {
template<class Draft,class Proposal,class R>
void propose(const Draft& d,Proposal& dst,double temp,R& rng) {
  int prev=0;
  for(int t=0;t<15;t++) {
    auto row=d.scores.data()+(16*t+prev)*16;
    double peak=*std::max_element(row,row+16), total=0, weights[16];
    for(int i=0;i<16;i++) total+=weights[i]=std::exp((row[i]-peak)/temp);
    auto& law=dst.q.emplace_back();
    int u=msa::ticket(rng,msa::mass), last=0;
    double cdf=0;
    for(int i=0;i<16;i++) {
      int end=msa::boundary(cdf+=weights[i],total);
      law.push_back({static_cast<uint64_t>(d.candidate_ids[t*16+i]),
                     float(end-last)/msa::mass});
      if(last<=u && u<end) prev=i;
      last=end;
    }
    dst.tokens.push_back(law[prev].token);
  }
 }
}

namespace msa {
template<class Output>
void write_trace(const char* file, unsigned long long verifies, double ms,
                 const char* mode, size_t n, const Output& out) {
  if (auto f = std::fopen(file, "a")) {
    for (auto& o : out.outputs) if (o) {
      std::fprintf(f, "%llu %.6f %s %zu", verifies, ms, mode, n);
      for (auto t : o->tokens) std::fprintf(f, " %llu", (unsigned long long)t);
      std::fprintf(f, "\n");
    }
    std::fclose(f);
  }
}
}
