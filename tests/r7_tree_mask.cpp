#include <spec_algo.h>
#include <extension/llm/cache/gpu_mask.h>
#include <cassert>
#include <numeric>
#include <iostream>

using namespace muse_mask;
int main() {
  std::mt19937 rng(741);
  uint64_t checks = 0;
  for (int test=0; test<2000; ++test) {
    const int n = test < 10 ? 16 : 1 + rng()%32;
    const int ring = test%2 ? 64 : 0;
    const int base = test<10 ? 62+test : rng()%4096;
    const int used = test==0 ? 262144 : 80+rng()%200;
    // Include cropped physical ring views after multiple full rotations.
    const int first = ring ? (base%ring+n <= ring ? base%ring/2 : 0) : rng()%15;
    const int keys = ring ? ring-first : used+13-first;
    const int window = ring ? 1+rng()%32 : (test%4 ? 17 : 0);
    msa::Path parents, slots;
    for (int i=0; i<n; ++i) {
      if (i) parents.push_back(test%3==0 ? i-1 : rng()%i);
      if (ring) slots.push_back((base+i)%ring);
    }
    if (!ring) {
      slots.resize(used-first);
      std::iota(slots.begin(), slots.end(), first);
      std::shuffle(slots.begin(),slots.end(),rng);
      slots.resize(n);
    }
    msa::Frame frame;
    frame.init(parents,base);
    std::vector<Cell> data(used+n);
    for (int i=0; i<used; ++i)
      data[i] = {int(rng()%(base+20))-1,uint32_t(rng()%4),uint32_t(rng()%4)<<30};
    for (int i=0; i<n; ++i)
      data[used+i] = {base+i, i%2 ? 1u : 0u, i%2 ? 0u : 0x80000000u};
    auto ref=data;
    std::vector<uint16_t> out(n*keys);
    msa::mask(frame,ref.data(),used,slots,first,keys,window,ring,out.data(),bias);
    TreeTarget desc{};
    desc.target={nullptr,first,keys,window,ring};
    assert(describe_tree(desc,frame,data.data()+used,slots.data(),n));
    for (int i=0; i<n; ++i) for (int j=0; j<keys; ++j) {
      assert(tree_bias(data.data(),used,n,i,first+j,desc)==out[i*keys+j]);
      ++checks;
    }
    slots[0]=first+keys;
    assert(!describe_tree(desc,frame,data.data()+used,slots.data(),n));
    assert(!describe_tree(desc,frame,data.data()+used,slots.data(),33));
  }
  std::cout<<"PASS 2000 cases, "<<checks<<" fp16 comparisons\n";
}
