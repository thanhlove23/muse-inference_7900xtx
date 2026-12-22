#pragma once
#include <cstddef>
#include <cstdint>
namespace vd {
constexpr std::size_t slab = 32u << 20;
constexpr std::size_t tile_words = 4096;
constexpr bool region(uintptr_t base, size_t capacity, uintptr_t data, size_t n) {
    return base && data>=base && data%16==0 && n && data-base<=capacity &&
           n<=capacity-(data-base) && n-1<=UINTPTR_MAX-data;
}
}
