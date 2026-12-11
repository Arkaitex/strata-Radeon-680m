// Portable host-only index math for the PLE n-gram SSD row cache.
// MIT License - Copyright (c) 2026 Strata contributors.
#pragma once
#include <cstdint>

namespace strata::ngram::cache_index {
inline constexpr uint64_t mix(uint32_t row) noexcept {
    const uint64_t x = static_cast<uint64_t>(row) * 0x9E3779B97F4A7C15ull;
    return x ^ (x >> 29);
}
inline constexpr bool power_of_two(uint64_t n) noexcept {
    return n && (n & (n - 1)) == 0;
}
inline constexpr uint64_t reference(uint32_t row, uint64_t sets) noexcept {
    return sets ? (mix(row) % sets) : 0;
}
inline constexpr uint64_t choose(uint32_t row, uint64_t sets, bool fast) noexcept {
    return fast && power_of_two(sets) ? (mix(row) & (sets - 1)) : reference(row, sets);
}
}  // namespace strata::ngram::cache_index
