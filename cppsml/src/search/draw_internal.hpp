#pragma once

#include "splendor/seed.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

// In-invocation randomness (docs/specs/search.md, "Seeds and reuse"): per-domain key
// `derive64(decision_seed, domain)`; each draw is the Philox4x32-10 block of its address,
// independent of scheduling or batching.
namespace cppsml::internal {

// As Random123 defines it.
inline std::array<std::uint32_t, 4> philox4x32_10(
    std::array<std::uint32_t, 4> counter, std::array<std::uint32_t, 2> key) noexcept {
    constexpr std::uint64_t kMultiplier0 = 0xD2511F53U;
    constexpr std::uint64_t kMultiplier1 = 0xCD9E8D57U;
    constexpr std::uint32_t kWeyl0 = 0x9E3779B9U;
    constexpr std::uint32_t kWeyl1 = 0xBB67AE85U;
    for (int round = 0; round < 10; ++round) {
        if (round != 0) {
            key[0] += kWeyl0;
            key[1] += kWeyl1;
        }
        const std::uint64_t product0 = kMultiplier0 * counter[0];
        const std::uint64_t product1 = kMultiplier1 * counter[2];
        counter = {
            static_cast<std::uint32_t>(product1 >> 32U) ^ counter[1] ^ key[0],
            static_cast<std::uint32_t>(product1),
            static_cast<std::uint32_t>(product0 >> 32U) ^ counter[3] ^ key[1],
            static_cast<std::uint32_t>(product0)};
    }
    return counter;
}

// Counter `(first.lo, first.hi, second.lo, second.hi)`, key `(key.lo, key.hi)`; first two
// output words joined high word first.
inline std::uint64_t addressed_draw(
    const std::uint64_t key, const std::uint64_t first, const std::uint64_t second) noexcept {
    const std::array<std::uint32_t, 4> block = philox4x32_10(
        {static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(first >> 32U),
         static_cast<std::uint32_t>(second), static_cast<std::uint32_t>(second >> 32U)},
        {static_cast<std::uint32_t>(key), static_cast<std::uint32_t>(key >> 32U)});
    return (std::uint64_t{block[0]} << 32U) | block[1];
}

// The within-simulation draw ordinal is shared by all domains.
struct DrawCursor {
    std::uint64_t key;
    std::uint64_t address;
    std::uint64_t* ordinal;

    std::uint64_t next() const noexcept { return addressed_draw(key, address, (*ordinal)++); }
};

// `count` > 0.
inline std::size_t uniform_index(const std::size_t count, const std::uint64_t word) noexcept {
    return std::min<std::size_t>(
        count - 1, static_cast<std::size_t>(static_cast<double>(count) * splendor::u01(word)));
}

}  // namespace cppsml::internal
