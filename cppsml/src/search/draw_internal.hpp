#pragma once

#include <array>
#include <cstdint>

// Search's in-invocation randomness (docs/specs/search.md, "Seeds and reuse"): each draw
// domain has one key per invocation, `derive64(decision_seed, domain)`, and every draw of
// that domain is the Philox4x32-10 block of its address under that key. Addressing is a
// pure function, so no draw depends on another simulation's draws, on scheduling, thread
// or batch; within one simulation each draw takes the next shared ordinal.
namespace cppsml::internal {

// Philox4x32-10 (Salmon, Moraes, Dror and Shaw, SC'11), as Random123 defines it.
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

// The draw at address `(first, second)` under `key`: Philox4x32-10 of the counter
// `(first.lo, first.hi, second.lo, second.hi)` and the key `(key.lo, key.hi)`, its first two
// output words joined high word first.
inline std::uint64_t addressed_draw(
    const std::uint64_t key, const std::uint64_t first, const std::uint64_t second) noexcept {
    const std::array<std::uint32_t, 4> block = philox4x32_10(
        {static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(first >> 32U),
         static_cast<std::uint32_t>(second), static_cast<std::uint32_t>(second >> 32U)},
        {static_cast<std::uint32_t>(key), static_cast<std::uint32_t>(key >> 32U)});
    return (std::uint64_t{block[0]} << 32U) | block[1];
}

// One simulation's draws in one domain: each takes the simulation's next within-simulation
// draw ordinal, which every domain of the simulation shares.
struct DrawCursor {
    std::uint64_t key;
    std::uint64_t address;
    std::uint64_t* ordinal;

    std::uint64_t next() const noexcept { return addressed_draw(key, address, (*ordinal)++); }
};

}  // namespace cppsml::internal
