#pragma once

#include "splendor/state.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

// `splendor` names (and `splendor::detail` as `detail::`) are visible unqualified in `cppsml`;
// include after the `splendor/` headers.
namespace splendor::detail {}

namespace cppsml {
using namespace splendor;

// cppsml layers are two-seat; the engine and NNUE support two to four.
inline constexpr std::uint8_t kPlayerCount = 2;
inline constexpr std::size_t kVisibleNobleCount = visible_noble_count(kPlayerCount);
inline constexpr std::uint8_t kGemSupply = gem_supply(kPlayerCount);

inline void require_player_count(const State& state) {
    if (state.player_count != kPlayerCount) {
        throw std::invalid_argument("cppsml plays two-seat games only");
    }
}
}  // namespace cppsml
