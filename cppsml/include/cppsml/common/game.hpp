#pragma once

#include "splendor/state.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>

// The AI layer is written in the game library's vocabulary: within `cppsml`, the
// `splendor` names (and its trusted `splendor::detail` primitives, as `detail::`) are
// visible unqualified. Include this after the `splendor/` headers a file uses.
namespace splendor::detail {}

namespace cppsml {
using namespace splendor;

// Seat count of today's search, proof solver, rule policies, episode drivers and EAT
// layout. The engine and NNUE rows/evaluator support two to four seats independently.
inline constexpr std::uint8_t kPlayerCount = 2;
inline constexpr std::size_t kVisibleNobleCount = visible_noble_count(kPlayerCount);
inline constexpr std::uint8_t kGemSupply = gem_supply(kPlayerCount);

// Rejects a state of another seat count where it enters cppsml.
inline void require_player_count(const State& state) {
    if (state.player_count != kPlayerCount) {
        throw std::invalid_argument("cppsml plays two-seat games only");
    }
}
}  // namespace cppsml
