#pragma once

#include "splendor/state.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace cppsml {

// The tokens `player` still lacks for `card` after its bonuses, its held tokens and its
// gold. Zero exactly when a payment exists, so the engine offers the purchase whenever the
// card is the player's to buy.
inline std::uint32_t purchase_deficit(const PlayerState& player, const Card& card) noexcept {
    int missing = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        missing += std::max(
            0, static_cast<int>(card.cost[color]) - player.bonuses[color] - player.tokens[color]);
    }
    return static_cast<std::uint32_t>(
        std::max(0, missing - player.tokens[static_cast<std::size_t>(Color::Gold)]));
}

// The bonuses `player` still lacks for `noble`; zero exactly when the noble is claimable.
inline std::uint32_t noble_deficit(const PlayerState& player, const Noble& noble) noexcept {
    std::uint32_t missing = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        missing += static_cast<std::uint32_t>(
            std::max(0, static_cast<int>(noble.requirements[color]) - player.bonuses[color]));
    }
    return missing;
}

}  // namespace cppsml
