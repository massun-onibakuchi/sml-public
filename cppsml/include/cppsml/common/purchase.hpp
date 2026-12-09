#pragma once

#include "splendor/state.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace cppsml {

// Tokens still lacking after bonuses, tokens and gold; zero exactly when the purchase is
// offered.
inline std::uint32_t purchase_deficit(const PlayerState& player, const Card& card) noexcept {
    int missing = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        missing += std::max(
            0, static_cast<int>(card.cost[color]) - player.bonuses[color] - player.tokens[color]);
    }
    return static_cast<std::uint32_t>(
        std::max(0, missing - player.tokens[static_cast<std::size_t>(Color::Gold)]));
}

// Zero exactly when the noble is claimable.
inline std::uint32_t noble_deficit(const PlayerState& player, const Noble& noble) noexcept {
    std::uint32_t missing = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        missing += static_cast<std::uint32_t>(
            std::max(0, static_cast<int>(noble.requirements[color]) - player.bonuses[color]));
    }
    return missing;
}

}  // namespace cppsml
