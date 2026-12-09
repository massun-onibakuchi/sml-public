#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace cppsml::internal {

// Exact terminal utilities of `choice` when its turn ends the game whatever the draw (a MAIN
// worth its actor's best cleanup); empty otherwise. Shared by search resolution and rule
// policies.
std::optional<std::array<double, kMaxPlayers>> exact_turn_outcome(
    const Decision& decision,
    const TurnChoice& choice,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

}  // namespace cppsml::internal
