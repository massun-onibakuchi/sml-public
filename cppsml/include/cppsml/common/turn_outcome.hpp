#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace cppsml::internal {

// The exact terminal utilities (`terminal_utilities`, one entry per seated seat) of
// `choice`, one of `decision`'s legal choices, when its turn ends the game whatever the
// draw: a turn adjudicated without drawing, or a MAIN whose discretionary cleanup decides
// it. That MAIN is worth its actor's best cleanup, the value its CLEANUP decision resolves
// to after any draw, since terminal facts never read the market or a hidden identity.
// Empty when the turn does not end the game. Shared by search resolution and the rule
// policies' closing turns; it reads only native transitions and adjudication.
std::optional<std::array<double, kMaxPlayers>> exact_turn_outcome(
    const Decision& decision,
    const TurnChoice& choice,
    std::uint32_t max_game_plies,
    const Catalog& catalog);

}  // namespace cppsml::internal
