#pragma once

#include "cppsml/arena/arena.hpp"
#include "splendor/action_tree.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace cppsml {

std::size_t select_stage_greedy(
    std::span<const float> logits,
    std::span<const ActionNode> nodes);

// Greedy choices carry log-probability zero.
std::pair<std::size_t, double> select_raw_choice(
    const ModelRawArenaPlayer& raw,
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const SearchEvaluation& output,
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    std::span<const ActionNode> nodes,
    std::uint64_t decision_seed);

}  // namespace cppsml
