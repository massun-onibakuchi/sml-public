#pragma once

#include "splendor/action_tree.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/episode/self_play.hpp"
#include "cppsml/common/start.hpp"
#include "cppsml/search/search.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace cppsml {

// Detached MAIN-root search target; action tree in candidate order.
struct FixedStateSearchRecord {
    SearchedDecisionRecord<double> base;
    float root_evaluator_value{};
    std::vector<ActionNode> tree;
};

void require_fixed_state_search(const SearchConfig& search_config, std::uint16_t concurrent_roots);

// Fresh tree per start; no episode is played. Root `i` draws from `derive64(execution_root,
// "fixed-state-search", [starts[i].coordinate])`. `beliefs`: empty (uniform prior) or one per
// start.
std::vector<FixedStateSearchRecord> search_fixed_states(
    const std::vector<EpisodeStart>& starts,
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const SearchConfig& search_config,
    SearchEvaluator& evaluator,
    std::uint64_t execution_root,
    std::uint16_t concurrent_roots,
    std::span<const std::vector<ConcealedBelief>> beliefs = {});

}  // namespace cppsml
