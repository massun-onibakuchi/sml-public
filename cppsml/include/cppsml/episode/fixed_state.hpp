#pragma once

#include "splendor/action_tree.hpp"
#include "cppsml/common/game.hpp"
#include "cppsml/episode/self_play.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/search/search.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace cppsml {

// One supplied state's detached search target: the self-play decision fields of its MAIN
// root (each candidate's mean action value among them), the evaluator's root value, and the
// root choices' action tree in candidate order.
struct FixedStateSearchRecord {
    SearchedDecisionRecord<double> base;
    float root_evaluator_value{};
    std::vector<ActionNode> tree;
};

// Throws unless `search_config` is valid, keeps no tree and has no opening move schedule,
// and `concurrent_roots` is positive: the configurations `search_fixed_states` accepts.
void require_fixed_state_search(const SearchConfig& search_config, std::uint16_t concurrent_roots);

// Searches each start's MAIN decision with a fresh tree, `concurrent_roots` roots per
// evaluator batch, and returns the targets in start order. No episode is played. Root `i`
// draws from `derive64(execution_root, "fixed-state-search", [starts[i].coordinate])`.
std::vector<FixedStateSearchRecord> search_fixed_states(
    const std::vector<EpisodeStart>& starts,
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    const SearchConfig& search_config,
    SearchEvaluator& evaluator,
    std::uint64_t execution_root,
    std::uint16_t concurrent_roots);

}  // namespace cppsml
