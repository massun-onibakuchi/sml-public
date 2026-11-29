#include "cppsml/episode/fixed_state.hpp"

#include "splendor/detail/turn.hpp"
#include "splendor/seed.hpp"
#include "cppsml/search/worker.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <variant>

namespace cppsml {

void require_fixed_state_search(
    const SearchConfig& search_config, const std::uint16_t concurrent_roots) {
    if (concurrent_roots == 0) throw std::invalid_argument("concurrent_roots must be positive");
    if (std::visit([](const auto& config) { return config.reuse_tree; }, search_config)) {
        throw std::invalid_argument("fixed-state targets require fresh trees");
    }
    if (const auto* puct = std::get_if<PuctSearchConfig>(&search_config);
        puct && puct->move_selection.opening) {
        throw std::invalid_argument("fixed-state search requires opening=null");
    }
    if (const auto valid = validate_search_config(search_config); !valid) {
        throw std::invalid_argument(valid.message);
    }
}

std::vector<FixedStateSearchRecord> search_fixed_states(
    const std::vector<EpisodeStart>& starts,
    const Catalog& catalog,
    const std::uint32_t max_game_plies,
    const SearchConfig& search_config,
    SearchEvaluator& evaluator,
    const std::uint64_t execution_root,
    const std::uint16_t concurrent_roots) {
    require_fixed_state_search(search_config, concurrent_roots);
    std::vector<FixedStateSearchRecord> records;
    records.reserve(starts.size());
    std::vector<TurnChoice> choices;
    SearchEvaluationBatch batch(std::min<std::size_t>(concurrent_roots, starts.size()));
    for (std::size_t begin = 0; begin < starts.size(); begin += concurrent_roots) {
        const auto end = std::min(starts.size(), begin + concurrent_roots);
        std::vector<SearchWorker> workers;
        workers.reserve(end - begin);
        for (std::size_t row = begin; row < end; ++row) {
            workers.emplace_back(
                search_config, max_game_plies, catalog, SearchUse::FullResult);
            const std::array<std::uint64_t, 1> coordinate{starts[row].coordinate};
            workers.back().begin(
                observe_actor(Decision{starts[row].state, DecisionPhase::Main}),
                derive64(execution_root, "fixed-state-search", coordinate), 0);
        }
        while (true) {
            for (auto& worker : workers) batch.add_pending(worker);
            if (batch.empty()) break;
            batch.evaluate(evaluator);
        }
        for (std::size_t i = 0; i < workers.size(); ++i) {
            auto result = workers[i].take_result();
            const auto& start = starts[begin + i];
            FixedStateSearchRecord record;
            record.base.decision.group_id = start.coordinate;
            record.base.decision.observation = observe(start.state, start.state.current_player);
            record.base.decision.candidate_count = static_cast<std::uint16_t>(result.candidate_keys.size());
            record.base.decision.selected_action_key = choice_key(result.selected_choice);
            record.base.decision.policy_target = std::move(result.policy_target);
            record.base.candidate_keys = std::move(result.candidate_keys);
            record.base.root_visit_total = std::accumulate(result.visit_counts.begin(), result.visit_counts.end(), std::uint64_t{});
            record.base.noise_visit_total = std::accumulate(result.noise_visit_counts.begin(), result.noise_visit_counts.end(), std::uint64_t{});
            record.base.visit_counts = std::move(result.visit_counts);
            record.base.noise_visit_counts = std::move(result.noise_visit_counts);
            record.base.root_value = result.root_value;
            record.base.completed_simulations = result.completed_simulations;
            record.base.root_priors = std::move(result.root_priors);
            record.base.model_simulations = result.model_simulations;
            record.base.mean_action_values = std::move(result.mean_action_values);
            record.root_evaluator_value = result.root_evaluator_value;
            // The search's candidates are the root decision's choices in choice order.
            detail::legal_choices(Decision{start.state, DecisionPhase::Main}, catalog, choices);
            action_tree(choices, record.tree);
            if (record.tree.size() != record.base.candidate_keys.size()) {
                throw std::logic_error("the action tree is not aligned to the search candidates");
            }
            records.push_back(std::move(record));
        }
    }
    return records;
}

}  // namespace cppsml
