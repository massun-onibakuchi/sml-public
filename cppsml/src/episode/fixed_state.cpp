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
namespace {

void store_result(FixedStateSearchRecord& record, SearchResult result, const EpisodeStart& start,
                  const Catalog& catalog, std::vector<TurnChoice>& choices) {
    auto& base = record.base;
    base.decision.group_id = start.coordinate;
    base.decision.observation = observe(start.state, start.state.current_player);
    base.decision.candidate_count = static_cast<std::uint16_t>(result.candidate_keys.size());
    base.decision.selected_action_key = choice_key(result.selected_choice);
    base.decision.policy_target = std::move(result.policy_target);
    base.candidate_keys = std::move(result.candidate_keys);
    base.root_visit_total = std::accumulate(result.visit_counts.begin(), result.visit_counts.end(), std::uint64_t{});
    base.noise_visit_total = std::accumulate(result.noise_visit_counts.begin(), result.noise_visit_counts.end(), std::uint64_t{});
    base.visit_counts = std::move(result.visit_counts);
    base.noise_visit_counts = std::move(result.noise_visit_counts);
    base.root_value = result.root_value;
    base.completed_simulations = result.completed_simulations;
    base.root_priors = std::move(result.root_priors);
    base.model_simulations = result.model_simulations;
    base.mean_action_values = std::move(result.mean_action_values);
    record.root_evaluator_value = result.root_evaluator_value;
    detail::legal_choices(Decision{start.state, DecisionPhase::Main}, catalog, choices);
    action_tree(choices, record.tree);
    if (record.tree.size() != base.candidate_keys.size()) {
        throw std::logic_error("the action tree is not aligned to the search candidates");
    }
}

}  // namespace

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
    const std::uint16_t concurrent_roots,
    const std::span<const std::vector<ConcealedBelief>> beliefs) {
    require_fixed_state_search(search_config, concurrent_roots);
    if (!beliefs.empty() && beliefs.size() != starts.size()) {
        throw std::invalid_argument("fixed-state beliefs must be empty or one per start");
    }
    struct Slot {
        std::optional<SearchWorker> worker;
        std::size_t row{};
    };
    std::vector<FixedStateSearchRecord> records(starts.size());
    std::vector<Slot> slots(std::min<std::size_t>(concurrent_roots, starts.size()));
    std::vector<TurnChoice> choices;
    SearchEvaluationBatch batch(slots.size());
    std::size_t next = 0;
    for (;;) {
        for (auto& slot : slots) {
            // Roots need different round counts; refill a slot without waiting for peers.
            while (!slot.worker || slot.worker->pending().empty()) {
                if (slot.worker) {
                    store_result(records[slot.row], slot.worker->take_result(), starts[slot.row], catalog, choices);
                    slot.worker.reset();
                }
                if (next == starts.size()) break;
                slot.row = next++;
                const auto& start = starts[slot.row];
                slot.worker.emplace(search_config, max_game_plies, catalog, SearchUse::FullResult);
                if (!beliefs.empty()) slot.worker->set_belief(beliefs[slot.row]);
                const std::array<std::uint64_t, 1> coordinate{start.coordinate};
                slot.worker->begin(observe_actor(Decision{start.state, DecisionPhase::Main}),
                                   derive64(execution_root, "fixed-state-search", coordinate), 0);
            }
            if (slot.worker) batch.add_pending(*slot.worker);
        }
        if (batch.empty()) break;
        batch.evaluate(evaluator);
    }
    return records;
}

}  // namespace cppsml
