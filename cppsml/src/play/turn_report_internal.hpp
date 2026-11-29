#pragma once

#include "cppsml/play/turn.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cppsml::play_internal {

inline TurnSearchReport report_of(SearchResult result, const TurnSearchRoot& root) {
    const auto selected = std::find(root.choices.begin(), root.choices.end(), result.selected_choice);
    if (selected == root.choices.end() || result.visit_counts.size() != root.choices.size()) {
        throw std::logic_error("a search's candidates are not its root's choices");
    }
    return TurnSearchReport{
        static_cast<std::size_t>(selected - root.choices.begin()),
        std::move(result.visit_counts), std::move(result.policy_target),
        std::move(result.mean_action_values), result.root_evaluator_value,
        result.root_value, result.completed_simulations, result.reused_tree,
    };
}

inline void require_valid(const SearchConfig& search) {
    if (const ValidationResult result = validate_search_config(search); !result) {
        throw std::invalid_argument("invalid search configuration: " + result.message);
    }
}

}  // namespace cppsml::play_internal
