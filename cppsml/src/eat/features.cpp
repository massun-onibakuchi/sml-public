#include "cppsml/eat/features.hpp"

#include "features_internal.hpp"

#include <stdexcept>

namespace cppsml {

void extract_eat_features(
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    EatFeatureRow& row) {
    if (!view.acting()) {
        throw std::invalid_argument("EAT features require the acting seat's own view");
    }
    require_player_count(view.state());
    if (const ValidationResult validation =
            validate_decision(view.decision(), max_game_plies, catalog);
        !validation) {
        throw std::invalid_argument(
            "EAT features require a valid decision: " + validation.message);
    }
    extract_produced_eat_features(view, choices, catalog, row);
}

const EatPoolCardTokens& eat_pool_card_tokens(const Catalog& catalog) {
    return internal::pool_card_tokens(catalog);
}

void extract_produced_eat_features(
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const Catalog& catalog,
    EatFeatureRow& row) {
    row.candidate_action_tokens.clear();
    row.entity_reference_indices.clear();
    row.eligible_nobles.clear();
    row.candidate_action_tokens.reserve(choices.size());
    row.entity_reference_indices.reserve(choices.size());
    row.eligible_nobles.reserve(choices.size());
    append_eat_features(view, choices, catalog,
                        {row.entity_tokens, row.entity_masks, row.unknown_cards, row.decision_context,
                         row.candidate_action_tokens, row.entity_reference_indices, row.eligible_nobles});
}

void append_eat_features(const PlayerView& view, const std::vector<TurnChoice>& choices,
                         const Catalog& catalog, EatFeatureOutput out) {
    if (choices.empty()) {
        throw std::invalid_argument("EAT features require the decision's legal choices");
    }
    const auto entities = internal::build_eat_entities(
        view.state(), catalog, out.entities, out.masks, out.unknown);
    const bool main = view.phase() == DecisionPhase::Main;
    out.context = {main ? 1.0F : 0.0F, main ? 0.0F : 1.0F};
    internal::append_candidates(view.phase(), choices, entities, out);
}

}  // namespace cppsml
