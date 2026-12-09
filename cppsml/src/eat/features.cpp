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

EatTargetIds eat_target_ids(const PlayerView& view, const Catalog& catalog) {
    internal::EatEntityTokens entities;
    internal::EatEntityMasks masks;
    internal::EatUnknownCards unknown;
    const auto refs = internal::build_eat_entities(view.state(), catalog, entities, masks, unknown, true);
    EatTargetIds result;
    result.fill(-1);
    for (std::size_t id = 0; id < refs.card_reference.size(); ++id) {
        const auto row = refs.card_reference[id];
        if (row != kEatNullReference) result[row - kEatMarketRowBase] = static_cast<std::int16_t>(id);
    }
    for (std::size_t slot = 0; slot < refs.noble_reference.size(); ++slot) {
        const auto row = refs.noble_reference[slot];
        if (row != kEatNullReference) result[row - kEatMarketRowBase] = *view.state().noble_ids[slot];
    }
    return result;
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
