#include "trajectory_internal.hpp"

#include "cppsml/common/game.hpp"

#include <algorithm>

namespace cppsml {

namespace {

void append_view(
    const EatFeatureRow& row,
    std::vector<float>& tokens,
    std::vector<std::uint8_t>& masks,
    std::vector<std::uint8_t>& unknown) {
    for (const auto& entity : row.entity_tokens) {
        tokens.insert(tokens.end(), entity.begin(), entity.end());
    }
    masks.insert(masks.end(), row.entity_masks.begin(), row.entity_masks.end());
    unknown.insert(unknown.end(), row.unknown_cards.begin(), row.unknown_cards.end());
}

}  // namespace

void TrajectoryRecorder::append(
    const RecordedDecision& recorded, const bool privileged, ArenaTrajectory& rows) {
    const Decision& decision = recorded.decision;
    const std::vector<TurnChoice>& choices = recorded.choices;
    extract_produced_eat_features(recorded.view, choices, catalog_, features_);
    append_view(features_, rows.entity_tokens, rows.entity_masks, rows.unknown_cards);
    rows.decision_context.insert(
        rows.decision_context.end(), features_.decision_context.begin(),
        features_.decision_context.end());
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const auto& tokens = features_.candidate_action_tokens[index];
        const auto& references = features_.entity_reference_indices[index];
        rows.candidate_action_tokens.insert(
            rows.candidate_action_tokens.end(), tokens.begin(), tokens.end());
        rows.entity_reference_indices.insert(
            rows.entity_reference_indices.end(), references.begin(), references.end());
        for (const bool eligible : features_.eligible_nobles[index]) {
            rows.eligible_nobles.push_back(eligible ? 1 : 0);
        }
    }
    append_game_facts(recorded.view.state(), choices, rows);
    for (const ActionNode& node : recorded.tree) {
        rows.tree_family.push_back(static_cast<std::uint8_t>(node.family));
        rows.tree_intent.push_back(node.intent);
        rows.null_take.push_back(node.null ? 1 : 0);
    }
    rows.phase.push_back(decision.phase == DecisionPhase::Main ? 0 : 1);
    // One ply per seat turn in seat order, a turn's MAIN and CLEANUP sharing it.
    rows.turn.push_back(static_cast<std::uint32_t>(decision.state.game_ply / kPlayerCount));
    rows.candidate_count.push_back(static_cast<std::uint32_t>(choices.size()));
    rows.chosen.push_back(static_cast<std::uint32_t>(recorded.chosen));
    rows.behavior_log_probability.push_back(recorded.log_probability);
    if (privileged) {
        extract_produced_eat_features(reveal(decision), choices, catalog_, features_);
        append_view(
            features_, rows.privileged_entity_tokens, rows.privileged_entity_masks,
            rows.privileged_unknown_cards);
    }
}

// The `ArenaTrajectory` game facts of one decision, from the deciding seat's view.
void TrajectoryRecorder::append_game_facts(
    const State& state, const std::vector<TurnChoice>& choices, ArenaTrajectory& rows) const {
    const PlayerState& actor = state.players[state.current_player];
    std::uint16_t leader = 0;
    std::uint16_t rival = 0;
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        leader = std::max(leader, state.players[seat].prestige);
        if (seat != state.current_player) rival = std::max(rival, state.players[seat].prestige);
    }
    rows.leader_prestige.push_back(leader);
    std::uint8_t bonuses = 0;
    for (const std::uint8_t count : actor.bonuses) bonuses += count;
    rows.bonuses.push_back(bonuses);
    const unsigned bar = std::max<unsigned>(kTargetPrestige, rival);
    for (const TurnChoice& choice : choices) {
        rows.blind.push_back(is_blind_reservation(choice) ? 1 : 0);
        unsigned prestige = actor.prestige;
        const Primary& primary = choice.primary;
        if (primary.family == PrimaryFamily::BuyVisible
            || primary.family == PrimaryFamily::BuyReserved) {
            prestige += catalog_.card(*primary.target_card_id).prestige;
        }
        std::uint8_t noble = 0;
        for (std::uint8_t slot = 0; slot < kVisibleNobleCount; ++slot) {
            if (!contains(choice.eligible_nobles, slot)) continue;
            noble = std::max(noble, catalog_.noble(*state.noble_ids[slot]).prestige);
        }
        rows.finishing.push_back(
            choice.phase == DecisionPhase::Main && prestige + noble >= bar ? 1 : 0);
    }
}

}  // namespace cppsml
