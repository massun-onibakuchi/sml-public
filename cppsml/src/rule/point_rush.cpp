#include "rule_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cppsml {
namespace {

using internal::acquisition;
using internal::Acquisition;
using internal::Bank;
using internal::card_cost_summary;
using internal::first_claimable_noble_prestige;
using internal::is_buy;
using internal::known_market_and_player_reserve_cards;

// Every constant below is part of the sampled distribution: changing one changes the policy
// and requires a new contract identifier.
constexpr double kValueDiscount = 0.85;  // value retained per own turn of waiting
constexpr std::array<double, 3> kTargetWeights{1.0, 0.4, 0.15};
constexpr double kSnipeRisk = 0.5;  // value retained while the opponent can buy it first
constexpr double kNominalValue = 1.0;
constexpr double kTokenGapWeight = 0.02;
constexpr double kBuyTempo = 0.05;  // keeps any purchase above a zero-progress token action
constexpr double kReserveOccupancy = 0.1;
constexpr double kBlockValue = 800.0;
constexpr double kDecisiveValue = 1000.0;
constexpr double kEndgameValue = 30.0;
constexpr double kRejected = -100.0;
constexpr std::uint16_t kMaxTurnPrestige = 8;  // a five-prestige card plus a three-prestige noble
constexpr std::size_t kConversionTokenCount = 8;
constexpr double kLogitScale = 10.0;  // one prestige point is ten logits

struct Target {
    std::uint16_t card_id{};
    double value{};  // prestige plus one immediately claimable noble
    double risk{};   // value retained while the opponent can buy it first
    bool nominal{};  // stands in for the ability to buy at all, not for prestige
};

bool reserved_by(const PlayerState& player, const std::uint16_t card_id) {
    return std::any_of(
        player.reserves.begin(), player.reserves.end(),
        [&](const auto& slot) { return slot && slot->card_id == card_id; });
}

// Prefer reachable scoring cards; if none are reachable, use the cheapest reachable card
// as a nominal target rather than valuing bonus-only cards as an engine-building policy.
std::vector<Target> select_targets(const State& state, const Catalog& catalog) {
    const std::uint8_t seat = state.current_player;
    const PlayerState& actor = state.players[seat];
    const PlayerState& opponent = state.players[1 - seat];
    std::vector<std::pair<Target, double>> ranked;
    ranked.reserve(kMarketSlotCount + kReserveSlotsPerPlayer);
    for (const std::uint16_t card_id : known_market_and_player_reserve_cards(state, seat)) {
        const Card& card = catalog.card(card_id);
        const double value = static_cast<double>(card.prestige)
            + first_claimable_noble_prestige(state, catalog, actor, card);
        if (value <= 0.0) continue;
        const Acquisition reach = acquisition(state.bank_tokens, actor, card);
        if (!reach.reachable) continue;
        const double risk = !reserved_by(actor, card_id)
                && card_cost_summary(opponent, card).affordable
            ? kSnipeRisk
            : 1.0;
        ranked.emplace_back(
            Target{card_id, value, risk, false},
            value * risk * std::pow(kValueDiscount, reach.turns));
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto& left, const auto& right) {
        return left.second > right.second;
    });
    if (!ranked.empty()) {
        if (ranked.size() > kTargetWeights.size()) ranked.resize(kTargetWeights.size());
        std::vector<Target> result;
        result.reserve(ranked.size());
        for (auto& row : ranked) result.push_back(row.first);
        return result;
    }
    // Nothing scoring is reachable: fall back to the cheapest reachable card, whose bonus is
    // what brings scoring cards into reach. Without it every token action would score zero.
    std::optional<Target> cheapest;
    double fewest_turns = 0.0;
    for (const std::uint16_t card_id : known_market_and_player_reserve_cards(state, seat)) {
        const Acquisition reach = acquisition(
            state.bank_tokens, actor, catalog.card(card_id));
        if (!reach.reachable) continue;
        if (cheapest && reach.turns >= fewest_turns) continue;
        cheapest = Target{card_id, kNominalValue, 1.0, true};
        fewest_turns = reach.turns;
    }
    if (!cheapest) return {};
    return {*cheapest};
}

struct Projection {
    double value{};
    double residual{};
};

Projection project(
    const Bank& bank,
    const PlayerState& player,
    const Catalog& catalog,
    const std::vector<Target>& targets,
    const std::optional<std::uint16_t> bought,
    const std::optional<std::uint16_t> secured) {
    Projection result;
    for (std::size_t index = 0; index < targets.size(); ++index) {
        const Target& target = targets[index];
        if (bought && *bought == target.card_id) continue;
        const Acquisition reach = acquisition(bank, player, catalog.card(target.card_id));
        if (!reach.reachable) continue;
        const double risk = secured && *secured == target.card_id ? 1.0 : target.risk;
        result.value += kTargetWeights[index] * target.value * risk
            * std::pow(kValueDiscount, reach.turns);
        result.residual += kTargetWeights[index] * reach.residual;
    }
    return result;
}

// The bonus for reaching the target with `realized` prestige this turn: decisive when no
// reply of the opponent can catch up.
double endgame_value(const State& state, const double realized) {
    const int score = static_cast<int>(state.players[state.current_player].prestige)
        + static_cast<int>(realized);
    if (score < kTargetPrestige) return 0.0;
    const int opponent = state.players[1 - state.current_player].prestige;
    return score >= opponent + kMaxTurnPrestige ? kDecisiveValue : kEndgameValue;
}

// A MAIN choice's utility with its turn claiming `noble_slot`.
double main_utility(
    const State& state,
    const Catalog& catalog,
    const std::vector<Target>& targets,
    const Projection& baseline,
    const Primary& primary,
    const std::optional<std::uint8_t> noble_slot,
    const bool convert_tokens) {
    if (is_null_take(primary) || primary.family == PrimaryFamily::PassForced) {
        return kRejected;
    }
    const bool buy = is_buy(primary);
    // Bounds the consecutive own turns without a purchase while any purchase is legal.
    if (!buy && convert_tokens) return kRejected;
    const PlayerState& actor = state.players[state.current_player];
    const internal::Outlook after = internal::main_outlook(state, catalog, primary, noble_slot);
    const Projection future = project(
        after.bank, after.player, catalog, targets, after.bought, after.secured);
    // A nominal target's value stands for the purchase itself, so buying it must realize
    // that value instead of losing it from the projection.
    double realized = after.realized;
    for (const Target& target : targets) {
        if (target.nominal && after.bought && *after.bought == target.card_id) {
            realized += target.value;
        }
    }
    double result = realized + future.value - baseline.value
        + kTokenGapWeight * (baseline.residual - future.residual);
    if (buy) {
        result += kBuyTempo + endgame_value(state, after.realized);
        return result;
    }
    if (primary.family == PrimaryFamily::ReserveVisible) {
        result -= kReserveOccupancy * static_cast<double>(reserve_count(actor));
        if (internal::denies_immediate_win(state, catalog, primary)) result += kBlockValue;
    }
    return result;
}

// A CLEANUP choice's utility: the noble it claims and the targets' projection after its
// return, from the market the draw left.
double cleanup_utility(
    const State& state,
    const Catalog& catalog,
    const std::vector<Target>& targets,
    const TurnChoice& cleanup) {
    const internal::Outlook after = internal::cleanup_outlook(state, catalog, cleanup);
    const Projection future =
        project(after.bank, after.player, catalog, targets, std::nullopt, std::nullopt);
    return after.realized + future.value - kTokenGapWeight * future.residual
        + endgame_value(state, after.realized);
}

// The closing turn is scored by its exact outcome. Before the endgame triggers, a MAIN
// choice can close the game only by a purchase.
std::optional<double> decisive_utility(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const TurnChoice& choice) {
    if (decision.phase == DecisionPhase::Main && !decision.state.endgame_triggered
        && !is_buy(choice.primary)) {
        return std::nullopt;
    }
    const std::optional<int> outcome =
        internal::closing_outcome(decision, choice, max_game_plies, catalog);
    if (!outcome) return std::nullopt;
    return kDecisiveValue * *outcome;
}

}  // namespace

std::vector<float> internal::point_rush_law(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const PointRushConfig& config) {
    const State& state = decision.state;
    const std::vector<Target> targets = select_targets(state, catalog);
    std::vector<double> logits(choices.size(), internal::kOutsideSupport);
    if (decision.phase == DecisionPhase::Cleanup) {
        for (std::size_t index = 0; index < choices.size(); ++index) {
            const std::optional<double> decisive =
                decisive_utility(decision, max_game_plies, catalog, choices[index]);
            logits[index] = kLogitScale
                * (decisive ? *decisive : cleanup_utility(state, catalog, targets, choices[index]));
        }
        return internal::softmax_float(std::move(logits), config.output_temperature);
    }
    const PlayerState& actor = state.players[state.current_player];
    const Projection baseline = project(
        state.bank_tokens, actor, catalog, targets, std::nullopt, std::nullopt);
    const bool convert_tokens = token_count(actor) >= kConversionTokenCount
        && std::any_of(choices.begin(), choices.end(), [](const TurnChoice& choice) {
               return is_buy(choice.primary);
           });
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const TurnChoice& choice = choices[index];
        if (is_blind_reservation(choice)) continue;
        if (const std::optional<double> decisive =
                decisive_utility(decision, max_game_plies, catalog, choice)) {
            logits[index] = kLogitScale * *decisive;
            continue;
        }
        double best = std::numeric_limits<double>::lowest();
        for (const std::optional<std::uint8_t> noble : internal::NobleOptions(choice)) {
            best = std::max(
                best,
                main_utility(
                    state, catalog, targets, baseline, choice.primary, noble, convert_tokens));
        }
        logits[index] = kLogitScale * best;
    }
    return internal::softmax_float(std::move(logits), config.output_temperature);
}

}  // namespace cppsml
