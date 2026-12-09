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
using internal::CardCostSummary;
using internal::card_cost_summary;
using internal::first_claimable_noble_prestige;
using internal::is_buy;
using internal::known_market_and_player_reserve_cards;
using internal::noble_prestige;

// Every constant is contract-bound.
constexpr double kPlanDiscount = 0.95;
constexpr std::array<double, 2> kPlanWeights{1.0, 0.35};
constexpr double kSnipeRisk = 0.6;  // Fraction of contested card value retained.
constexpr double kNominalValue = 1.0;
constexpr double kOpponentDiscount = 0.85;
constexpr double kDenialWeight = 0.6;
constexpr double kDenialCap = 2.0;
constexpr double kReserveOccupancy = 0.25;
constexpr double kBlockValue = 800.0;
constexpr double kDecisiveValue = 1000.0;
constexpr double kEndgameValue = 30.0;
constexpr std::uint16_t kMaxTurnPrestige = 8;  // five-prestige card + three-prestige noble
constexpr int kMaxAnchorCost = 10;
constexpr int kNoAnchor = std::numeric_limits<int>::max();
constexpr double kLogitScale = 10.0;

// Only the owner's actions change it.
int deficit(const PlayerState& player, const Card& card) {
    const CardCostSummary cost = card_cost_summary(player, card);
    if (cost.discounted_cost > kMaxAnchorCost) return kNoAnchor;
    return cost.affordability_gap;
}

// The policy's memory across turns.
int anchor_deficit(const PlayerState& player, const Catalog& catalog) {
    int result = kNoAnchor;
    for (const auto& slot : player.reserves) {
        if (slot && slot->card_id) result = std::min(result, deficit(player, catalog.card(*slot->card_id)));
    }
    return result;
}

// Opponent-affordable market cards are at risk; reserved cards are not.
struct Position {
    const State& state;
    const Catalog& catalog;
    Bank bank;
    PlayerState player;
    std::optional<std::uint16_t> removed;
    std::optional<std::uint8_t> claimed_slot;
};

double plan_value(const Position& position) {
    const State& state = position.state;
    const PlayerState& opponent = state.players[1 - state.current_player];
    std::array<double, kPlanWeights.size()> best{};
    double nominal = 0.0;
    const auto consider = [&](const std::uint16_t card_id, const bool reserved) {
        const Card& card = position.catalog.card(card_id);
        const Acquisition reach = acquisition(position.bank, position.player, card);
        if (!reach.reachable) return;
        const double discount = std::pow(kPlanDiscount, reach.turns);
        nominal = std::max(nominal, kNominalValue * discount);
        const double value = card.prestige
            + first_claimable_noble_prestige(
                state, position.catalog, position.player, card, position.claimed_slot);
        if (value <= 0.0) return;
        const double risk = !reserved && card_cost_summary(opponent, card).affordable
            ? kSnipeRisk
            : 1.0;
        double score = value * risk * discount;
        for (double& slot : best) {
            if (score > slot) std::swap(score, slot);
        }
    };
    for (const auto card_id : state.market_card_ids) {
        if (card_id && card_id != position.removed) consider(*card_id, false);
    }
    for (const auto& slot : position.player.reserves) {
        if (slot && slot->card_id) consider(*slot->card_id, true);
    }
    if (best[0] == 0.0) return nominal;
    double result = 0.0;
    for (std::size_t index = 0; index < best.size(); ++index) {
        result += kPlanWeights[index] * best[index];
    }
    return result;
}

double opponent_threat(
    const State& state,
    const Catalog& catalog,
    const Bank& bank,
    const std::optional<std::uint16_t> removed,
    const std::optional<std::uint8_t> claimed_slot) {
    const std::uint8_t seat = static_cast<std::uint8_t>(1 - state.current_player);
    const PlayerState& opponent = state.players[seat];
    double result = 0.0;
    for (const std::uint16_t card_id : known_market_and_player_reserve_cards(state, seat)) {
        if (removed && *removed == card_id) continue;
        const Card& card = catalog.card(card_id);
        const double value = card.prestige
            + first_claimable_noble_prestige(state, catalog, opponent, card, claimed_slot);
        if (value <= 0.0) continue;
        const Acquisition reach = acquisition(bank, opponent, card);
        if (!reach.reachable) continue;
        result = std::max(result, value * std::pow(kOpponentDiscount, reach.turns));
    }
    return result;
}

// Opponent raises it only by removing market cards.
int known_deficit(const State& state, const Catalog& catalog, const PlayerState& player) {
    int result = anchor_deficit(player, catalog);
    for (const auto card_id : state.market_card_ids) {
        if (card_id) result = std::min(result, deficit(player, catalog.card(*card_id)));
    }
    return result;
}

struct Context {
    const State& state;
    const Catalog& catalog;
    double plan{};
    double threat{};
    int anchor{};
    int known{};
};

enum class Tier : std::uint8_t {
    Progress,
    KnownProgress,
    Token,
    Idle,
};

struct Scored {
    Tier tier{};
    double utility{};
};

bool ranks_before(const Scored& left, const Scored& right) {
    return left.tier != right.tier ? left.tier < right.tier : left.utility > right.utility;
}

double turn_utility(
    const Context& context,
    const internal::Outlook& after,
    const double realized,
    const std::optional<std::uint16_t> removed,
    const std::optional<std::uint8_t> claimed_slot) {
    const State& state = context.state;
    const Position position{
        state, context.catalog, after.bank, after.player, removed, claimed_slot};
    const double denial = std::min(
        kDenialCap,
        kDenialWeight
            * std::max(
                0.0,
                context.threat
                    - opponent_threat(state, context.catalog, after.bank, removed, claimed_slot)));
    double utility = realized + plan_value(position) - context.plan + denial;
    const int score = static_cast<int>(state.players[state.current_player].prestige)
        + static_cast<int>(realized);
    if (score >= kTargetPrestige) {
        const int opponent = state.players[1 - state.current_player].prestige;
        utility += score >= opponent + kMaxTurnPrestige ? kDecisiveValue : kEndgameValue;
    }
    return utility;
}

Scored score_main(
    const Context& context,
    const Primary& primary,
    const std::optional<std::uint8_t> noble_slot) {
    const State& state = context.state;
    const Catalog& catalog = context.catalog;
    const PlayerState& actor = state.players[state.current_player];
    const internal::Outlook after = internal::main_outlook(state, catalog, primary, noble_slot);
    const bool buy = is_buy(primary);
    const bool from_market = primary.family == PrimaryFamily::ReserveVisible
        || primary.family == PrimaryFamily::BuyVisible;
    const std::optional<std::uint16_t> removed = from_market
        ? primary.target_card_id
        : std::nullopt;
    const double realized = noble_prestige(state, catalog, noble_slot)
        + (buy ? catalog.card(*primary.target_card_id).prestige : 0.0);
    double utility = turn_utility(context, after, realized, removed, noble_slot);
    if (buy) return {Tier::Progress, utility};
    if (is_null_take(primary) || primary.family == PrimaryFamily::PassForced) {
        return {Tier::Idle, utility};
    }
    Tier tier = anchor_deficit(after.player, catalog) < context.anchor ? Tier::Progress
        : known_deficit(state, catalog, after.player) < context.known  ? Tier::KnownProgress
                                                                        : Tier::Token;
    if (primary.family == PrimaryFamily::ReserveVisible) {
        utility -= kReserveOccupancy * static_cast<double>(reserve_count(actor));
        if (internal::denies_immediate_win(state, catalog, primary)) {
            utility += kBlockValue;
            tier = Tier::Progress;
        } else if (reserve_count(actor) + 1 == kReserveSlotsPerPlayer
                   && deficit(after.player, catalog.card(*primary.target_card_id)) > 0) {
            // Last slot (only gold source when colors run dry): only for a card it makes
            // affordable.
            tier = Tier::Token;
        }
    }
    return {tier, utility};
}

Scored score_cleanup(const Context& context, const TurnChoice& cleanup) {
    const internal::Outlook after =
        internal::cleanup_outlook(context.state, context.catalog, cleanup);
    return {Tier::Progress,
            turn_utility(context, after, after.realized, std::nullopt, cleanup.noble_slot())};
}

}  // namespace

std::vector<float> internal::reserve_anchor_law(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const ReserveAnchorConfig& config) {
    const State& state = decision.state;
    const PlayerState& actor = state.players[state.current_player];
    const Context context{
        state,
        catalog,
        plan_value(Position{state, catalog, state.bank_tokens, actor, std::nullopt, std::nullopt}),
        opponent_threat(state, catalog, state.bank_tokens, std::nullopt, std::nullopt),
        anchor_deficit(actor, catalog),
        known_deficit(state, catalog, actor),
    };
    std::vector<std::optional<Scored>> scored(choices.size());
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const TurnChoice& choice = choices[index];
        if (is_blind_reservation(choice)) continue;
        if (const std::optional<int> outcome =
                internal::closing_outcome(decision, choice, max_game_plies, catalog)) {
            scored[index] = Scored{Tier::Progress, kDecisiveValue * *outcome};
        } else if (decision.phase == DecisionPhase::Cleanup) {
            scored[index] = score_cleanup(context, choice);
        } else {
            const Primary primary = choice.primary();
            for (const std::optional<std::uint8_t> noble : internal::NobleOptions(choice)) {
                const Scored option = score_main(context, primary, noble);
                if (!scored[index] || ranks_before(option, *scored[index])) scored[index] = option;
            }
        }
    }
    // Termination: the anchor deficit rises only by own purchases; exceptions are slot-bounded
    // blocks and lower tiers, bounded by the known-card deficit.
    Tier lowest = Tier::Idle;
    for (const std::optional<Scored>& row : scored) {
        if (row) lowest = std::min(lowest, row->tier);
    }
    std::vector<double> logits(choices.size(), internal::kOutsideSupport);
    for (std::size_t index = 0; index < scored.size(); ++index) {
        if (scored[index] && scored[index]->tier == lowest) {
            logits[index] = kLogitScale * scored[index]->utility;
        }
    }
    return internal::softmax_float(std::move(logits), config.output_temperature);
}

}  // namespace cppsml
