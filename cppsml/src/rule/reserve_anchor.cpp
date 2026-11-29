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

// Every constant below is part of the sampled distribution: changing one changes the policy
// and requires a new contract identifier.
constexpr double kPlanDiscount = 0.95;  // value retained per own turn of waiting
constexpr std::array<double, 2> kPlanWeights{1.0, 0.35};
constexpr double kSnipeRisk = 0.6;  // value retained while the opponent can buy it first
constexpr double kNominalValue = 1.0;
constexpr double kOpponentDiscount = 0.85;
constexpr double kDenialWeight = 0.6;
constexpr double kDenialCap = 2.0;
constexpr double kReserveOccupancy = 0.25;
constexpr double kBlockValue = 800.0;
constexpr double kDecisiveValue = 1000.0;
constexpr double kEndgameValue = 30.0;
constexpr std::uint16_t kMaxTurnPrestige = 8;  // a five-prestige card plus a three-prestige noble
constexpr int kMaxAnchorCost = 10;  // a payment never exceeds the ten-token hold cap
constexpr int kNoAnchor = std::numeric_limits<int>::max();
constexpr double kLogitScale = 10.0;  // one prestige point is ten logits

// Tokens still missing to pay for the card after bonuses, held colors, and held gold. It
// changes only through the owner's own actions: the opponent cannot touch it.
int deficit(const PlayerState& player, const Card& card) {
    const CardCostSummary cost = card_cost_summary(player, card);
    if (cost.discounted_cost > kMaxAnchorCost) return kNoAnchor;
    return cost.affordability_gap;
}

// The anchor is the reserved card closest to affordable. A reserved card stays until its owner
// buys it, so the anchor is the policy's memory across turns.
int anchor_deficit(const PlayerState& player, const Catalog& catalog) {
    int result = kNoAnchor;
    for (const auto& slot : player.reserves) {
        if (slot && slot->card_id) result = std::min(result, deficit(player, catalog.card(*slot->card_id)));
    }
    return result;
}

// What the actor's position is worth after a candidate: the best two scoring cards it could
// buy next, each discounted by the own turns it still needs. Market cards the opponent can
// already afford may be gone before then; reserved cards cannot.
struct Position {
    const State& state;
    const Catalog& catalog;
    Bank bank;
    PlayerState player;
    std::optional<std::uint16_t> removed;  // a market card the candidate takes off the board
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
    // Nothing scoring is reachable: the ability to buy anything stands in, so enabling
    // purchases keep a direction.
    if (best[0] == 0.0) return nominal;
    double result = 0.0;
    for (std::size_t index = 0; index < best.size(); ++index) {
        result += kPlanWeights[index] * best[index];
    }
    return result;
}

// The opponent's best next scoring purchase at the bank the actor leaves behind, without the
// market card and the noble the actor's candidate takes.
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

// Fallback potential: the fewest tokens still missing for any known card. The opponent can
// raise it only by taking a market card off the board, which happens finitely often.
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

// Support tiers: the policy samples only among the candidates of the lowest tier present.
enum class Tier : std::uint8_t {
    Progress,       // purchases, closing plies, blocks, and anchor-deficit reductions
    KnownProgress,  // non-purchases that reduce the known-card deficit
    Token,          // any other take or reservation
    Idle,           // no-op token exchange or forced pass
};

struct Scored {
    Tier tier{};
    double utility{};
};

// The better of two scores: the lower tier, then the greater utility.
bool ranks_before(const Scored& left, const Scored& right) {
    return left.tier != right.tier ? left.tier < right.tier : left.utility > right.utility;
}

// The utility both phases share: prestige realized this turn, the plan it leaves, and the
// denial of the opponent's threat, with the endgame bonus once the turn reaches the target.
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

// A MAIN choice's score with its turn claiming `noble_slot`.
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
    // A noble visits after any action, not only after a purchase.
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
            // The last slot is the only way to gold when the bank's colors run dry, so it is
            // filled only by a card the reservation makes affordable.
            tier = Tier::Token;
        }
    }
    return {tier, utility};
}

// A CLEANUP choice's score: its return and noble against the board the draw left.
Scored score_cleanup(const Context& context, const TurnChoice& cleanup) {
    const internal::Outlook after =
        internal::cleanup_outlook(context.state, context.catalog, cleanup);
    return {Tier::Progress,
            turn_utility(context, after, after.realized, std::nullopt, cleanup.noble_slot)};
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
            for (const std::optional<std::uint8_t> noble : internal::NobleOptions(choice)) {
                const Scored option = score_main(context, choice.primary, noble);
                if (!scored[index] || ranks_before(option, *scored[index])) scored[index] = option;
            }
        }
    }
    // The anchor deficit is a nonnegative integer that only the actor's own purchases raise,
    // so while an anchor-reducing action or a purchase exists, own turns without a purchase
    // are bounded by the deficit plus the reservation that creates the anchor. Two admitted
    // exceptions can raise it without a purchase: a win-blocking reservation (bounded by the
    // reserve slots) and the lower tiers, used only when neither a purchase nor an anchor
    // reduction exists (every reserved card out of reach, a starved bank, no gold). The
    // known-card deficit bounds that fallback until the opponent removes a market card. A
    // CLEANUP's choices share one tier: its return only completes the turn MAIN chose.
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
