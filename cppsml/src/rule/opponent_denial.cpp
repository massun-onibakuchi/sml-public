#include "rule_internal.hpp"
#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cppsml {
namespace {

using internal::acquisition;
using internal::Acquisition;
using internal::Bank;
using internal::card_cost_summary;
using internal::is_buy;

// Every constant is contract-bound.
constexpr double kOwnDiscount = 0.9;
constexpr std::array<double, 2> kOwnWeights{1.0, 0.4};
constexpr double kBonusValue = 0.25;  // engine worth beyond prestige
constexpr double kSnipeRisk = 0.6;  // Fraction of contested card value retained.
constexpr double kDenialWeight = 0.75;
constexpr double kDenialCap = 2.0;
constexpr double kEngineDiscount = 0.6;
constexpr double kEngineBonus = 0.5;
constexpr std::array<double, 2> kEngineWeights{1.0, 0.5};
constexpr double kAnchorDiscount = 0.8;
constexpr double kAnchorOpportunity = 0.3;
constexpr double kRushDiscount = 0.75;
constexpr std::array<double, 2> kRushWeights{1.0, 0.4};
constexpr double kReserveOccupancy = 0.2;
constexpr double kDecisiveValue = 1000.0;
constexpr double kEndgameValue = 30.0;
constexpr std::uint16_t kMaxTurnPrestige = 8;  // five-prestige card + three-prestige noble
constexpr int kMaxDeficitCost = 10;
constexpr double kLogitScale = 10.0;

template <std::size_t N>
void keep_best(std::array<double, N>& best, double score) {
    for (double& slot : best) {
        if (score > slot) std::swap(score, slot);
    }
}

template <std::size_t N>
double weighted(const std::array<double, N>& best, const std::array<double, N>& weights) {
    double result = 0.0;
    for (std::size_t index = 0; index < N; ++index) result += weights[index] * best[index];
    return result;
}

// Depth-zero board after a candidate; refills unknown.
struct Board {
    const State& state;
    const Catalog& catalog;
    const Bank& bank;
    std::optional<std::uint16_t> removed;
    std::optional<std::uint8_t> claimed_slot;
};

double claim_value(const Board& board, const PlayerState& player, const Card& card) {
    return internal::first_claimable_noble_prestige(
        board.state, board.catalog, player, card, board.claimed_slot);
}

template <typename Visit>
void for_each_reachable_card(const Board& board, const PlayerState& player, Visit&& visit) {
    for (const auto card_id : board.state.market_card_ids) {
        if (card_id && card_id != board.removed) visit(board.catalog.card(*card_id), false);
    }
    for (const auto& reserve : player.reserves) {
        if (reserve && reserve->card_id) visit(board.catalog.card(*reserve->card_id), true);
    }
}

// Best two next buys, discounted per own turn.
double own_plan(const Board& board, const PlayerState& player) {
    const PlayerState& opponent = board.state.players[1 - board.state.current_player];
    std::array<double, kOwnWeights.size()> best{};
    for_each_reachable_card(board, player, [&](const Card& card, const bool reserved) {
        const Acquisition reach = acquisition(board.bank, player, card);
        if (!reach.reachable) return;
        const double risk = !reserved && card_cost_summary(opponent, card).affordable
            ? kSnipeRisk
            : 1.0;
        const double value = card.prestige + claim_value(board, player, card) + kBonusValue;
        keep_best(best, value * risk * std::pow(kOwnDiscount, reach.turns));
    });
    return weighted(best, kOwnWeights);
}

double engine_prospect(const Board& board, const PlayerState& opponent) {
    std::array<double, kEngineWeights.size()> best{};
    for_each_reachable_card(board, opponent, [&](const Card& card, bool) {
        const Acquisition reach = acquisition(board.bank, opponent, card);
        if (!reach.reachable) return;
        const std::size_t color = static_cast<std::size_t>(card.bonus);
        double enabler = kEngineBonus;
        for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
            if (!board.state.noble_ids[slot] || board.claimed_slot == slot) continue;
            const Noble& noble = board.catalog.noble(*board.state.noble_ids[slot]);
            if (opponent.bonuses[color] >= noble.requirements[color]) continue;
            enabler += static_cast<double>(noble.prestige) / noble_deficit(opponent, noble);
        }
        keep_best(best, enabler * std::pow(kEngineDiscount, reach.turns));
    });
    return weighted(best, kEngineWeights);
}

double anchor_prospect(const Board& board, const PlayerState& opponent) {
    double anchored = 0.0;
    double opportunity = 0.0;
    for_each_reachable_card(board, opponent, [&](const Card& card, const bool reserved) {
        const Acquisition reach = acquisition(board.bank, opponent, card);
        if (!reach.reachable) return;
        const double discount = std::pow(kAnchorDiscount, reach.turns);
        const double value = card.prestige + claim_value(board, opponent, card);
        if (reserved) {
            anchored += (1.0 + value) * discount;
        } else {
            opportunity = std::max(opportunity, value * discount);
        }
    });
    return anchored + kAnchorOpportunity * opportunity;
}

double rush_prospect(const Board& board, const PlayerState& opponent) {
    std::array<double, kRushWeights.size()> best{};
    for_each_reachable_card(board, opponent, [&](const Card& card, bool) {
        const double value = card.prestige + claim_value(board, opponent, card);
        if (value <= 0.0) return;
        const Acquisition reach = acquisition(board.bank, opponent, card);
        if (!reach.reachable) return;
        keep_best(best, value * std::pow(kRushDiscount, reach.turns));
    });
    return weighted(best, kRushWeights);
}

double opponent_prospect(const DenialOpponentProfile profile, const Board& board) {
    const PlayerState& opponent = board.state.players[1 - board.state.current_player];
    switch (profile) {
        case DenialOpponentProfile::EngineBuilder: return engine_prospect(board, opponent);
        case DenialOpponentProfile::ReserveAnchor: return anchor_prospect(board, opponent);
        case DenialOpponentProfile::PointRush: return rush_prospect(board, opponent);
    }
    throw std::logic_error("unknown denial opponent profile");
}

// Payable targets, frozen at the decision.
struct Targets {
    std::array<std::uint16_t, kMarketSlotCount + kReserveSlotsPerPlayer> card_ids{};
    std::size_t size{};
};

Targets eligible_targets(const State& state, const Catalog& catalog) {
    const PlayerState& actor = state.players[state.current_player];
    Targets result;
    const auto consider = [&](const std::optional<std::uint16_t> card_id) {
        if (!card_id) return;
        if (card_cost_summary(actor, catalog.card(*card_id)).discounted_cost > kMaxDeficitCost) {
            return;
        }
        result.card_ids[result.size++] = *card_id;
    };
    for (const auto card_id : state.market_card_ids) consider(card_id);
    for (const auto& reserve : actor.reserves) {
        consider(reserve ? reserve->card_id : std::nullopt);
    }
    return result;
}

// Ascending; lexicographic decrease is the progress measure.
struct Gaps {
    std::array<std::uint16_t, kMarketSlotCount + kReserveSlotsPerPlayer> values{};
    std::size_t size{};

    bool empty() const noexcept { return size == 0; }
    std::uint16_t minimum() const noexcept { return values[0]; }
    bool operator<(const Gaps& other) const noexcept {
        return std::lexicographical_compare(
            values.begin(), values.begin() + size,
            other.values.begin(), other.values.begin() + other.size);
    }
};

Gaps target_gaps(const Targets& targets, const Catalog& catalog, const PlayerState& player) {
    Gaps result;
    result.size = targets.size;
    for (std::size_t index = 0; index < targets.size; ++index) {
        result.values[index] =
            card_cost_summary(player, catalog.card(targets.card_ids[index])).affordability_gap;
    }
    std::sort(result.values.begin(), result.values.begin() + result.size);
    return result;
}

// Only the best class present is sampled; ply-cap truncation stays Open.
enum class Outcome : std::uint8_t { Win, Open, Draw, Loss };

enum class Tier : std::uint8_t {
    Purchase,
    Deficit,
    Spread,
    Reserve,
    Token,
    Idle,
};

struct Scored {
    Outcome outcome{};
    Tier tier{};
    double utility{};
};

bool ranks_before(const Scored& left, const Scored& right) {
    return std::pair{left.outcome, left.tier} < std::pair{right.outcome, right.tier};
}

struct Context {
    const State& state;
    const Catalog& catalog;
    DenialOpponentProfile profile{};
    double plan{};
    double prospect{};
    Targets targets;
    Gaps gaps;
};

Tier non_purchase_tier(
    const Context& context,
    const Primary& primary,
    const PlayerState& after,
    const std::uint16_t noble) {
    if (noble > 0) return Tier::Deficit;
    if (!context.gaps.empty()) {
        const Gaps gaps = target_gaps(context.targets, context.catalog, after);
        if (gaps.minimum() < context.gaps.minimum()) return Tier::Deficit;
        if (gaps < context.gaps) return Tier::Spread;
    }
    return primary.family == PrimaryFamily::ReserveVisible ? Tier::Reserve : Tier::Token;
}

Outcome outcome_class(const int outcome) {
    return outcome > 0 ? Outcome::Win : outcome == 0 ? Outcome::Draw : Outcome::Loss;
}

double turn_utility(
    const Context& context,
    const Board& board,
    const PlayerState& after,
    const double realized,
    const int score,
    const bool exact) {
    const State& state = context.state;
    const double denial = std::clamp(
        kDenialWeight * (context.prospect - opponent_prospect(context.profile, board)),
        -kDenialCap,
        kDenialCap);
    double utility = realized + own_plan(board, after) - context.plan + denial;
    if (!exact && score >= kTargetPrestige) {
        const int opponent = state.players[1 - state.current_player].prestige;
        // An eight-point reply can tie, then win on fewer purchased cards.
        utility += score > opponent + kMaxTurnPrestige ? kDecisiveValue : kEndgameValue;
    }
    return utility;
}

Scored score_main(
    const Context& context,
    const Primary& primary,
    const std::optional<std::uint8_t> noble_slot,
    const std::optional<int> outcome) {
    const State& state = context.state;
    const Catalog& catalog = context.catalog;
    const PlayerState& actor = state.players[state.current_player];
    const internal::Outlook after = internal::main_outlook(state, catalog, primary, noble_slot);
    const bool buy = is_buy(primary);
    const std::optional<std::uint16_t> removed = primary.family != PrimaryFamily::BuyReserved
        ? primary.target_card_id
        : std::nullopt;
    const Board board{state, catalog, after.bank, removed, noble_slot};
    const std::uint16_t noble = internal::noble_prestige(state, catalog, noble_slot);
    const std::uint16_t prestige = buy ? catalog.card(*primary.target_card_id).prestige : 0;
    Scored result{Outcome::Open, Tier::Idle, 0.0};
    if (outcome) result.outcome = outcome_class(*outcome);
    result.utility = turn_utility(
        context, board, after.player, noble + prestige + (buy ? kBonusValue : 0.0),
        actor.prestige + noble + prestige, outcome.has_value());
    if (buy) {
        result.tier = Tier::Purchase;
    } else if (!is_null_take(primary) && primary.family != PrimaryFamily::PassForced) {
        result.tier = non_purchase_tier(context, primary, after.player, noble);
    }
    if (primary.family == PrimaryFamily::ReserveVisible) {
        result.utility -= kReserveOccupancy * static_cast<double>(reserve_count(actor));
    }
    return result;
}

Scored score_cleanup(
    const Context& context,
    const TurnChoice& cleanup,
    const std::optional<int> outcome) {
    const State& state = context.state;
    const internal::Outlook after = internal::cleanup_outlook(state, context.catalog, cleanup);
    const Board board{state, context.catalog, after.bank, std::nullopt, cleanup.noble_slot()};
    Scored result{Outcome::Open, Tier::Purchase, 0.0};
    if (outcome) result.outcome = outcome_class(*outcome);
    result.utility = turn_utility(
        context, board, after.player, after.realized,
        static_cast<int>(state.players[state.current_player].prestige)
            + static_cast<int>(after.realized),
        outcome.has_value());
    return result;
}

bool same_purchase(const TurnChoice& left, const TurnChoice& right) {
    return is_buy(left) && is_buy(right)
        && left.target_card_id() == right.target_card_id();
}

}  // namespace

std::vector<float> internal::opponent_denial_law(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const OpponentDenialConfig& config) {
    const State& state = decision.state;
    const PlayerState& actor = state.players[state.current_player];
    const Board board{state, catalog, state.bank_tokens, std::nullopt, std::nullopt};
    const Targets targets = eligible_targets(state, catalog);
    const Context context{
        state,
        catalog,
        config.opponent_profile,
        own_plan(board, actor),
        opponent_prospect(config.opponent_profile, board),
        targets,
        target_gaps(targets, catalog, actor),
    };
    std::vector<std::optional<Scored>> scored(choices.size());
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const TurnChoice& choice = choices[index];
        if (is_blind_reservation(choice)) continue;
        const std::optional<int> outcome =
            internal::closing_outcome(decision, choice, max_game_plies, catalog);
        if (decision.phase == DecisionPhase::Cleanup) {
            scored[index] = score_cleanup(context, choice, outcome);
            continue;
        }
        const Primary primary = choice.primary();
        for (const std::optional<std::uint8_t> noble : internal::NobleOptions(choice)) {
            const Scored option = score_main(context, primary, noble, outcome);
            if (!scored[index] || ranks_before(option, *scored[index])
                || (!ranks_before(*scored[index], option)
                    && option.utility > scored[index]->utility)) {
                scored[index] = option;
            }
        }
    }
    // Termination is not guaranteed (Token fallback).
    std::optional<Scored> best;
    for (const std::optional<Scored>& row : scored) {
        if (row && (!best || ranks_before(*row, *best))) best = row;
    }
    std::vector<std::size_t> support;
    for (std::size_t index = 0; index < scored.size(); ++index) {
        if (scored[index] && !ranks_before(*best, *scored[index])) support.push_back(index);
    }
    // Payment rows share a card's mass by softmax.
    std::vector<std::size_t> group(support.size());
    std::vector<double> group_logits;
    for (std::size_t member = 0; member < support.size(); ++member) {
        const TurnChoice& row = choices[support[member]];
        const double logit = kLogitScale * scored[support[member]]->utility;
        std::size_t leader = is_buy(row) ? 0 : member;
        while (leader < member && !same_purchase(choices[support[leader]], row)) {
            ++leader;
        }
        if (leader < member) {
            group[member] = group[leader];
            group_logits[group[member]] = std::max(group_logits[group[member]], logit);
        } else {
            group[member] = group_logits.size();
            group_logits.push_back(logit);
        }
    }
    const std::vector<float> group_mass =
        internal::softmax_float(group_logits, config.output_temperature);
    std::vector<double> weights(support.size());
    std::vector<double> group_weight(group_logits.size(), 0.0);
    for (std::size_t member = 0; member < support.size(); ++member) {
        weights[member] = std::exp(
            (kLogitScale * scored[support[member]]->utility - group_logits[group[member]])
            / config.output_temperature);
        group_weight[group[member]] += weights[member];
    }
    std::vector<float> result(choices.size(), 0.0F);
    double total = 0.0;
    for (std::size_t member = 0; member < support.size(); ++member) {
        const float mass = static_cast<float>(
            group_mass[group[member]] * weights[member] / group_weight[group[member]]);
        result[support[member]] = mass;
        total += mass;
    }
    for (float& mass : result) mass = static_cast<float>(mass / total);
    return result;
}

}  // namespace cppsml
