#include "rule_internal.hpp"

#include "cppsml/common/purchase.hpp"

#include "splendor/detail/turn.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace cppsml {
namespace {

using Demand = std::array<double, kGemColorCount>;

Demand demand(const State& state, const Catalog& catalog) {
    Demand result{};
    result.fill(0.75);
    for (const auto card_id : state.market_card_ids) {
        if (!card_id) continue;
        const Card& card = catalog.card(*card_id);
        const double weight = 0.25 + 0.25 * card.tier + 0.35 * card.prestige;
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            result[color] += weight * card.cost[color] / 5.0;
        }
    }
    for (const auto noble_id : state.noble_ids) {
        if (!noble_id) continue;
        const Noble& noble = catalog.noble(*noble_id);
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            result[color] += 0.45 * noble.requirements[color] / 4.0;
        }
    }
    const double mean = std::accumulate(result.begin(), result.end(), 0.0)
        / kGemColorCount;
    for (double& value : result) value /= mean;
    return result;
}

using internal::card_cost_summary;
using internal::CardCostSummary;
using internal::is_buy;
using internal::noble_prestige;
using internal::softmax_float;

bool terminal_buy(const State& state, const Catalog& catalog, const TurnChoice& choice) {
    return is_buy(choice.primary)
        && state.players[state.current_player].prestige
                + internal::reachable_prestige(state, catalog, choice)
            >= kTargetPrestige;
}

// A visible reservation of the card the opponent could buy next turn to reach the target;
// with `require_ten_prestige`, only while the opponent holds at least ten prestige.
bool terminal_block(
    const State& state,
    const Catalog& catalog,
    const Primary& primary,
    const bool require_ten_prestige) {
    if (primary.family != PrimaryFamily::ReserveVisible) return false;
    if (require_ten_prestige && state.players[1 - state.current_player].prestige < 10) {
        return false;
    }
    return internal::denies_immediate_win(state, catalog, primary);
}

double scarcity_cost(
    const State& state,
    const PlayerState& player,
    const Card& card) {
    const CardCostSummary cost = card_cost_summary(player, card);
    double result = 0.0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        const double supply = 1.0 + state.bank_tokens[color];
        result += cost.need[color] / supply
            + 0.15 * cost.need[color] * cost.need[color] / supply;
    }
    return result;
}

double token_progress(
    const State& state,
    const Catalog& catalog,
    const Primary& primary,
    const Demand& values,
    const unsigned market_gap) {
    const PlayerState& player = state.players[state.current_player];
    double result = 0.0;
    const double gold_demand = *std::max_element(values.begin(), values.end());
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        result += primary.token_delta[color]
            * (color == static_cast<std::size_t>(Color::Gold) ? gold_demand : values[color]);
    }
    if (market_gap == 0) return result;
    unsigned after = market_gap;
    PlayerState projected = player;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        projected.tokens[color] = static_cast<std::uint8_t>(
            static_cast<int>(projected.tokens[color]) + primary.token_delta[color]);
    }
    for (const auto card_id : state.market_card_ids) {
        if (card_id) after = std::min(after, purchase_deficit(projected, catalog.card(*card_id)));
        if (after == 0) break;
    }
    result += 1.5 * (market_gap - after);
    return result;
}

// A MAIN primary's engine-builder utility with its turn claiming `noble_slot`.
double primary_utility(
    const State& state,
    const Catalog& catalog,
    const Primary& primary,
    const std::optional<std::uint8_t> noble_slot,
    const Demand& values,
    const unsigned market_gap) {
    const PlayerState& actor = state.players[state.current_player];
    switch (primary.family) {
        case PrimaryFamily::BuyVisible:
        case PrimaryFamily::BuyReserved: {
            const Card& card = catalog.card(*primary.target_card_id);
            const std::uint16_t noble = noble_prestige(state, catalog, noble_slot);
            const std::uint16_t score_after = actor.prestige + card.prestige + noble;
            const int paid = std::accumulate(primary.payment.begin(), primary.payment.end(), 0);
            return 20.0 + 7.0 * card.prestige + 6.0 * noble
                + 2.4 * values[static_cast<std::size_t>(card.bonus)] - 0.05 * paid
                + (score_after >= kTargetPrestige
                       ? 50.0 + score_after - kTargetPrestige
                       : 0.0)
                + (primary.family == PrimaryFamily::BuyReserved ? 1.0 : 0.0);
        }
        case PrimaryFamily::Take:
            if (is_null_take(primary)) return -100.0;
            return 4.0 + 0.2 * token_progress(state, catalog, primary, values, market_gap);
        case PrimaryFamily::ReserveVisible: {
            const Card& card = catalog.card(*primary.target_card_id);
            if (terminal_block(state, catalog, primary, true)) {
                return 35.0 + 4.0 * card.prestige;
            }
            const double phase = std::clamp(
                static_cast<double>(std::max(state.players[0].prestige, state.players[1].prestige))
                    / kTargetPrestige,
                0.0, 1.0);
            return -6.0 - 4.0 * reserve_count(actor)
                + (1.0 - phase)
                    * (0.4 * card.prestige
                       + 0.96 * values[static_cast<std::size_t>(card.bonus)])
                - 0.5 * scarcity_cost(state, actor, card)
                + (primary.token_delta[static_cast<std::size_t>(Color::Gold)] > 0 ? 0.5 : 0.0);
        }
        case PrimaryFamily::PassForced: return -50.0;
        case PrimaryFamily::ReserveBlind:
            // The teacher never reserves blind: the prior leaves the family out.
            break;
    }
    throw std::logic_error("the teacher has no utility for this primary");
}

// These means use only the best two nobles or three card routes. Keep those values
// in descending order (including ties), the same order used for the floating-point sum.
template <std::size_t N>
struct TopMean {
    std::array<double, N> best{};
    std::size_t count{};

    void add(double value) {
        if (count == N && value <= best.back()) return;
        if (count < N) ++count;
        std::size_t i = count - 1;
        while (i && value > best[i - 1]) {
            best[i] = best[i - 1];
            --i;
        }
        best[i] = value;
    }

    double mean() const {
        return count ? std::accumulate(best.begin(), best.begin() + count, 0.0) / count : 0.0;
    }
};

double engine(const PlayerState& player, const Demand& values) {
    double result = 0.45 * player.purchased_cards;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        result += player.bonuses[color] * values[color];
    }
    return result;
}

struct CardOutlook {
    double future;
    double liquidity;
};

CardOutlook card_outlook(
    const State& state,
    const Catalog& catalog,
    const std::uint8_t seat,
    const Demand& values) {
    const PlayerState& player = state.players[seat];
    TopMean<3> routes;
    int affordable = 0;
    int near = 0;
    const auto consider = [&](const Card& card) {
        const CardCostSummary cost = card_cost_summary(player, card);
        affordable += cost.affordable;
        near += cost.affordability_gap == 1 || cost.affordability_gap == 2;
        routes.add(1.8 * card.prestige + 0.25 * card.tier
            + 0.7 * values[static_cast<std::size_t>(card.bonus)]
            + (cost.affordable ? 0.6 : 0.0) - 0.75 * cost.affordability_gap
            - 0.05 * cost.discounted_cost);
    };
    for (const auto id : state.market_card_ids) if (id) consider(catalog.card(*id));
    for (const auto& reserve : player.reserves) {
        if (reserve && reserve->card_id) consider(catalog.card(*reserve->card_id));
    }
    int distinct = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        distinct += player.tokens[color] != 0;
    }
    return {routes.mean(), 0.35 * std::min(affordable, 5) + 0.18 * std::min(near, 8)
        + 0.15 * player.tokens[static_cast<std::size_t>(Color::Gold)] + 0.08 * distinct};
}

double noble_value(
    const State& state,
    const Catalog& catalog,
    const std::uint8_t seat) {
    TopMean<2> values;
    for (const auto id : state.noble_ids) {
        if (!id) continue;
        const Noble& noble = catalog.noble(*id);
        int total = 0;
        int covered = 0;
        int missing = 0;
        for (std::size_t color = 0; color < kGemColorCount; ++color) {
            total += noble.requirements[color];
            covered += std::min<int>(noble.requirements[color], state.players[seat].bonuses[color]);
            missing += std::max<int>(0, noble.requirements[color] - state.players[seat].bonuses[color]);
        }
        if (total != 0) values.add(2.0 * noble.prestige * covered / total - 0.25 * missing);
    }
    return values.mean();
}

// `root_player`'s value of `state`: a completed turn, or a turn still owing its draw (its
// vacated slot or unrevealed reservation as the turn start knows it, its cleanup not yet
// chosen).
double leaf(
    const State& state,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::uint8_t root_player) {
    if (const auto terminal = terminal_facts(state, max_game_plies)) {
        const std::optional<std::uint8_t> winner = sole_winner(terminal->winners);
        if (!winner) return 0.0;
        return *winner == root_player ? 1000.0 : -1000.0;
    }
    const std::uint8_t opponent = static_cast<std::uint8_t>(1 - root_player);
    const Demand values = demand(state, catalog);
    const PlayerState& root = state.players[root_player];
    const PlayerState& other = state.players[opponent];
    const double phase = std::clamp(
        static_cast<double>(std::max(root.prestige, other.prestige)) / kTargetPrestige,
        0.0, 1.0);
    const int overflow = std::max(0, static_cast<int>(token_count(root)) - 10)
        - std::max(0, static_cast<int>(token_count(other)) - 10);
    const auto own = card_outlook(state, catalog, root_player, values);
    const auto opp = card_outlook(state, catalog, opponent, values);
    return (5.0 + 10.0 * phase) * (static_cast<int>(root.prestige) - other.prestige)
        + 3.6 * (engine(root, values) - engine(other, values))
        + own.future - opp.future
        + 0.9 * (noble_value(state, catalog, root_player) - noble_value(state, catalog, opponent))
        + 0.7 * (own.liquidity - opp.liquidity)
        - 2.5 * overflow;
}

// The `width` most probable choices with positive mass, most probable first.
std::vector<std::size_t> top_k_indices(
    const std::vector<float>& probabilities,
    const std::size_t width) {
    const auto candidates = std::views::iota(std::size_t{0}, probabilities.size());
    std::vector<std::size_t> indices(std::min(width, probabilities.size()));
    std::partial_sort_copy(candidates.begin(), candidates.end(), indices.begin(), indices.end(),
        [&](const auto left, const auto right) {
            if (probabilities[left] == probabilities[right]) return left < right;
            return probabilities[left] > probabilities[right];
        });
    while (!indices.empty() && probabilities[indices.back()] == 0.0F) indices.pop_back();
    return indices;
}

// The engine-builder prior over a MAIN decision's choices: a choice is worth its best
// noble claim, and blind reservations are outside the support.
std::vector<float> engine_builder_prior(
    const State& state,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices) {
    const Demand values = demand(state, catalog);
    // All takes project from the same market. If any card is already affordable, no
    // take can improve the minimum gap. An empty market likewise contributes nothing.
    unsigned market_gap = std::numeric_limits<unsigned>::max();
    for (const auto id : state.market_card_ids) {
        if (id) market_gap = std::min(market_gap, purchase_deficit(
            state.players[state.current_player], catalog.card(*id)));
        if (!market_gap) break;
    }
    if (market_gap == std::numeric_limits<unsigned>::max()) market_gap = 0;
    std::vector<double> utilities(choices.size(), internal::kOutsideSupport);
    for (std::size_t index = 0; index < choices.size(); ++index) {
        const TurnChoice& choice = choices[index];
        if (is_blind_reservation(choice)) continue;
        double best = std::numeric_limits<double>::lowest();
        for (const std::optional<std::uint8_t> noble : internal::NobleOptions(choice)) {
            best = std::max(best, primary_utility(state, catalog, choice.primary, noble, values, market_gap));
        }
        utilities[index] = best;
    }
    return internal::softmax_float(std::move(utilities), 1.0);
}

// The best cleanup of a CLEANUP decision for its actor by the teacher's leaf, as the
// lookahead assumes the actor, whichever seat it is, completes its turn.
TurnStep best_cleanup(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    std::vector<TurnChoice> cleanups;
    detail::legal_choices(decision, catalog, cleanups);
    const std::uint8_t actor = decision.state.current_player;
    std::optional<TurnStep> best;
    double best_value = std::numeric_limits<double>::lowest();
    for (const TurnChoice& cleanup : cleanups) {
        TurnStep step = apply_cleanup(decision, cleanup, max_game_plies, catalog);
        const double value = leaf(step.decision.state, max_game_plies, catalog, actor);
        if (!best || value > best_value) {
            best_value = value;
            best = std::move(step);
        }
    }
    return std::move(*best);
}

// Where one lookahead turn leaves the game. A turn that owes a draw stops the lookahead at
// its primary's state: the draw is unknown at the turn start, and its cleanup is taken after
// it. Otherwise the turn completes, its discretionary cleanup by `best_cleanup`. The next
// turn is expandable only when its actor's choices are known: a reservation that actor
// holds concealed from the root seat hides them.
struct Afterstate {
    State state;
    bool expandable{};
};

Afterstate play_turn(
    const Decision& decision,
    const TurnChoice& choice,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    MainOutcome outcome = apply_main(decision, choice, max_game_plies, catalog);
    if (outcome.terminal || outcome.awaiting_draw()) return {std::move(outcome.state), false};
    TurnStep step = resolve_main(std::move(outcome), std::nullopt, max_game_plies, catalog);
    if (step.decision.phase == DecisionPhase::Cleanup) {
        step = best_cleanup(step.decision, max_game_plies, catalog);
    }
    const bool expandable = !step.terminal
        && knows_own_reserves(step.decision.state, step.decision.state.current_player);
    return {std::move(step.decision.state), expandable};
}

// Fold the minimax tree as it is visited. Once a reply has contributed its minimum
// and best continuation, the teacher never reads its individual descendant values.
double continuation(
    const Decision& root,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const TeacherConfig& config,
    const TurnChoice& root_action,
    const double baseline,
    const std::uint8_t root_player) {
    Afterstate after_root = play_turn(root, root_action, max_game_plies, catalog);
    // Expandable nodes have a normalized prior and positive widths: each extremum
    // below sees at least one supported child.
    double opponent = std::numeric_limits<double>::infinity();
    double self_continuation = opponent;
    if (after_root.expandable) {
        const Decision reply_decision{std::move(after_root.state), DecisionPhase::Main};
        std::vector<TurnChoice> replies;
        detail::legal_choices(reply_decision, catalog, replies);
        const auto reply_indices = top_k_indices(
            engine_builder_prior(reply_decision.state, catalog, replies), config.opponent_top_k);
        std::vector<TurnChoice> continuations;
        for (const auto index : reply_indices) {
            Afterstate reply = play_turn(reply_decision, replies[index], max_game_plies, catalog);
            const double value = leaf(reply.state, max_game_plies, catalog, root_player) - baseline;
            opponent = std::min(opponent, value);
            double best = value;
            if (config.max_depth_plies == 3 && reply.expandable) {
                const Decision decision{std::move(reply.state), DecisionPhase::Main};
                detail::legal_choices(decision, catalog, continuations);
                best = -std::numeric_limits<double>::infinity();
                for (const auto action : top_k_indices(
                        engine_builder_prior(decision.state, catalog, continuations),
                        config.self_continuation_top_k)) {
                    const auto next = play_turn(decision, continuations[action], max_game_plies, catalog);
                    best = std::max(best, leaf(next.state, max_game_plies, catalog, root_player) - baseline);
                }
            }
            self_continuation = std::min(self_continuation, best);
        }
    } else {
        opponent = self_continuation = leaf(after_root.state, max_game_plies, catalog, root_player) - baseline;
    }
    if (config.max_depth_plies == 2) return config.depth2_opponent_scale * opponent;
    return config.depth3_self_weight * self_continuation
        + (1.0 - config.depth3_self_weight) * opponent;
}

struct RootClassification {
    bool forced{};
    double adjustment{};
};

RootClassification classify_root(
    const State& state,
    const Catalog& catalog,
    const TurnChoice& choice) {
    const Primary& primary = choice.primary;
    if (primary.family == PrimaryFamily::PassForced || is_null_take(primary)) {
        return {true, 0.0};
    }
    if (terminal_buy(state, catalog, choice)) return {true, 160.0};
    if (is_buy(primary) && choice.eligible_nobles != 0) return {true, 80.0};
    if (terminal_block(state, catalog, primary, false)) return {true, 120.0};
    return {false, 0.0};
}

// A MAIN decision: the engine-builder prior refined by a top-k minimax over the turns that
// follow, blind reservations outside the support.
std::vector<float> main_policy(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const TeacherConfig& teacher_config) {
    const State& state = decision.state;
    const std::vector<float> prior = engine_builder_prior(state, catalog, choices);
    std::vector<bool> selected(prior.size());
    for (const std::size_t index : top_k_indices(prior, teacher_config.root_top_k)) {
        selected[index] = true;
    }
    const std::uint8_t root_player = state.current_player;
    const double baseline = leaf(state, max_game_plies, catalog, root_player);
    std::vector<double> scores(prior.size(), internal::kOutsideSupport);
    for (std::size_t index = 0; index < prior.size(); ++index) {
        if (is_blind_reservation(choices[index])) continue;
        double score = std::log(std::max<double>(
            prior[index], teacher_config.prior_probability_floor));
        const RootClassification classification =
            classify_root(state, catalog, choices[index]);
        if (selected[index] || classification.forced) {
            score += continuation(
                decision, max_game_plies, catalog, teacher_config, choices[index], baseline,
                root_player) + classification.adjustment;
        }
        scores[index] = score;
    }
    return internal::softmax_float(std::move(scores), teacher_config.output_temperature);
}

// A CLEANUP decision: each return and noble by the leaf value of the turn it completes.
std::vector<float> cleanup_policy(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const TeacherConfig& teacher_config) {
    const std::uint8_t actor = decision.state.current_player;
    const double baseline = leaf(decision.state, max_game_plies, catalog, actor);
    std::vector<double> scores;
    scores.reserve(choices.size());
    for (const TurnChoice& cleanup : choices) {
        const TurnStep step = apply_cleanup(decision, cleanup, max_game_plies, catalog);
        scores.push_back(leaf(step.decision.state, max_game_plies, catalog, actor) - baseline);
    }
    return softmax_float(std::move(scores), teacher_config.output_temperature);
}

}  // namespace

std::vector<float> internal::teacher_law(
    const Decision& decision,
    const std::uint32_t max_game_plies,
    const Catalog& catalog,
    const std::span<const TurnChoice> choices,
    const TeacherConfig& config) {
    if (choices.size() == 1) return {1.0F};
    return decision.phase == DecisionPhase::Main
        ? main_policy(decision, max_game_plies, catalog, choices, config)
        : cleanup_policy(decision, max_game_plies, catalog, choices, config);
}

}  // namespace cppsml
