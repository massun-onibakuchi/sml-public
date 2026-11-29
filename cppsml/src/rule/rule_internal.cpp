#include "rule_internal.hpp"

#include "cppsml/common/turn_outcome.hpp"
#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace cppsml::internal {
namespace {

constexpr std::size_t kGold = static_cast<std::size_t>(Color::Gold);
constexpr int kTakeWidth = 3;

}  // namespace

std::vector<float> softmax_float(std::vector<double> logits, const double temperature) {
    if (logits.empty()) throw std::invalid_argument("softmax input is empty");
    const double maximum = *std::max_element(logits.begin(), logits.end());
    if (maximum == kOutsideSupport) throw std::logic_error("a rule policy left every choice out");
    double sum = 0.0;
    for (double& logit : logits) {
        logit = std::exp((logit - maximum) / temperature);
        sum += logit;
    }
    std::vector<float> result(logits.size());
    for (std::size_t index = 0; index < logits.size(); ++index) {
        result[index] = static_cast<float>(logits[index] / sum);
    }
    const double float_sum = std::accumulate(result.begin(), result.end(), 0.0);
    if (!std::isfinite(float_sum) || float_sum <= 0.0) {
        throw std::logic_error("softmax produced an invalid float distribution");
    }
    for (float& value : result) value = static_cast<float>(value / float_sum);
    return result;
}

CardCostSummary card_cost_summary(const PlayerState& player, const Card& card) noexcept {
    CardCostSummary result;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        result.need[color] = static_cast<std::uint8_t>(std::max(
            0, static_cast<int>(card.cost[color]) - player.bonuses[color]));
        result.discounted_cost += result.need[color];
    }
    result.affordability_gap = static_cast<std::uint16_t>(purchase_deficit(player, card));
    result.affordable = result.affordability_gap == 0;
    return result;
}

bool noble_claimable(
    const PlayerState& player,
    const Noble& noble,
    const Card& bought_card) noexcept {
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        const std::uint8_t extra =
            static_cast<std::size_t>(bought_card.bonus) == color ? 1 : 0;
        if (player.bonuses[color] + extra < noble.requirements[color]) return false;
    }
    return true;
}

std::uint16_t first_claimable_noble_prestige(
    const State& state,
    const Catalog& catalog,
    const PlayerState& player,
    const Card& bought_card,
    const std::optional<std::uint8_t> excluded_slot) noexcept {
    for (std::uint8_t slot = 0; slot < kMaxVisibleNobles; ++slot) {
        if (!state.noble_ids[slot] || excluded_slot == slot) continue;
        const Noble& noble = catalog.noble(*state.noble_ids[slot]);
        if (noble_claimable(player, noble, bought_card)) return noble.prestige;
    }
    return 0;
}

std::vector<std::uint16_t> known_market_and_player_reserve_cards(
    const State& state,
    const std::uint8_t seat) {
    std::vector<std::uint16_t> result;
    result.reserve(kMarketSlotCount + kReserveSlotsPerPlayer);
    for (const auto id : state.market_card_ids) if (id) result.push_back(*id);
    for (const auto& reserve : state.players.at(seat).reserves) {
        if (reserve && reserve->card_id) result.push_back(*reserve->card_id);
    }
    return result;
}

std::uint16_t reachable_prestige(
    const State& state,
    const Catalog& catalog,
    const TurnChoice& choice) {
    std::uint16_t noble = 0;
    for (const std::optional<std::uint8_t> slot : NobleOptions(choice)) {
        noble = std::max(noble, noble_prestige(state, catalog, slot));
    }
    return noble + (is_buy(choice.primary) ? catalog.card(*choice.primary.target_card_id).prestige : 0);
}

Acquisition acquisition(const Bank& bank, const PlayerState& player, const Card& card) {
    std::array<int, kGemColorCount> remaining{};
    int discounted = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        const int need = std::max(
            0, static_cast<int>(card.cost[color]) - player.bonuses[color]);
        discounted += need;
        remaining[color] = std::max(0, need - player.tokens[color]);
    }
    // A payment is tokens only, so a discounted cost above the hold cap needs bonuses first.
    if (discounted > 10) return {};
    // Gold is the only token covering a color the bank cannot supply, so bank-blocked
    // deficits come first; surplus gold then shortens the slowest color.
    int gold = player.tokens[kGold];
    for (std::size_t color = 0; color < kGemColorCount && gold > 0; ++color) {
        const int blocked = std::min(
            gold, std::max(0, remaining[color] - static_cast<int>(bank[color])));
        remaining[color] -= blocked;
        gold -= blocked;
    }
    for (; gold > 0; --gold) {
        const auto largest = std::max_element(remaining.begin(), remaining.end());
        if (*largest == 0) break;
        --*largest;
    }
    int missing = 0;
    int residual = 0;
    int slowest = 0;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        const int available = std::min(remaining[color], static_cast<int>(bank[color]));
        missing += remaining[color] - available;
        residual += available;
        slowest = std::max(
            slowest, available - (bank[color] >= 4 && available >= 2 ? 1 : 0));
    }
    const int reserves_free = static_cast<int>(kReserveSlotsPerPlayer)
        - static_cast<int>(reserve_count(player));
    if (missing > std::min(reserves_free, static_cast<int>(bank[kGold]))) return {};
    const int spread = (residual + kTakeWidth - 1) / kTakeWidth;
    return Acquisition{
        true, static_cast<double>(missing + std::max(slowest, spread)), residual};
}

Outlook main_outlook(
    const State& state,
    const Catalog& catalog,
    const Primary& primary,
    const std::optional<std::uint8_t> noble_slot) {
    Outlook result{
        state.bank_tokens, state.players[state.current_player], {}, {}, 0.0};
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        const int delta = primary.token_delta[color];
        result.player.tokens[color] = static_cast<std::uint8_t>(
            static_cast<int>(result.player.tokens[color]) + delta);
        result.bank[color] = static_cast<std::uint8_t>(
            static_cast<int>(result.bank[color]) - delta);
    }
    if (primary.family == PrimaryFamily::ReserveVisible) {
        for (auto& slot : result.player.reserves) {
            if (slot) continue;
            slot = Reserve{*primary.source_tier, primary.target_card_id, false};
            break;
        }
        result.secured = primary.target_card_id;
    }
    if (is_buy(primary)) {
        const Card& card = catalog.card(*primary.target_card_id);
        for (std::size_t color = 0; color < kTokenColorCount; ++color) {
            const int paid = primary.payment[color];
            result.player.tokens[color] = static_cast<std::uint8_t>(
                static_cast<int>(result.player.tokens[color]) - paid);
            result.bank[color] = static_cast<std::uint8_t>(
                static_cast<int>(result.bank[color]) + paid);
        }
        ++result.player.bonuses[static_cast<std::size_t>(card.bonus)];
        ++result.player.purchased_cards;
        if (primary.reserve_slot) {
            result.player.reserves[*primary.reserve_slot].reset();
        }
        result.bought = primary.target_card_id;
        result.realized = static_cast<double>(card.prestige)
            + noble_prestige(state, catalog, noble_slot);
    }
    return result;
}

Outlook cleanup_outlook(const State& state, const Catalog& catalog, const TurnChoice& cleanup) {
    Outlook result{
        state.bank_tokens, state.players[state.current_player], {}, {}, 0.0};
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        result.player.tokens[color] =
            static_cast<std::uint8_t>(result.player.tokens[color] - cleanup.returned[color]);
        result.bank[color] = static_cast<std::uint8_t>(result.bank[color] + cleanup.returned[color]);
    }
    result.realized = noble_prestige(state, catalog, cleanup.noble_slot);
    return result;
}

bool denies_immediate_win(
    const State& state,
    const Catalog& catalog,
    const Primary& primary) {
    const PlayerState& player = state.players[1 - state.current_player];
    const Card& card = catalog.card(*primary.target_card_id);
    if (!card_cost_summary(player, card).affordable) return false;
    return player.prestige + card.prestige
            + first_claimable_noble_prestige(state, catalog, player, card)
        >= kTargetPrestige;
}

std::optional<int> closing_outcome(
    const Decision& decision,
    const TurnChoice& choice,
    const std::uint32_t max_game_plies,
    const Catalog& catalog) {
    const State& state = decision.state;
    if (!closes_round(state)) return std::nullopt;
    if (!state.endgame_triggered) {
        const int gained = decision.phase == DecisionPhase::Main
            ? reachable_prestige(state, catalog, choice)
            : noble_prestige(state, catalog, choice.noble_slot);
        if (static_cast<int>(state.players[state.current_player].prestige) + gained
            < kTargetPrestige) {
            return std::nullopt;
        }
    }
    const std::optional<std::array<double, kMaxPlayers>> utility =
        exact_turn_outcome(decision, choice, max_game_plies, catalog);
    if (!utility) return std::nullopt;
    const double own = (*utility)[state.current_player];
    return own > 0.0 ? 1 : own < 0.0 ? -1 : 0;
}

}  // namespace cppsml::internal
