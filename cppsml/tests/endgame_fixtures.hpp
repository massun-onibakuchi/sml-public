#pragma once

#include "splendor/state.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

// Endgame states from ordinary setup, shared by search and proof tests.
namespace cppsml::fixtures {

// Most prestigious card the bank and a ten-token hand cover.
inline std::uint16_t scoring_card(
    const splendor::Catalog& catalog,
    const splendor::State& state,
    const auto& ids) {
    std::optional<std::uint16_t> best;
    for (const std::uint16_t id : ids) {
        const splendor::Card& card = catalog.card(id);
        std::size_t total = 0;
        bool covered = card.prestige > 0;
        for (std::size_t color = 0; color < splendor::kGemColorCount; ++color) {
            total += card.cost[color];
            covered = covered && card.cost[color] <= state.bank_tokens[color];
        }
        if (covered && total <= 10
            && (!best || card.prestige > catalog.card(*best).prestige)) {
            best = id;
        }
    }
    if (!best) throw std::logic_error("no affordable scoring card");
    return *best;
}

inline void hand_cost_to(
    const splendor::Catalog& catalog,
    splendor::State& state,
    const std::uint8_t seat,
    const std::uint16_t card_id) {
    const splendor::Card& card = catalog.card(card_id);
    for (std::size_t color = 0; color < splendor::kGemColorCount; ++color) {
        state.players[seat].tokens[color] = card.cost[color];
        state.bank_tokens[color] -= card.cost[color];
    }
}

// Closer to move; returns the best affordable visible card short of the target. With
// `starting_cards`, the starter has already triggered the endgame with that many cards, so the
// card ties on prestige.
inline std::pair<splendor::State, std::uint16_t> closer_can_score(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies,
    const std::optional<std::uint8_t> starting_cards = std::nullopt) {
    using namespace cppsml;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    state.game_ply = 1;
    state.current_player = static_cast<std::uint8_t>((state.starting_player + 1) % kPlayerCount);
    if (starting_cards) {
        PlayerState& starting = state.players[state.starting_player];
        starting.prestige = kTargetPrestige;
        state.endgame_triggered = true;
        state.endgame_trigger_player = state.starting_player;
        for (std::uint8_t count = 0; count < *starting_cards; ++count) {
            const std::uint16_t id = state.unknown_card_ids.front();
            state.unknown_card_ids.erase(id);
            ++starting.bonuses[static_cast<std::size_t>(catalog.card(id).bonus)];
            ++starting.purchased_cards;
        }
    }
    std::vector<std::uint16_t> market;
    for (const auto& id : state.market_card_ids) {
        if (id) market.push_back(*id);
    }
    const std::uint16_t card = scoring_card(catalog, state, market);
    state.players[state.current_player].prestige = static_cast<std::uint16_t>(
        kTargetPrestige - catalog.card(card).prestige);
    hand_cost_to(catalog, state, state.current_player, card);
    if (!validate_state(state, max_game_plies, catalog)) {
        throw std::logic_error("closer fixture is not a valid decision state");
    }
    return {std::move(state), card};
}

// Starter to move; the closer's reserved card wins on its reply regardless.
inline splendor::State closer_threatens_win(
    const splendor::Catalog& catalog, const std::uint32_t max_game_plies) {
    using namespace cppsml;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    state.game_ply = 2;
    state.current_player = state.starting_player;
    const auto closer = static_cast<std::uint8_t>((state.starting_player + 1) % kPlayerCount);
    const std::uint16_t card = scoring_card(catalog, state, state.unknown_card_ids);
    state.unknown_card_ids.erase(card);
    state.players[closer].reserves[0] = Reserve{catalog.card(card).tier, card, false};
    state.players[closer].prestige = static_cast<std::uint16_t>(
        kTargetPrestige - catalog.card(card).prestige);
    hand_cost_to(catalog, state, closer, card);
    if (!validate_state(state, max_game_plies, catalog)) {
        throw std::logic_error("threat fixture is not a valid decision state");
    }
    return state;
}

// Starter to move can buy the card reaching the target; the closer then loses.
inline std::pair<splendor::State, std::uint16_t> starter_can_close(
    const splendor::Catalog& catalog, const std::uint32_t max_game_plies) {
    using namespace cppsml;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    state.game_ply = 2;
    state.current_player = state.starting_player;
    std::vector<std::uint16_t> market;
    for (const auto& id : state.market_card_ids) {
        if (id) market.push_back(*id);
    }
    const std::uint16_t card = scoring_card(catalog, state, market);
    state.players[state.starting_player].prestige = static_cast<std::uint16_t>(
        kTargetPrestige - catalog.card(card).prestige);
    hand_cost_to(catalog, state, state.starting_player, card);
    if (!validate_state(state, max_game_plies, catalog)) {
        throw std::logic_error("starter fixture is not a valid decision state");
    }
    return {std::move(state), card};
}

// Closer to move can afford two target-reaching visible cards.
inline splendor::State closer_can_score_twice(
    const splendor::Catalog& catalog, const std::uint32_t max_game_plies) {
    using namespace cppsml;
    State state = initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 90210);
    state.game_ply = 1;
    state.current_player = static_cast<std::uint8_t>((state.starting_player + 1) % kPlayerCount);
    std::vector<std::uint16_t> market;
    for (const auto& id : state.market_card_ids) {
        if (id && catalog.card(*id).prestige > 0) market.push_back(*id);
    }
    for (std::size_t first = 0; first < market.size(); ++first) {
        for (std::size_t second = first + 1; second < market.size(); ++second) {
            const Card& a = catalog.card(market[first]);
            const Card& b = catalog.card(market[second]);
            std::array<std::uint8_t, kGemColorCount> hand{};
            std::size_t total = 0;
            bool covered = true;
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                hand[color] = std::max(a.cost[color], b.cost[color]);
                total += hand[color];
                covered = covered && hand[color] <= state.bank_tokens[color];
            }
            if (!covered || total > 10) continue;
            PlayerState& closer = state.players[state.current_player];
            for (std::size_t color = 0; color < kGemColorCount; ++color) {
                closer.tokens[color] = hand[color];
                state.bank_tokens[color] -= hand[color];
            }
            closer.prestige = static_cast<std::uint16_t>(
                kTargetPrestige - std::min(a.prestige, b.prestige));
            if (!validate_state(state, max_game_plies, catalog)) {
                throw std::logic_error("two-card closer fixture is not a valid decision state");
            }
            return state;
        }
    }
    throw std::logic_error("no two visible scoring cards fit one hand");
}

}  // namespace cppsml::fixtures
