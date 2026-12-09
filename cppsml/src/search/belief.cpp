#include "belief_internal.hpp"

#include "splendor/seed.hpp"
#include "cppsml/common/game.hpp"
#include "draw_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace cppsml::internal {
namespace {

bool assigned(const Allocation& allocation, const std::uint8_t seat, const std::uint8_t slot) {
    return std::any_of(allocation.begin(), allocation.end(), [&](const HiddenCard& hidden) {
        return hidden.seat == seat && hidden.slot == slot;
    });
}

CardSet unassigned_pool(const State& state, const std::uint8_t tier,
                        const Allocation& allocation, const Catalog& catalog) {
    auto pool = world_deck(state.unknown_card_ids & catalog.card_ids_for_tier(tier), allocation);
    if (pool.empty()) throw std::logic_error("no unknown card for a concealed reserve");
    return pool;
}

// Proportional to weight, uniform when all weights are zero.
std::uint16_t pick_card(const CardSet& pool, const std::array<float, kCardCount>* weight,
                        const std::uint64_t word) {
    if (weight) {
        double total = 0.0;
        for (const std::uint16_t card : pool) total += std::max(0.0F, (*weight)[card]);
        if (total > 0.0) {
            double cursor = u01(word) * total;
            std::uint16_t last = pool.front();
            for (const std::uint16_t card : pool) {
                const double mass = std::max(0.0F, (*weight)[card]);
                if (mass <= 0.0) continue;
                last = card;
                if (cursor < mass) return card;
                cursor -= mass;
            }
            return last;  // rounding past the last weighted card
        }
    }
    return pool[uniform_index(pool.size(), word)];
}

const std::array<float, kCardCount>* belief_of(
    std::span<const ConcealedBelief> belief, const std::uint8_t seat, const std::uint8_t slot) {
    for (const ConcealedBelief& entry : belief) {
        if (entry.seat == seat && entry.slot == slot) return &entry.weight;
    }
    return nullptr;
}

void draw_unassigned(
    const State& state,
    std::span<const ConcealedBelief> belief,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation) {
    for (std::uint8_t seat = 0; seat < kPlayerCount; ++seat) {
        const auto& reserves = state.players[seat].reserves;
        for (std::uint8_t slot = 0; slot < reserves.size(); ++slot) {
            const auto& reserve = reserves[slot];
            if (!reserve || !reserve->concealed || assigned(allocation, seat, slot)) continue;
            const auto pool = unassigned_pool(state, reserve->tier, allocation, catalog);
            const std::uint16_t card = pick_card(pool, belief_of(belief, seat, slot), draws.next());
            allocation.push_back(HiddenCard{seat, slot, card, false});
        }
    }
}

}  // namespace

void own_secrets(const Decision& view, const std::uint8_t seat, Allocation& secrets) {
    secrets.clear();
    const auto& reserves = view.state.players[seat].reserves;
    for (std::uint8_t slot = 0; slot < reserves.size(); ++slot) {
        const auto& reserve = reserves[slot];
        if (reserve && reserve->concealed) {
            secrets.push_back(HiddenCard{seat, slot, *reserve->card_id, true});
        }
    }
}

SeatType seat_type(const Allocation& allocation, const std::uint8_t seat) {
    SeatType type = kNoConcealedCard;
    for (const HiddenCard& hidden : allocation) {
        if (hidden.seat == seat) type[hidden.slot] = hidden.card;
    }
    return type;
}

bool holds_fixed(const Allocation& allocation) {
    return std::any_of(allocation.begin(), allocation.end(), [](const HiddenCard& hidden) {
        return hidden.fixed;
    });
}

void draw_root_world(
    const Decision& public_decision,
    const Allocation& secrets,
    const std::span<const ConcealedBelief> belief,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation) {
    allocation = secrets;
    draw_unassigned(public_decision.state, belief, draws, catalog, allocation);
}

void draw_public_world(
    const Decision& public_decision,
    const std::uint8_t root_seat,
    const double quantile,
    const std::span<const ConcealedBelief> belief,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation) {
    allocation.clear();
    const State& state = public_decision.state;
    const auto& reserves = state.players[root_seat].reserves;
    // Mixed radix: digit j picks reserve j's card among the tier cards left by earlier digits.
    double count = 1.0;
    std::array<std::size_t, kReserveSlotsPerPlayer> radix{};
    std::array<std::uint8_t, kTierCount> taken{};
    for (std::uint8_t slot = 0; slot < reserves.size(); ++slot) {
        const auto& reserve = reserves[slot];
        if (!reserve || !reserve->concealed) continue;
        const auto size = (state.unknown_card_ids & catalog.card_ids_for_tier(reserve->tier)).size();
        radix[slot] = size - taken[reserve->tier - 1]++;
        count *= static_cast<double>(radix[slot]);
    }
    auto index = static_cast<std::uint64_t>(std::min(count - 1.0, std::floor(quantile * count)));
    for (std::uint8_t slot = 0; slot < reserves.size(); ++slot) {
        const auto& reserve = reserves[slot];
        if (!reserve || !reserve->concealed) continue;
        const auto pool = unassigned_pool(state, reserve->tier, allocation, catalog);
        const std::size_t digit = static_cast<std::size_t>(index % radix[slot]);
        index /= radix[slot];
        if (digit >= pool.size()) throw std::logic_error("a stratified identity is out of range");
        allocation.push_back(HiddenCard{root_seat, slot, pool[digit], false});
    }
    draw_unassigned(state, belief, draws, catalog, allocation);
}

void seat_view(
    const Decision& public_decision,
    const SeatType& type,
    Decision& view) {
    view = public_decision;
    const auto actor = view.state.current_player;
    for (std::size_t slot = 0; slot < type.size(); ++slot) {
        const auto card = type[slot];
        if (card == kNoCard) continue;
        view.state.players[actor].reserves[slot]->card_id = card;
        view.state.unknown_card_ids.erase(card);
    }
}

void world_view(
    const Decision& public_decision,
    const Allocation& allocation,
    Decision& view,
    const bool clear_other_concealed) {
    view = public_decision;
    const std::uint8_t actor = view.state.current_player;
    for (const HiddenCard& hidden : allocation) {
        auto& reserve = *view.state.players[hidden.seat].reserves[hidden.slot];
        reserve.card_id = hidden.card;
        if (clear_other_concealed && hidden.seat != actor) {
            reserve.concealed = false;
        }
        view.state.unknown_card_ids.erase(hidden.card);
    }
}

CardSet world_deck(CardSet pool, const Allocation& allocation) {
    for (const auto& hidden : allocation) pool.erase(hidden.card);
    return pool;
}

void reveal(Allocation& allocation, const std::uint8_t seat, const std::uint8_t slot) {
    std::erase_if(allocation, [&](const HiddenCard& hidden) {
        return hidden.seat == seat && hidden.slot == slot;
    });
}

}  // namespace cppsml::internal
