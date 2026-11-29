#pragma once

#include "draw_internal.hpp"
#include "tree_internal.hpp"

#include <cstdint>
#include <vector>

// The hidden identities one simulation's world assigns, and how they are drawn
// (docs/specs/search.md, "Beliefs"). A world is its public decision plus these cards.
namespace cppsml::internal {

struct HiddenCard {
    std::uint8_t seat{};
    std::uint8_t slot{};
    std::uint16_t card{};
    // The root seat's own concealed card, held at its true identity by root simulations.
    bool fixed{};
};
using Allocation = std::vector<HiddenCard>;

// `seat`'s concealed identities in its view `view`, each fixed, written over `secrets`.
void own_secrets(const Decision& view, std::uint8_t seat, Allocation& secrets);

SeatType seat_type(const Allocation& allocation, std::uint8_t seat);

bool holds_fixed(const Allocation& allocation);

// A root simulation's world, written over `allocation`: the root seat's `secrets`, and
// every other concealed card drawn from the root seat's belief -- uniformly without
// replacement from the tier's unknown cards the root cannot place, in seat then slot
// order, each card with the next of `draws`.
void draw_root_world(
    const Decision& public_decision,
    const Allocation& secrets,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation);

// A model simulation's world, written over `allocation`: every concealed card drawn from
// the public belief, the root seat's included. The root seat's joint identity is the one
// at `quantile` in [0, 1) of its uniform enumeration (stratified across simulations);
// every other card is drawn as `draw_root_world` draws them.
void draw_public_world(
    const Decision& public_decision,
    std::uint8_t root_seat,
    double quantile,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation);

// `seat`'s view of the world at `public_decision`, written over `view`: its own concealed
// reserves carry their identities, which leave the unknown set.
void seat_view(
    const Decision& public_decision,
    const SeatType& type,
    Decision& view);

// The world's deck among `pool`, a tier's public unknown cards: those no hidden
// identity of the world holds.
CardSet world_deck(CardSet pool, const Allocation& allocation);

// The world after `seat` buys its concealed reserve in `slot`: the card is public.
void reveal(Allocation& allocation, std::uint8_t seat, std::uint8_t slot);

}  // namespace cppsml::internal
