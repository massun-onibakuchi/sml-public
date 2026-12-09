#pragma once

#include "draw_internal.hpp"
#include "tree_internal.hpp"

#include "cppsml/search/search.hpp"

#include <cstdint>
#include <span>
#include <vector>

// Hidden identities of one simulation's world (docs/specs/search.md#hidden-worlds).
namespace cppsml::internal {

struct HiddenCard {
    std::uint8_t seat{};
    std::uint8_t slot{};
    std::uint16_t card{};
    // Root seat's own card, true identity in root simulations.
    bool fixed{};
};
using Allocation = std::vector<HiddenCard>;

void own_secrets(const Decision& view, std::uint8_t seat, Allocation& secrets);

SeatType seat_type(const Allocation& allocation, std::uint8_t seat);

bool holds_fixed(const Allocation& allocation);

// Others' concealed cards drawn without replacement in seat/slot order from unplaceable tier
// cards, weighted by `belief`, uniform if none or all zero.
void draw_root_world(
    const Decision& public_decision,
    const Allocation& secrets,
    std::span<const ConcealedBelief> belief,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation);

// All concealed cards from the public belief; the root seat's joint identity at `quantile` in
// [0, 1) of its uniform enumeration, the rest as `draw_root_world`.
void draw_public_world(
    const Decision& public_decision,
    std::uint8_t root_seat,
    double quantile,
    std::span<const ConcealedBelief> belief,
    const DrawCursor& draws,
    const Catalog& catalog,
    Allocation& allocation);

// Concealed reserves take identities from `type`.
void seat_view(
    const Decision& public_decision,
    const SeatType& type,
    Decision& view);

// Named identities leave the unknown set; naming all makes the view omniscient.
// When `clear_other_concealed` is true, revealed reserves of non-acting seats clear their
// concealed flag so actor-trained networks evaluate them in-distribution.
void world_view(
    const Decision& public_decision,
    const Allocation& allocation,
    Decision& view,
    bool clear_other_concealed = false);

// `pool` minus the world's hidden identities.
CardSet world_deck(CardSet pool, const Allocation& allocation);

void reveal(Allocation& allocation, std::uint8_t seat, std::uint8_t slot);

}  // namespace cppsml::internal
