#pragma once

#include "cppsml/nnue/rows.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace cppsml::nnue_internal {

// Copyable view of what a frame reads (no unknown-card list), so hypothetical successors cost
// no state copy.
struct NnueBoard {
    std::uint8_t seats{};
    std::uint8_t actor{};
    std::uint8_t starter{};
    bool endgame{};
    bool cleanup{};
    std::array<PlayerState, kMaxPlayers> players{};
    std::array<std::uint8_t, kTokenColorCount> bank{};
    std::array<OptionalCardId, kMarketSlotCount> market{};
    std::array<OptionalCardId, kMaxVisibleNobles> nobles{};
    std::array<std::uint32_t, kTierCount> deck{};
};

// Throws unless the seat count fits `layout`.
NnueBoard nnue_board(const PlayerView& view, const Catalog& catalog, const NnueRowLayout& layout);

// Sets `out.count`.
void nnue_frames(
    const NnueBoard& board, const Catalog& catalog, const NnueRowLayout& layout,
    std::uint8_t frame_count, NnueFrames& out);

// Deterministic choices change a fact's value or presence, never its slot. Zero: absent; else
// row + 1, in actor-frame emission order.
struct ActorFacts {
    static constexpr std::size_t shared = kTokenColorCount + kTierCount + kMaxVisibleNobles + kMarketSlotCount;
    static constexpr std::size_t counts = 6 + 2 * kGemColorCount;
    static constexpr std::size_t reserves = kReserveSlotsPerPlayer + kTierCount + 1;
    std::array<std::uint16_t, shared + counts + kGemColorCount + reserves + kMarketSlotCount
                              + kReserveSlotsPerPlayer + kMaxVisibleNobles> slots;
};
void actor_facts(const NnueBoard& board, const Catalog& catalog, const NnueRowLayout& layout,
                 ActorFacts& out);

std::uint16_t nnue_market_relation_row(const NnueRowLayout& layout, std::uint32_t offset,
                                       std::uint16_t card, std::uint32_t deficit);
std::uint16_t nnue_noble_relation_row(const NnueRowLayout& layout, std::uint32_t offset,
                                      std::uint16_t noble, std::uint32_t deficit);

}  // namespace cppsml::nnue_internal
