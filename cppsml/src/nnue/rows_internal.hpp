#pragma once

#include "cppsml/nnue/rows.hpp"

#include <array>
#include <cstdint>
#include <optional>

namespace cppsml::nnue_internal {

// Everything a frame reads of a decision, as a small copyable value: the view's seats,
// bank, market, nobles and deck sizes, without the unknown-card list. A choice's
// consequence is this board with the choice applied, so frames of hypothetical
// successors cost no state copy.
struct NnueBoard {
    std::uint8_t seats{};
    std::uint8_t actor{};
    std::uint8_t starter{};
    bool endgame{};
    bool cleanup{};
    std::array<PlayerState, kMaxPlayers> players{};
    std::array<std::uint8_t, kTokenColorCount> bank{};
    std::array<std::optional<std::uint16_t>, kMarketSlotCount> market{};
    std::array<std::optional<std::uint16_t>, kMaxVisibleNobles> nobles{};
    std::array<std::uint32_t, kTierCount> deck{};
};

// The board of `view`'s decision; throws unless its seat count fits `layout`.
NnueBoard nnue_board(const PlayerView& view, const Catalog& catalog, const NnueRowLayout& layout);

// The first `frame_count` frames of `board` into `out` (`out.count` is set to it).
void nnue_frames(
    const NnueBoard& board, const Catalog& catalog, const NnueRowLayout& layout,
    std::uint8_t frame_count, NnueFrames& out);

// A deterministic choice changes a fact's value or presence, never its slot: market and
// noble slots can be vacated, and reserves are placed/removed without moving other cards.
// Zero means absent; otherwise the slot holds row + 1, in the actor frame's emission order.
struct ActorFacts {
    static constexpr std::size_t shared = kTokenColorCount + kTierCount + kMaxVisibleNobles + kMarketSlotCount;
    static constexpr std::size_t counts = 6 + 2 * kGemColorCount;
    static constexpr std::size_t reserves = kReserveSlotsPerPlayer + kTierCount + 1;
    std::array<std::uint16_t, shared + counts + kGemColorCount + reserves + kMarketSlotCount
                              + kReserveSlotsPerPlayer + kMaxVisibleNobles> slots;
};
void actor_facts(const NnueBoard& board, const Catalog& catalog, const NnueRowLayout& layout,
                 ActorFacts& out);

// The row of the seat at `offset` against market card `card` at `deficit`, and against
// visible noble `noble`.
std::uint16_t nnue_market_relation_row(const NnueRowLayout& layout, std::uint32_t offset,
                                       std::uint16_t card, std::uint32_t deficit);
std::uint16_t nnue_noble_relation_row(const NnueRowLayout& layout, std::uint32_t offset,
                                      std::uint16_t noble, std::uint32_t deficit);

}  // namespace cppsml::nnue_internal
