#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cppsml {

// `sml-eat-semantic-v5`: one staged decision as its acting seat sees it, and its legal
// choices. Every dimension below is a function of the seat count, so a wider game widens
// the layout without renumbering it by hand.

// Entity rows. Seats are listed from the actor in cyclic order: relative seat `k` is
// physical seat `(actor + k) mod N`. The three tier summaries are always present.
// The unknown pool -- every card whose place the actor cannot name -- is no block of
// rows: a pool card's row is the same in every decision, so a decision carries only the
// card-id indexed membership `unknown_cards`, and the pool table
// (`eat_pool_card_tokens`) carries each card's row once per batch.
inline constexpr std::size_t kEatBankRow = 0;
inline constexpr std::size_t kEatPlayerRowBase = kEatBankRow + 1;
inline constexpr std::size_t kEatMarketRowBase = kEatPlayerRowBase + kPlayerCount;
inline constexpr std::size_t kEatNobleRowBase = kEatMarketRowBase + kMarketSlotCount;
inline constexpr std::size_t kEatReserveRowBase = kEatNobleRowBase + kVisibleNobleCount;
inline constexpr std::size_t kEatTierRowBase =
    kEatReserveRowBase + kPlayerCount * kReserveSlotsPerPlayer;
inline constexpr std::size_t kEatEntityCount = kEatTierRowBase + kTierCount;
static_assert(kEatEntityCount == 27, "two-seat EAT layout has 27 entity rows");

// The reserve rows of relative seat `k`.
inline constexpr std::size_t eat_reserve_row_base(const std::size_t relative_seat) {
    return kEatReserveRowBase + relative_seat * kReserveSlotsPerPlayer;
}

enum class EntityKind : std::size_t { Bank, Player, Card, Noble, Tier };
inline constexpr std::size_t kEatKindCount = 5;
// `Unknown` is the actor's unknown pool: the physical deck plus every concealed reserve
// of another seat, which the actor cannot tell apart. A reserved card's owner is its
// seat columns, not its zone.
enum class CardZone : std::size_t { Market, Reserve, Unknown };
inline constexpr std::size_t kEatZoneCount = 3;
enum class CandidateEffect : std::size_t { Buy, Reserve, ResourceOnly };
inline constexpr std::size_t kEatEffectWidth = 3;

// Entity columns.
inline constexpr std::size_t kEatKindColumnBase = 0;
// Relative seat one-hot: a player row's own seat, a reserved card row's owner.
inline constexpr std::size_t kEatSeatColumnBase = kEatKindColumnBase + kEatKindCount;
inline constexpr std::size_t kEatZoneColumnBase = kEatSeatColumnBase + kPlayerCount;
inline constexpr std::size_t kEatTokenColumnBase = kEatZoneColumnBase + kEatZoneCount;
inline constexpr std::size_t kEatBonusColumnBase = kEatTokenColumnBase + kTokenColorCount;
inline constexpr std::size_t kEatPrestigeColumn = kEatBonusColumnBase + kGemColorCount;
inline constexpr std::size_t kEatReserveCountColumn = kEatPrestigeColumn + 1;
inline constexpr std::size_t kEatTierColumnBase = kEatReserveCountColumn + 1;
inline constexpr std::size_t kEatBonusColorColumnBase = kEatTierColumnBase + kTierCount;
inline constexpr std::size_t kEatCostColumnBase = kEatBonusColorColumnBase + kGemColorCount;
inline constexpr std::size_t kEatRequirementColumnBase = kEatCostColumnBase + kGemColorCount;
inline constexpr std::size_t kEatStartingPlayerColumn =
    kEatRequirementColumnBase + kGemColorCount;
// A card row's concealment: a blind reservation not yet public. The actor's own
// concealed reserve keeps its attributes; another seat's carries only its tier.
inline constexpr std::size_t kEatConcealedColumn = kEatStartingPlayerColumn + 1;
// A tier summary's unknown-pool size U and its physical deck count D = U - H, where H
// counts the other seats' concealed reserves of the tier the actor cannot identify.
inline constexpr std::size_t kEatPoolSizeColumn = kEatConcealedColumn + 1;
inline constexpr std::size_t kEatDeckCountColumn = kEatPoolSizeColumn + 1;
inline constexpr std::size_t kEatEntityWidth = kEatDeckCountColumn + 1;
static_assert(kEatEntityWidth == 45, "two-seat EAT entity rows are 45 columns");

// Candidate columns: the effect one-hot, then the signed net token movement.
inline constexpr std::size_t kEatEffectColumnBase = 0;
inline constexpr std::size_t kEatNetTokenColumnBase = kEatEffectColumnBase + kEatEffectWidth;
inline constexpr std::size_t kEatCandidateWidth = kEatNetTokenColumnBase + kTokenColorCount;

// Reference columns: the target's entity row (a market or own-reserve card, or the tier
// summary a blind reservation draws from) and the chosen noble's entity row.
inline constexpr std::size_t kEatTargetReference = 0;
inline constexpr std::size_t kEatNobleReference = 1;
inline constexpr std::size_t kEatReferenceWidth = 2;
inline constexpr std::int64_t kEatNullReference = -1;

// The entity rows `[first, end)` a reference column may name, and the kind a named row
// carries: a target is a market card, one of the actor's own reserves (relative seat 0),
// or the tier summary a blind reservation draws from; a noble reference is a visible noble.
struct EatReferenceRange {
    std::size_t column;
    std::size_t first;
    std::size_t end;
    EntityKind kind;
};
inline constexpr std::array<EatReferenceRange, 4> kEatReferenceRanges{{
    {kEatTargetReference, kEatMarketRowBase, kEatMarketRowBase + kMarketSlotCount,
     EntityKind::Card},
    {kEatTargetReference, eat_reserve_row_base(0),
     eat_reserve_row_base(0) + kReserveSlotsPerPlayer, EntityKind::Card},
    {kEatTargetReference, kEatTierRowBase, kEatTierRowBase + kTierCount, EntityKind::Tier},
    {kEatNobleReference, kEatNobleRowBase, kEatNobleRowBase + kVisibleNobleCount,
     EntityKind::Noble},
}};

// `decision_context` is the one-hot phase `[main, cleanup]`.
inline constexpr std::size_t kEatDecisionContextWidth = 2;

// A MAIN row is the primary effect with a null noble reference and the eligible-noble
// set over the canonical noble rows `kEatNobleRowBase + i`; a CLEANUP row is the
// negative complete return with the chosen-noble reference and an empty eligible set.
// Extraction writes every entity row, mask and pool bit, so they carry no default value:
// a default-initialized row leaves them indeterminate until extracted into. Candidate
// rows follow the extracted `choices` in order; their keys stay with those choices.
struct EatFeatureRow {
    std::array<std::array<float, kEatEntityWidth>, kEatEntityCount> entity_tokens;
    std::array<bool, kEatEntityCount> entity_masks;
    // Whether each catalog card, by id, is in the actor's unknown pool.
    std::array<bool, kCardCount> unknown_cards;
    std::array<float, kEatDecisionContextWidth> decision_context{};
    std::vector<std::array<float, kEatCandidateWidth>> candidate_action_tokens;
    std::vector<std::array<std::int64_t, kEatReferenceWidth>> entity_reference_indices;
    std::vector<std::array<bool, kVisibleNobleCount>> eligible_nobles;
};

// Column sinks for a validated actor-view decision and its legal choices in engine order.
// Fixed fields are overwritten in place; candidates are appended in choice order so a
// bulk producer can fill several decisions' columns without materializing feature rows.
struct EatFeatureOutput {
    decltype(EatFeatureRow::entity_tokens)& entities;
    decltype(EatFeatureRow::entity_masks)& masks;
    decltype(EatFeatureRow::unknown_cards)& unknown;
    decltype(EatFeatureRow::decision_context)& context;
    decltype(EatFeatureRow::candidate_action_tokens)& candidates;
    decltype(EatFeatureRow::entity_reference_indices)& references;
    decltype(EatFeatureRow::eligible_nobles)& eligible;
};

void append_eat_features(const PlayerView& view, const std::vector<TurnChoice>& choices,
                         const Catalog& catalog, EatFeatureOutput out);

// The pool table: each catalog card's entity row as a member of the unknown pool,
// indexed by card id -- its attributes with the `Unknown` zone, the same in every
// decision. A model embeds it once per batch and pools each decision's `unknown_cards`.
using EatPoolCardTokens = std::array<std::array<float, kEatEntityWidth>, kCardCount>;
const EatPoolCardTokens& eat_pool_card_tokens(const Catalog& catalog);

// Fills `row` in place, overwriting all prior contents; its candidate vectors keep their
// capacity, so a row reused across extractions does not reallocate them.
// `view` is the acting seat's view of the decision: its own (`observe_actor`), so features
// never read knowledge the actor lacks, or a training-time critic's `reveal`, under which
// every other seat's concealed reserve is its card's row and the unknown pool is the deck.
// `choices` must be `decision_choices(view.decision())`, in that order.
void extract_eat_features(
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    EatFeatureRow& row);

// `extract_eat_features` for a decision a trusted producer made: a validated search root
// or a transition's successor of a valid decision and one of its legal choices, valid by
// construction. Repeats no decision validation; `view` must be the acting seat's own view
// and `choices` its `legal_choices`.
void extract_produced_eat_features(
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const Catalog& catalog,
    EatFeatureRow& row);

}  // namespace cppsml
