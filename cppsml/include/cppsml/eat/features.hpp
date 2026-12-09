#pragma once

#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cppsml {

// `sml-eat-semantic-v5`: one actor-view decision and its legal choices; dims derive from seat
// count.

// Relative seat `k` = physical seat `(actor + k) mod N`. Unknown-pool cards have no rows; see
// `unknown_cards` and `eat_pool_card_tokens`.
inline constexpr std::size_t kEatBankRow = 0;
inline constexpr std::size_t kEatPlayerRowBase = kEatBankRow + 1;
inline constexpr std::size_t kEatMarketRowBase = kEatPlayerRowBase + kPlayerCount;
inline constexpr std::size_t kEatNobleRowBase = kEatMarketRowBase + kMarketSlotCount;
inline constexpr std::size_t kEatReserveRowBase = kEatNobleRowBase + kVisibleNobleCount;
inline constexpr std::size_t kEatTierRowBase =
    kEatReserveRowBase + kPlayerCount * kReserveSlotsPerPlayer;
inline constexpr std::size_t kEatEntityCount = kEatTierRowBase + kTierCount;
static_assert(kEatEntityCount == 27, "two-seat EAT layout has 27 entity rows");

enum class EntityKind : std::size_t { Bank, Player, Card, Noble, Tier };
inline constexpr std::size_t kEatKindCount = 5;
// `Unknown`: deck plus other seats' concealed reserves.
enum class CardZone : std::size_t { Market, Reserve, Unknown };
inline constexpr std::size_t kEatZoneCount = 3;
enum class CandidateEffect : std::size_t { Buy, Reserve, ResourceOnly };
inline constexpr std::size_t kEatEffectWidth = 3;

inline constexpr std::size_t kEatKindColumnBase = 0;
// Player row's seat or reserved card's owner.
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
// Own concealed reserves keep attributes; others' only tier.
inline constexpr std::size_t kEatConcealedColumn = kEatStartingPlayerColumn + 1;
// Pool size U, deck count D = U - H (H = others' concealed reserves of the tier).
inline constexpr std::size_t kEatPoolSizeColumn = kEatConcealedColumn + 1;
inline constexpr std::size_t kEatDeckCountColumn = kEatPoolSizeColumn + 1;
inline constexpr std::size_t kEatEntityWidth = kEatDeckCountColumn + 1;
static_assert(kEatEntityWidth == 45, "two-seat EAT entity rows are 45 columns");

inline constexpr std::size_t kEatEffectColumnBase = 0;
inline constexpr std::size_t kEatNetTokenColumnBase = kEatEffectColumnBase + kEatEffectWidth;
inline constexpr std::size_t kEatCandidateWidth = kEatNetTokenColumnBase + kTokenColorCount;

inline constexpr std::size_t kEatTargetReference = 0;
inline constexpr std::size_t kEatNobleReference = 1;
inline constexpr std::size_t kEatReferenceWidth = 2;
inline constexpr std::int64_t kEatNullReference = -1;

struct EatReferenceRange {
    std::size_t column;
    std::size_t first;
    std::size_t end;
    EntityKind kind;
};
inline constexpr std::array<EatReferenceRange, 4> kEatReferenceRanges{{
    {kEatTargetReference, kEatMarketRowBase, kEatMarketRowBase + kMarketSlotCount,
     EntityKind::Card},
    {kEatTargetReference, kEatReserveRowBase,
     kEatReserveRowBase + kReserveSlotsPerPlayer, EntityKind::Card},
    {kEatTargetReference, kEatTierRowBase, kEatTierRowBase + kTierCount, EntityKind::Tier},
    {kEatNobleReference, kEatNobleRowBase, kEatNobleRowBase + kVisibleNobleCount,
     EntityKind::Noble},
}};

// One-hot phase `[main, cleanup]`.
inline constexpr std::size_t kEatDecisionContextWidth = 2;

// MAIN: primary effect, null noble, eligible nobles over `kEatNobleRowBase + i`. CLEANUP:
// negative return, chosen noble, no eligible set. Entity rows, masks, pool bits are
// indeterminate until extracted.
struct EatFeatureRow {
    std::array<std::array<float, kEatEntityWidth>, kEatEntityCount> entity_tokens;
    std::array<bool, kEatEntityCount> entity_masks;
    std::array<bool, kCardCount> unknown_cards;
    std::array<float, kEatDecisionContextWidth> decision_context{};
    std::vector<std::array<float, kEatCandidateWidth>> candidate_action_tokens;
    std::vector<std::array<std::int64_t, kEatReferenceWidth>> entity_reference_indices;
    std::vector<std::array<bool, kVisibleNobleCount>> eligible_nobles;
};

// -1 if vacant or concealed. Noble IDs are their own domain.
using EatTargetIds = std::array<std::int16_t, kEatTierRowBase - kEatMarketRowBase>;
EatTargetIds eat_target_ids(const PlayerView& view, const Catalog& catalog);

// Candidates are appended in choice order.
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

// `Unknown`-zone row per card id; embed once per batch, pool by `unknown_cards`.
using EatPoolCardTokens = std::array<std::array<float, kEatEntityWidth>, kCardCount>;
const EatPoolCardTokens& eat_pool_card_tokens(const Catalog& catalog);

// Overwrites `row`, keeping vector capacity. `view`: actor's own or a critic's `reveal`.
// `choices` = `decision_choices(view.decision())`, in order.
void extract_eat_features(
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    std::uint32_t max_game_plies,
    const Catalog& catalog,
    EatFeatureRow& row);

// Skips validation; `view` must be the actor's own.
void extract_produced_eat_features(
    const PlayerView& view,
    const std::vector<TurnChoice>& choices,
    const Catalog& catalog,
    EatFeatureRow& row);

}  // namespace cppsml
