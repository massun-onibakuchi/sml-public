#pragma once

#include "cppsml/eat/features.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace cppsml::internal {

inline constexpr float kPrestigeScale = static_cast<float>(kTargetPrestige);
inline constexpr float kTokenScale = 7.0F;
// Entity rows of one block canonicalize by their content from the prestige column on:
// every categorical routing column (kind, seat, zone) precedes it.
inline constexpr std::size_t kEntitySortColumnBase = kEatPrestigeColumn;
static_assert(kEatZoneColumnBase + kEatZoneCount <= kEatTokenColumnBase);
static_assert(kEatTokenColumnBase + kTokenColorCount == kEatBonusColumnBase);
static_assert(kEatBonusColumnBase + kGemColorCount == kEatPrestigeColumn);

inline float divide(const auto value, const float denominator) {
    return static_cast<float>(value) / denominator;
}

inline std::array<float, kEatEntityWidth> bank_row(const State& state) {
    std::array<float, kEatEntityWidth> row{};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Bank)] = 1.0F;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        row[kEatTokenColumnBase + color] = divide(state.bank_tokens[color], kTokenScale);
    }
    return row;
}

inline std::array<float, kEatEntityWidth> player_row(
    const PlayerState& player,
    const std::size_t relative_seat,
    const bool starting_player) {
    std::array<float, kEatEntityWidth> row{};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Player)] = 1.0F;
    row[kEatSeatColumnBase + relative_seat] = 1.0F;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        row[kEatTokenColumnBase + color] = divide(player.tokens[color], kTokenScale);
    }
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        row[kEatBonusColumnBase + color] = divide(player.bonuses[color], kTokenScale);
    }
    row[kEatPrestigeColumn] = divide(player.prestige, kPrestigeScale);
    row[kEatReserveCountColumn] = divide(reserve_count(player), 3.0F);
    row[kEatStartingPlayerColumn] = starting_player ? 1.0F : 0.0F;
    return row;
}

inline std::array<float, kEatEntityWidth> card_row(const Card& card, const CardZone zone) {
    std::array<float, kEatEntityWidth> row{};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Card)] = 1.0F;
    row[kEatZoneColumnBase + static_cast<std::size_t>(zone)] = 1.0F;
    row[kEatTierColumnBase + card.tier - 1] = 1.0F;
    row[kEatBonusColorColumnBase + static_cast<std::size_t>(card.bonus)] = 1.0F;
    row[kEatPrestigeColumn] = divide(card.prestige, kPrestigeScale);
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        row[kEatCostColumnBase + color] = divide(card.cost[color], kTokenScale);
    }
    return row;
}

inline std::array<float, kEatEntityWidth> noble_row(const Noble& noble) {
    std::array<float, kEatEntityWidth> row{};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Noble)] = 1.0F;
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        row[kEatRequirementColumnBase + color] = divide(noble.requirements[color], kTokenScale);
    }
    return row;
}

// The tier summary: the actor's unknown pool of the tier, `pool` cards, of which `deck`
// are physically in the deck; both against the tier's catalog size.
inline std::array<float, kEatEntityWidth> tier_row(
    const std::uint8_t tier,
    const std::size_t pool,
    const std::size_t deck,
    const std::size_t tier_size) {
    std::array<float, kEatEntityWidth> row{};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Tier)] = 1.0F;
    row[kEatTierColumnBase + tier - 1] = 1.0F;
    row[kEatPoolSizeColumn] = divide(pool, static_cast<float>(tier_size));
    row[kEatDeckCountColumn] = divide(deck, static_cast<float>(tier_size));
    return row;
}

// One decision's entity rows, presence masks and pool membership, as `EatFeatureRow`
// holds them. The Arrow extractor aliases the same layouts onto its preallocated buffers.
using EatEntityTokens = decltype(EatFeatureRow::entity_tokens);
using EatEntityMasks = decltype(EatFeatureRow::entity_masks);
using EatUnknownCards = decltype(EatFeatureRow::unknown_cards);

// The canonical order of rows within an entity block.
inline bool entity_row_less(
    const std::array<float, kEatEntityWidth>& lhs,
    const std::array<float, kEatEntityWidth>& rhs) {
    return std::lexicographical_compare(
        lhs.begin() + kEntitySortColumnBase, lhs.end(),
        rhs.begin() + kEntitySortColumnBase, rhs.end());
}

// Masks `count` present rows of a block and clears its unused suffix, so every row
// of the block is written whatever the destination held before.
inline void close_block(
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    const std::size_t offset,
    const std::size_t count,
    const std::size_t capacity) {
    const auto begin = static_cast<std::ptrdiff_t>(offset);
    const auto present = static_cast<std::ptrdiff_t>(offset + count);
    const auto end = static_cast<std::ptrdiff_t>(offset + capacity);
    std::fill(masks.begin() + begin, masks.begin() + present, true);
    std::fill(masks.begin() + present, masks.begin() + end, false);
    std::fill(tokens.begin() + present, tokens.begin() + end, std::array<float, kEatEntityWidth>{});
}

// Returns `final slot of source slot` so references survive canonicalization.
template <std::size_t Capacity>
std::array<std::uint8_t, Capacity> finish_sorted_rows(
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    const std::size_t offset,
    const std::size_t count) {
    static_assert(
        Capacity <= static_cast<std::size_t>(std::numeric_limits<std::uint8_t>::max()) + 1,
        "EAT entity block exceeds byte-index capacity");
    if (count > Capacity) throw std::logic_error("EAT entity block exceeds capacity");
    std::array<float, kEatEntityWidth>* const rows = tokens.data() + offset;
    std::array<std::uint8_t, Capacity> order{};
    for (std::size_t slot = 0; slot < count; ++slot) {
        order[slot] = static_cast<std::uint8_t>(slot);
    }
    std::sort(
        order.begin(),
        order.begin() + static_cast<std::ptrdiff_t>(count),
        [rows](const std::uint8_t lhs, const std::uint8_t rhs) {
            return entity_row_less(rows[lhs], rows[rhs]);
        });
    std::array<std::uint8_t, Capacity> slot_of_source{};
    for (std::size_t slot = 0; slot < count; ++slot) {
        slot_of_source[order[slot]] = static_cast<std::uint8_t>(slot);
    }
    for (std::size_t slot = 0; slot < count; ++slot) {
        if (order[slot] == slot) continue;
        const std::array<float, kEatEntityWidth> held = rows[slot];
        std::size_t target = slot;
        for (;;) {
            const std::size_t source = order[target];
            order[target] = static_cast<std::uint8_t>(target);
            if (source == slot) break;
            rows[target] = rows[source];
            target = source;
        }
        rows[target] = held;
    }
    close_block(tokens, masks, offset, count, Capacity);
    return slot_of_source;
}

// Exhaustive over PrimaryFamily on purpose: a new family must be classified
// here rather than silently falling into a default branch. A blind reservation is a
// reservation whose target is a tier summary rather than a card.
inline CandidateEffect candidate_effect(const PrimaryFamily family) {
    switch (family) {
        case PrimaryFamily::BuyVisible:
        case PrimaryFamily::BuyReserved:
            return CandidateEffect::Buy;
        case PrimaryFamily::ReserveVisible:
        case PrimaryFamily::ReserveBlind:
            return CandidateEffect::Reserve;
        case PrimaryFamily::Take:
        case PrimaryFamily::PassForced:
            return CandidateEffect::ResourceOnly;
    }
    throw std::invalid_argument("EAT features reject an unknown candidate family");
}

inline std::array<float, kEatCandidateWidth> effect_row(
    const CandidateEffect effect,
    const std::array<int, kTokenColorCount>& net_delta) {
    std::array<float, kEatCandidateWidth> row{};
    row[kEatEffectColumnBase + static_cast<std::size_t>(effect)] = 1.0F;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        row[kEatNetTokenColumnBase + color] = divide(net_delta[color], kTokenScale);
    }
    return row;
}

inline std::array<float, kEatCandidateWidth> candidate_row(
    const Primary& candidate) {
    std::array<int, kTokenColorCount> net{};
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        net[color] = static_cast<int>(candidate.token_delta[color])
            - static_cast<int>(candidate.payment[color]);
    }
    return effect_row(candidate_effect(candidate.family), net);
}

// A card's rank in the canonical order of any card block. A block shares one zone and
// seat, and a card row's sort columns depend only on the card, so two cards' order never
// depends on the state: ranking the catalog's rows once orders every block as sorting
// its rows would. The standard catalog's cards differ in those columns, and
// `Catalog::load` admits only that catalog, so one ranking serves every catalog object.
static_assert(kEntitySortColumnBase == kEatPrestigeColumn);
static_assert(
    kEatPrestigeColumn < kEatTierColumnBase
    && kEatTierColumnBase + kTierCount <= kEatBonusColorColumnBase
    && kEatBonusColorColumnBase + kGemColorCount <= kEatCostColumnBase
    && kEatCostColumnBase + kGemColorCount <= kEatRequirementColumnBase);
static_assert(kCardCount <= std::numeric_limits<std::uint8_t>::max());

inline std::array<std::uint8_t, kCardCount> rank_cards(const Catalog& catalog) {
    std::array<std::array<float, kEatEntityWidth>, kCardCount> rows{};
    std::array<std::uint8_t, kCardCount> order{};
    for (std::size_t id = 0; id < kCardCount; ++id) {
        rows[id] = card_row(catalog.card(static_cast<std::uint16_t>(id)), CardZone::Unknown);
        order[id] = static_cast<std::uint8_t>(id);
    }
    std::stable_sort(order.begin(), order.end(), [&rows](const auto lhs, const auto rhs) {
        return entity_row_less(rows[lhs], rows[rhs]);
    });
    std::array<std::uint8_t, kCardCount> ranks{};
    for (std::size_t rank = 0; rank < kCardCount; ++rank) {
        ranks[order[rank]] = static_cast<std::uint8_t>(rank);
    }
    return ranks;
}

inline const std::array<std::uint8_t, kCardCount>& card_ranks(const Catalog& catalog) {
    static const std::array<std::uint8_t, kCardCount> ranks = rank_cards(catalog);
    return ranks;
}

// Each card's `card_row` without its zone. One table serves every catalog object, as
// `card_ranks` does.
inline const std::array<std::array<float, kEatEntityWidth>, kCardCount>& card_templates(
    const Catalog& catalog) {
    static const std::array<std::array<float, kEatEntityWidth>, kCardCount> templates = [&] {
        std::array<std::array<float, kEatEntityWidth>, kCardCount> rows{};
        for (std::size_t id = 0; id < kCardCount; ++id) {
            rows[id] = card_row(catalog.card(static_cast<std::uint16_t>(id)), CardZone::Market);
            rows[id][kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Market)] = 0.0F;
        }
        return rows;
    }();
    return templates;
}

// The pool table: each card's template with the `Unknown` zone, as `eat_pool_card_tokens`.
inline const EatPoolCardTokens& pool_card_tokens(const Catalog& catalog) {
    static const EatPoolCardTokens table = [&] {
        EatPoolCardTokens rows = card_templates(catalog);
        for (std::array<float, kEatEntityWidth>& row : rows) {
            row[kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Unknown)] = 1.0F;
        }
        return rows;
    }();
    return table;
}

// The catalog's card count per tier, the reference scale of a tier summary's counts.
inline const std::array<std::size_t, kTierCount>& tier_sizes(const Catalog& catalog) {
    static const std::array<std::size_t, kTierCount> sizes = [&] {
        std::array<std::size_t, kTierCount> counts{};
        for (std::size_t id = 0; id < kCardCount; ++id) {
            ++counts[catalog.card(static_cast<std::uint16_t>(id)).tier - 1];
        }
        return counts;
    }();
    return sizes;
}

// Writes a card block's rows in canonical order and, when asked, each card's row index.
template <std::size_t Capacity, typename Ids>
void store_card_block(
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    const Catalog& catalog,
    const std::array<std::uint8_t, kCardCount>& ranks,
    const Ids& ids,
    const CardZone zone,
    const std::size_t offset,
    std::array<std::int64_t, kCardCount>* const card_reference) {
    constexpr std::uint16_t kAbsent = std::numeric_limits<std::uint16_t>::max();
    std::array<std::uint16_t, kCardCount> by_rank;
    by_rank.fill(kAbsent);
    std::size_t count = 0;
    for (const auto id : ids) {
        const std::optional<std::uint16_t> card_id = id;
        if (!card_id) continue;
        if (count == Capacity) {
            throw std::logic_error("EAT entity block exceeds capacity");
        }
        // `ranks` is indexed by id, so an unknown id is rejected as Catalog::card would.
        if (*card_id >= kCardCount) throw std::out_of_range("unknown card id");
        by_rank[ranks[*card_id]] = *card_id;
        ++count;
    }
    const auto& templates = card_templates(catalog);
    std::size_t row = offset;
    for (const std::uint16_t card_id : by_rank) {
        if (card_id == kAbsent) continue;
        std::array<float, kEatEntityWidth>& token = tokens[row];
        token = templates[card_id];
        token[kEatZoneColumnBase + static_cast<std::size_t>(zone)] = 1.0F;
        if (card_reference != nullptr) {
            (*card_reference)[card_id] = static_cast<std::int64_t>(row);
        }
        ++row;
    }
    close_block(tokens, masks, offset, count, Capacity);
}

// A seat's reserve block: a reserve the actor can identify is its card's row with the
// concealment flag; another seat's concealed reserve is a card row of its tier alone.
// Every row carries the owner's relative seat. Rows are canonicalized by content, and
// each identifiable card's row is indexed.
inline void store_reserve_block(
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    const Catalog& catalog,
    const PlayerState& owner,
    const std::size_t relative_seat,
    std::array<std::int64_t, kCardCount>* const card_reference) {
    const std::size_t offset = eat_reserve_row_base(relative_seat);
    const auto& templates = card_templates(catalog);
    std::array<std::optional<std::uint16_t>, kReserveSlotsPerPlayer> source_ids{};
    std::size_t count = 0;
    for (const std::optional<Reserve>& reserve : owner.reserves) {
        if (!reserve) continue;
        std::array<float, kEatEntityWidth>& token = tokens[offset + count];
        if (reserve->card_id) {
            if (*reserve->card_id >= kCardCount) throw std::out_of_range("unknown card id");
            token = templates[*reserve->card_id];
        } else {
            token = {};
            token[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Card)] = 1.0F;
            token[kEatTierColumnBase + reserve->tier - 1] = 1.0F;
        }
        token[kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Reserve)] = 1.0F;
        token[kEatSeatColumnBase + relative_seat] = 1.0F;
        token[kEatConcealedColumn] = reserve->concealed ? 1.0F : 0.0F;
        source_ids[count] = reserve->card_id;
        ++count;
    }
    const std::array<std::uint8_t, kReserveSlotsPerPlayer> slot_of_source =
        finish_sorted_rows<kReserveSlotsPerPlayer>(tokens, masks, offset, count);
    if (card_reference == nullptr) return;
    for (std::size_t source = 0; source < count; ++source) {
        if (!source_ids[source]) continue;
        (*card_reference)[*source_ids[source]] =
            static_cast<std::int64_t>(offset + slot_of_source[source]);
    }
}

// The routing indices a candidate reference uses into canonicalized entity rows.
struct EatEntityReferences {
    std::array<std::int64_t, kCardCount> card_reference{};
    std::array<std::int64_t, kVisibleNobleCount> noble_reference{};
};

// Writes every entity row, mask and pool bit of `state`, canonicalized: the destination's
// prior contents never survive, so recycled or uninitialized storage needs no clearing.
inline EatEntityReferences build_eat_entities(
    const State& state,
    const Catalog& catalog,
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    EatUnknownCards& unknown_cards) {
    EatEntityReferences built;
    const std::uint8_t actor_seat = state.current_player;

    tokens[kEatBankRow] = bank_row(state);
    masks[kEatBankRow] = true;
    for (std::size_t relative = 0; relative < kPlayerCount; ++relative) {
        const auto seat = static_cast<std::uint8_t>((actor_seat + relative) % kPlayerCount);
        tokens[kEatPlayerRowBase + relative] =
            player_row(state.players[seat], relative, seat == state.starting_player);
        masks[kEatPlayerRowBase + relative] = true;
    }

    std::array<std::uint8_t, kVisibleNobleCount> noble_source{};
    std::size_t noble_count = 0;
    for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
        const std::optional<std::uint16_t> id = state.noble_ids[slot];
        if (!id) continue;
        tokens[kEatNobleRowBase + noble_count] = noble_row(catalog.noble(*id));
        noble_source[slot] = static_cast<std::uint8_t>(noble_count);
        ++noble_count;
    }
    const std::array<std::uint8_t, kVisibleNobleCount> noble_slot_of_source =
        finish_sorted_rows<kVisibleNobleCount>(tokens, masks, kEatNobleRowBase, noble_count);
    built.noble_reference.fill(kEatNullReference);
    for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
        if (!state.noble_ids[slot]) continue;
        built.noble_reference[slot] = static_cast<std::int64_t>(
            kEatNobleRowBase + noble_slot_of_source[noble_source[slot]]);
    }

    const std::array<std::uint8_t, kCardCount>& ranks = card_ranks(catalog);
    built.card_reference.fill(kEatNullReference);
    store_card_block<kMarketSlotCount>(
        tokens, masks, catalog, ranks, state.market_card_ids, CardZone::Market,
        kEatMarketRowBase, &built.card_reference);
    for (std::size_t relative = 0; relative < kPlayerCount; ++relative) {
        const auto seat = static_cast<std::uint8_t>((actor_seat + relative) % kPlayerCount);
        // Only the actor's own reserves are buy targets.
        store_reserve_block(
            tokens, masks, catalog, state.players[seat], relative,
            relative == 0 ? &built.card_reference : nullptr);
    }

    const std::array<std::size_t, kTierCount>& sizes = tier_sizes(catalog);
    const TierCounts counts = tier_counts(state, catalog);
    for (std::size_t tier = 0; tier < kTierCount; ++tier) {
        tokens[kEatTierRowBase + tier] = tier_row(
            static_cast<std::uint8_t>(tier + 1), counts.unknown[tier], counts.deck[tier],
            sizes[tier]);
        masks[kEatTierRowBase + tier] = true;
    }
    unknown_cards.fill(false);
    for (const std::uint16_t id : state.unknown_card_ids) {
        if (id >= kCardCount) throw std::out_of_range("unknown card id");
        unknown_cards[id] = true;
    }
    return built;
}

inline std::array<std::int64_t, kEatReferenceWidth> eat_references(
    const EatEntityReferences& entities,
    const std::optional<std::uint16_t> target_card_id,
    const std::optional<std::uint8_t> chosen_noble_slot,
    const std::optional<std::uint8_t> target_tier = std::nullopt) {
    std::array<std::int64_t, kEatReferenceWidth> reference{kEatNullReference, kEatNullReference};
    if (target_card_id && target_tier) {
        throw std::invalid_argument("EAT candidate targets both a card and a tier");
    }
    if (target_card_id) {
        const std::size_t card_id = *target_card_id;
        if (card_id >= kCardCount
            || entities.card_reference[card_id] == kEatNullReference) {
            throw std::invalid_argument(
                "EAT candidate targets a card outside the market and the actor's reserve");
        }
        reference[kEatTargetReference] = entities.card_reference[card_id];
    }
    if (target_tier) {
        if (*target_tier < 1 || *target_tier > kTierCount) {
            throw std::invalid_argument("EAT candidate targets a tier outside the catalog");
        }
        reference[kEatTargetReference] =
            static_cast<std::int64_t>(kEatTierRowBase + *target_tier - 1);
    }
    if (chosen_noble_slot) {
        const std::size_t noble_slot = *chosen_noble_slot;
        if (noble_slot >= kVisibleNobleCount
            || entities.noble_reference[noble_slot] == kEatNullReference) {
            throw std::invalid_argument(
                "EAT candidate claims a noble slot that holds no visible noble");
        }
        reference[kEatNobleReference] = entities.noble_reference[noble_slot];
    }
    return reference;
}

inline void append_candidates(
    const DecisionPhase phase,
    const std::vector<TurnChoice>& choices,
    const EatEntityReferences& entities,
    EatFeatureOutput& out) {
    const bool main = phase == DecisionPhase::Main;
    for (const TurnChoice& choice : choices) {
        if (choice.phase != phase) {
            throw std::invalid_argument("EAT choice belongs to another phase");
        }
        std::array<bool, kVisibleNobleCount> eligible{};
        if (main) {
            const Primary& primary = choice.primary;
            const std::array<float, kEatCandidateWidth> row = candidate_row(primary);
            const std::array<std::int64_t, kEatReferenceWidth> references = eat_references(
                entities, primary.target_card_id, std::nullopt,
                primary.family == PrimaryFamily::ReserveBlind
                    ? primary.source_tier : std::nullopt);
            for (std::uint8_t slot = 0; slot < kVisibleNobleCount; ++slot) {
                if (!contains(choice.eligible_nobles, slot)) continue;
                const std::int64_t noble =
                    eat_references(entities, std::nullopt, slot)[kEatNobleReference];
                eligible[static_cast<std::size_t>(noble) - kEatNobleRowBase] = true;
            }
            out.candidates.push_back(row);
            out.references.push_back(references);
        } else {
            std::array<int, kTokenColorCount> net{};
            for (std::size_t color = 0; color < kTokenColorCount; ++color) {
                net[color] = -static_cast<int>(choice.returned[color]);
            }
            out.candidates.push_back(effect_row(CandidateEffect::ResourceOnly, net));
            out.references.push_back(eat_references(entities, std::nullopt, choice.noble_slot));
        }
        out.eligible.push_back(eligible);
    }
}

}  // namespace cppsml::internal
