#pragma once

#include "cppsml/common/contracts.hpp"
#include "cppsml/eat/features.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace cppsml::internal {

inline constexpr std::size_t eat_reserve_row_base(const std::size_t relative_seat) {
    return kEatReserveRowBase + relative_seat * kReserveSlotsPerPlayer;
}

inline constexpr float kPrestigeScale = static_cast<float>(kTargetPrestige);
inline constexpr float kTokenScale = 7.0F;
// Block sort key starts at prestige; routing columns (kind, seat, zone) precede it.
inline constexpr std::size_t kEntitySortColumnBase = kEatPrestigeColumn;
static_assert(kEatZoneColumnBase + kEatZoneCount <= kEatTokenColumnBase);
static_assert(kEatTokenColumnBase + kTokenColorCount == kEatBonusColumnBase);
static_assert(kEatBonusColumnBase + kGemColorCount == kEatPrestigeColumn);

inline constexpr float divide(const auto value, const float denominator) {
    return static_cast<float>(value) / denominator;
}

inline constexpr auto kDiv7 = [] {
    std::array<float, 32> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<float>(i) / kTokenScale;
    }
    return table;
}();

inline constexpr auto kSignedDiv7 = [] {
    std::array<float, 15> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<float>(static_cast<int>(i) - 7) / kTokenScale;
    }
    return table;
}();

inline constexpr auto kDivPrestige = [] {
    std::array<float, 64> table{};
    for (std::size_t i = 0; i < table.size(); ++i) {
        table[i] = static_cast<float>(i) / kPrestigeScale;
    }
    return table;
}();

inline constexpr std::array<float, 4> kDiv3{
    0.0F / 3.0F, 1.0F / 3.0F, 2.0F / 3.0F, 3.0F / 3.0F};

inline constexpr auto kByteToBools = [] {
    std::array<std::array<bool, 8>, 256> table{};
    for (std::size_t byte = 0; byte < 256; ++byte) {
        for (std::size_t bit = 0; bit < 8; ++bit) {
            table[byte][bit] = ((byte >> bit) & 1U) != 0;
        }
    }
    return table;
}();

inline float div7(const std::size_t value) noexcept {
    return value < kDiv7.size() ? kDiv7[value] : divide(value, kTokenScale);
}

inline float signed_div7(const int value) noexcept {
    if (value >= -7 && value <= 7) [[likely]] {
        return kSignedDiv7[static_cast<std::size_t>(value + 7)];
    }
    return divide(value, kTokenScale);
}

inline float div_prestige(const std::size_t value) noexcept {
    return value < kDivPrestige.size() ? kDivPrestige[value] : divide(value, kPrestigeScale);
}

inline void write_bank_row(const State& state, std::array<float, kEatEntityWidth>& row) noexcept {
    row = {};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Bank)] = 1.0F;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        row[kEatTokenColumnBase + color] = div7(state.bank_tokens[color]);
    }
}

inline void write_player_row(
    const PlayerState& player,
    const std::size_t relative_seat,
    const bool starting_player,
    std::array<float, kEatEntityWidth>& row) noexcept {
    row = {};
    row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Player)] = 1.0F;
    row[kEatSeatColumnBase + relative_seat] = 1.0F;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        row[kEatTokenColumnBase + color] = div7(player.tokens[color]);
    }
    for (std::size_t color = 0; color < kGemColorCount; ++color) {
        row[kEatBonusColumnBase + color] = div7(player.bonuses[color]);
    }
    row[kEatPrestigeColumn] = div_prestige(player.prestige);
    const std::size_t reserves = reserve_count(player);
    row[kEatReserveCountColumn] = reserves < kDiv3.size() ? kDiv3[reserves] : divide(reserves, 3.0F);
    row[kEatStartingPlayerColumn] = starting_player ? 1.0F : 0.0F;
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

// Aliased by the Arrow extractor onto its buffers.
using EatEntityTokens = decltype(EatFeatureRow::entity_tokens);
using EatEntityMasks = decltype(EatFeatureRow::entity_masks);
using EatUnknownCards = decltype(EatFeatureRow::unknown_cards);

inline bool entity_row_less(
    const std::array<float, kEatEntityWidth>& lhs,
    const std::array<float, kEatEntityWidth>& rhs) {
    return std::lexicographical_compare(
        lhs.begin() + kEntitySortColumnBase, lhs.end(),
        rhs.begin() + kEntitySortColumnBase, rhs.end());
}

// Also clears the unused suffix, so stale destinations are fully overwritten.
inline void close_block(
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    const std::size_t offset,
    const std::size_t count,
    const std::size_t capacity) noexcept {
    const auto begin = static_cast<std::ptrdiff_t>(offset);
    const auto present = static_cast<std::ptrdiff_t>(offset + count);
    const auto end = static_cast<std::ptrdiff_t>(offset + capacity);
    std::fill(masks.begin() + begin, masks.begin() + present, true);
    std::fill(masks.begin() + present, masks.begin() + end, false);
    if (count < capacity) {
        std::memset(
            tokens.data() + offset + count, 0,
            (capacity - count) * sizeof(std::array<float, kEatEntityWidth>));
    }
}

// Exhaustive on purpose: new families must be classified here.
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

inline void require_eat_catalog(const Catalog& catalog) {
    if (catalog.payload_sha256() != kCatalogPayloadSha256) [[unlikely]] {
        throw std::invalid_argument("EAT features require the standard catalog");
    }
}

// Sort columns depend only on card/noble identity and (for reserves) concealment, so ranking
// the static catalog once orders every entity block without copying or sorting float rows.
static_assert(kEntitySortColumnBase == kEatPrestigeColumn);
static_assert(
    kEatPrestigeColumn < kEatTierColumnBase
    && kEatTierColumnBase + kTierCount <= kEatBonusColorColumnBase
    && kEatBonusColorColumnBase + kGemColorCount <= kEatCostColumnBase
    && kEatCostColumnBase + kGemColorCount <= kEatRequirementColumnBase
    && kEatRequirementColumnBase + kGemColorCount < kEatConcealedColumn);
static_assert(kCardCount + kTierCount <= 128);
static_assert(kNobleCount <= 16);

struct EatStaticTables {
    std::array<std::array<float, kEatEntityWidth>, kCardCount> card_templates{};
    std::array<std::array<float, kEatEntityWidth>, kCardCount> market_templates{};
    EatPoolCardTokens pool_templates{};
    std::array<std::array<float, kEatEntityWidth>, kTierCount> unknown_reserve_templates{};
    std::array<std::array<float, kEatEntityWidth>, kNobleCount> noble_templates{};
    std::array<std::uint8_t, kCardCount> card_ranks{};
    std::array<std::uint8_t, kCardCount + kTierCount> reserve_ranks{};
    std::array<std::uint8_t, kNobleCount> noble_ranks{};
    std::array<std::size_t, kTierCount> tier_sizes{};
    std::array<std::array<float, kCardCount + 1>, kTierCount> tier_div{};

    explicit EatStaticTables(const Catalog& catalog) {
        require_eat_catalog(catalog);
        std::array<std::array<float, kEatEntityWidth>, kCardCount + kTierCount> all_cards{};
        for (std::size_t id = 0; id < kCardCount; ++id) {
            const Card& card = catalog.card(static_cast<std::uint16_t>(id));
            ++tier_sizes[card.tier - 1];
            auto row = card_row(card, CardZone::Market);
            market_templates[id] = row;
            row[kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Market)] = 0.0F;
            card_templates[id] = row;
            row[kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Unknown)] = 1.0F;
            pool_templates[id] = row;
            all_cards[id] = row;
        }
        for (std::size_t tier = 0; tier < kTierCount; ++tier) {
            auto& row = unknown_reserve_templates[tier];
            row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Card)] = 1.0F;
            row[kEatTierColumnBase + tier] = 1.0F;
            all_cards[kCardCount + tier] = row;
            for (std::size_t n = 0; n <= kCardCount; ++n) {
                tier_div[tier][n] = divide(n, static_cast<float>(tier_sizes[tier]));
            }
        }
        {
            std::array<std::uint8_t, kCardCount> order{};
            for (std::size_t id = 0; id < kCardCount; ++id) order[id] = static_cast<std::uint8_t>(id);
            std::stable_sort(order.begin(), order.end(), [&](const auto lhs, const auto rhs) {
                return entity_row_less(all_cards[lhs], all_cards[rhs]);
            });
            for (std::size_t rank = 0; rank < kCardCount; ++rank) {
                card_ranks[order[rank]] = static_cast<std::uint8_t>(rank);
            }
        }
        {
            std::array<std::uint8_t, kCardCount + kTierCount> order{};
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<std::uint8_t>(i);
            std::stable_sort(order.begin(), order.end(), [&](const auto lhs, const auto rhs) {
                return entity_row_less(all_cards[lhs], all_cards[rhs]);
            });
            std::uint8_t rank = 0;
            reserve_ranks[order[0]] = 0;
            for (std::size_t i = 1; i < order.size(); ++i) {
                if (entity_row_less(all_cards[order[i - 1]], all_cards[order[i]])) ++rank;
                reserve_ranks[order[i]] = rank;
            }
        }
        {
            std::array<std::uint8_t, kNobleCount> order{};
            for (std::size_t id = 0; id < kNobleCount; ++id) {
                noble_templates[id] = noble_row(catalog.noble(static_cast<std::uint16_t>(id)));
                order[id] = static_cast<std::uint8_t>(id);
            }
            std::stable_sort(order.begin(), order.end(), [&](const auto lhs, const auto rhs) {
                return entity_row_less(noble_templates[lhs], noble_templates[rhs]);
            });
            for (std::size_t rank = 0; rank < kNobleCount; ++rank) {
                noble_ranks[order[rank]] = static_cast<std::uint8_t>(rank);
            }
        }
    }
};

inline const EatStaticTables& eat_tables(const Catalog& catalog) {
    require_eat_catalog(catalog);
    static const EatStaticTables tables(catalog);
    return tables;
}

inline const EatPoolCardTokens& pool_card_tokens(const Catalog& catalog) {
    return eat_tables(catalog).pool_templates;
}

struct EatEntityReferences {
    std::array<std::int8_t, kCardCount> card_reference;
    std::array<std::int8_t, kVisibleNobleCount> noble_reference;
};

// Identifiable reserves get the card row; others' concealed reserves only their tier.
inline void store_reserve_block(
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    const EatStaticTables& tables,
    const PlayerState& owner,
    const std::size_t relative_seat,
    std::array<std::int8_t, kCardCount>* const card_reference) {
    const std::size_t offset = eat_reserve_row_base(relative_seat);
    struct Entry {
        std::uint16_t key;
        std::uint8_t idx;
        bool concealed;
    };
    std::array<Entry, kReserveSlotsPerPlayer> entries{};
    std::size_t count = 0;
    for (const auto& reserve : owner.reserves) {
        if (!reserve) continue;
        std::uint8_t idx;
        if (reserve->card_id) {
            const std::uint16_t card_id = *reserve->card_id;
            if (card_id >= kCardCount) [[unlikely]] throw std::out_of_range("unknown card id");
            idx = static_cast<std::uint8_t>(card_id);
        } else {
            idx = static_cast<std::uint8_t>(kCardCount + reserve->tier - 1U);
        }
        const auto key = static_cast<std::uint16_t>(
            (static_cast<unsigned>(tables.reserve_ranks[idx]) << 1)
            | (reserve->concealed ? 1U : 0U));
        entries[count++] = Entry{key, idx, reserve->concealed};
    }
    static_assert(kReserveSlotsPerPlayer == 3);
    if (count >= 2 && entries[1].key < entries[0].key) std::swap(entries[0], entries[1]);
    if (count == 3) {
        if (entries[2].key < entries[1].key) {
            std::swap(entries[1], entries[2]);
            if (entries[1].key < entries[0].key) std::swap(entries[0], entries[1]);
        }
    }
    for (std::size_t pos = 0; pos < count; ++pos) {
        const Entry& entry = entries[pos];
        std::array<float, kEatEntityWidth>& token = tokens[offset + pos];
        if (entry.idx < kCardCount) {
            token = tables.card_templates[entry.idx];
            if (card_reference != nullptr) {
                (*card_reference)[entry.idx] = static_cast<std::int8_t>(offset + pos);
            }
        } else {
            token = tables.unknown_reserve_templates[entry.idx - kCardCount];
        }
        token[kEatZoneColumnBase + static_cast<std::size_t>(CardZone::Reserve)] = 1.0F;
        token[kEatSeatColumnBase + relative_seat] = 1.0F;
        token[kEatConcealedColumn] = entry.concealed ? 1.0F : 0.0F;
    }
    close_block(tokens, masks, offset, count, kReserveSlotsPerPlayer);
}

// Overwrites all rows, masks and pool bits; destination needs no clearing.
inline EatEntityReferences build_eat_entities(
    const State& state,
    const Catalog& catalog,
    EatEntityTokens& tokens,
    EatEntityMasks& masks,
    EatUnknownCards& unknown_cards,
    const bool index_other_reserves = false) {
    const EatStaticTables& tables = eat_tables(catalog);
    EatEntityReferences built;
    const std::uint8_t actor_seat = state.current_player;

    write_bank_row(state, tokens[kEatBankRow]);
    masks[kEatBankRow] = true;
    for (std::size_t relative = 0; relative < kPlayerCount; ++relative) {
        const auto seat = static_cast<std::uint8_t>((actor_seat + relative) % kPlayerCount);
        write_player_row(
            state.players[seat], relative, seat == state.starting_player,
            tokens[kEatPlayerRowBase + relative]);
        masks[kEatPlayerRowBase + relative] = true;
    }

    // Nobles: pack (rank << 8) | (slot << 4) | noble_id and insertion-sort <= 5 items.
    built.noble_reference.fill(static_cast<std::int8_t>(kEatNullReference));
    std::array<std::uint16_t, kVisibleNobleCount> noble_keys{};
    std::size_t noble_count = 0;
    for (std::size_t slot = 0; slot < kVisibleNobleCount; ++slot) {
        const OptionalCardId id = state.noble_ids[slot];
        if (!id) continue;
        const std::uint16_t noble_id = *id;
        if (noble_id >= kNobleCount) [[unlikely]] {
            throw std::out_of_range("unknown noble id");
        }
        const auto key = static_cast<std::uint16_t>(
            (static_cast<unsigned>(tables.noble_ranks[noble_id]) << 8)
            | (static_cast<unsigned>(slot) << 4)
            | noble_id);
        std::size_t pos = noble_count++;
        while (pos > 0 && key < noble_keys[pos - 1]) {
            noble_keys[pos] = noble_keys[pos - 1];
            --pos;
        }
        noble_keys[pos] = key;
    }
    for (std::size_t pos = 0; pos < noble_count; ++pos) {
        const std::uint16_t key = noble_keys[pos];
        const std::size_t noble_id = key & 0x0FU;
        const std::size_t slot = (key >> 4) & 0x0FU;
        tokens[kEatNobleRowBase + pos] = tables.noble_templates[noble_id];
        built.noble_reference[slot] = static_cast<std::int8_t>(kEatNobleRowBase + pos);
    }
    close_block(tokens, masks, kEatNobleRowBase, noble_count, kVisibleNobleCount);

    // Market cards: pack (rank << 8) | card_id and insertion-sort <= 12 items.
    built.card_reference.fill(static_cast<std::int8_t>(kEatNullReference));
    std::array<std::uint16_t, kMarketSlotCount> market_keys{};
    std::size_t market_count = 0;
    for (const OptionalCardId id : state.market_card_ids) {
        if (!id) continue;
        const std::uint16_t card_id = *id;
        if (card_id >= kCardCount) [[unlikely]] throw std::out_of_range("unknown card id");
        const auto key = static_cast<std::uint16_t>(
            (static_cast<unsigned>(tables.card_ranks[card_id]) << 8) | card_id);
        std::size_t pos = market_count++;
        while (pos > 0 && key < market_keys[pos - 1]) {
            market_keys[pos] = market_keys[pos - 1];
            --pos;
        }
        market_keys[pos] = key;
    }
    for (std::size_t pos = 0; pos < market_count; ++pos) {
        const std::size_t card_id = market_keys[pos] & 0xFFU;
        tokens[kEatMarketRowBase + pos] = tables.market_templates[card_id];
        built.card_reference[card_id] = static_cast<std::int8_t>(kEatMarketRowBase + pos);
    }
    close_block(tokens, masks, kEatMarketRowBase, market_count, kMarketSlotCount);

    for (std::size_t relative = 0; relative < kPlayerCount; ++relative) {
        const auto seat = static_cast<std::uint8_t>((actor_seat + relative) % kPlayerCount);
        // Only own reserves are buy targets.
        store_reserve_block(
            tokens, masks, tables, state.players[seat], relative,
            relative == 0 || index_other_reserves ? &built.card_reference : nullptr);
    }

    const TierCounts counts = tier_counts(state, catalog);
    for (std::size_t tier = 0; tier < kTierCount; ++tier) {
        std::array<float, kEatEntityWidth>& row = tokens[kEatTierRowBase + tier];
        row = {};
        row[kEatKindColumnBase + static_cast<std::size_t>(EntityKind::Tier)] = 1.0F;
        row[kEatTierColumnBase + tier] = 1.0F;
        const std::size_t pool = counts.unknown[tier];
        const std::size_t deck = counts.deck[tier];
        row[kEatPoolSizeColumn] = pool <= kCardCount
            ? tables.tier_div[tier][pool]
            : divide(pool, static_cast<float>(tables.tier_sizes[tier]));
        row[kEatDeckCountColumn] = deck <= kCardCount
            ? tables.tier_div[tier][deck]
            : divide(deck, static_cast<float>(tables.tier_sizes[tier]));
        masks[kEatTierRowBase + tier] = true;
    }

    // Unpack 90 unknown-card bits into 90 bools via 8-bool byte table.
    static_assert(kCardCount == 90);
    const auto& words = state.unknown_card_ids.words();
    if ((words[1] >> (kCardCount - 64)) != 0) [[unlikely]] {
        throw std::out_of_range("unknown card id");
    }
    for (std::size_t b = 0; b < 8; ++b) {
        const auto byte = static_cast<std::uint8_t>(words[0] >> (b * 8));
        std::memcpy(unknown_cards.data() + b * 8, kByteToBools[byte].data(), 8);
    }
    for (std::size_t b = 0; b < 3; ++b) {
        const auto byte = static_cast<std::uint8_t>(words[1] >> (b * 8));
        std::memcpy(unknown_cards.data() + 64 + b * 8, kByteToBools[byte].data(), 8);
    }
    unknown_cards[88] = ((words[1] >> 24) & 1U) != 0;
    unknown_cards[89] = ((words[1] >> 25) & 1U) != 0;

    return built;
}

inline void append_candidates(
    const DecisionPhase phase,
    const std::vector<TurnChoice>& choices,
    const EatEntityReferences& entities,
    EatFeatureOutput& out) {
    const std::size_t base = out.candidates.size();
    const std::size_t count = choices.size();
    out.candidates.resize(base + count);
    out.references.resize(base + count);
    out.eligible.resize(base + count);
    auto* const cand_out = out.candidates.data() + base;
    auto* const ref_out = out.references.data() + base;
    auto* const elig_out = out.eligible.data() + base;

    if (phase == DecisionPhase::Main) {
        for (std::size_t i = 0; i < count; ++i) {
            const TurnChoice& choice = choices[i];
            if (!choice.is_main()) [[unlikely]] {
                throw std::invalid_argument("EAT choice belongs to another phase");
            }
            const PrimaryFamily family = choice.family();
            auto& row = cand_out[i];
            row = {};
            row[kEatEffectColumnBase + static_cast<std::size_t>(candidate_effect(family))] = 1.0F;
            for (std::size_t color = 0; color < kTokenColorCount; ++color) {
                const int net = static_cast<int>(choice.token_delta(color))
                    - static_cast<int>(choice.payment(color));
                row[kEatNetTokenColumnBase + color] = signed_div7(net);
            }
            auto& ref = ref_out[i];
            ref[kEatTargetReference] = kEatNullReference;
            ref[kEatNobleReference] = kEatNullReference;
            if (family == PrimaryFamily::ReserveBlind) {
                const auto tier = choice.source_tier();
                if (!tier || *tier < 1 || *tier > kTierCount) [[unlikely]] {
                    throw std::invalid_argument("EAT candidate targets a tier outside the catalog");
                }
                ref[kEatTargetReference] = static_cast<std::int64_t>(kEatTierRowBase + *tier - 1);
            } else if (const auto card_id = choice.target_card_id()) {
                if (*card_id >= kCardCount || entities.card_reference[*card_id] == kEatNullReference) [[unlikely]] {
                    throw std::invalid_argument(
                        "EAT candidate targets a card outside the market and the actor's reserve");
                }
                ref[kEatTargetReference] = entities.card_reference[*card_id];
            }
            auto& elig = elig_out[i];
            elig = {};
            std::uint8_t mask = choice.eligible_nobles();
            while (mask != 0) {
                const unsigned slot = static_cast<unsigned>(std::countr_zero(mask));
                mask &= static_cast<std::uint8_t>(mask - 1U);
                if (slot >= kVisibleNobleCount || entities.noble_reference[slot] == kEatNullReference) [[unlikely]] {
                    throw std::invalid_argument(
                        "EAT candidate claims a noble slot that holds no visible noble");
                }
                elig[static_cast<std::size_t>(entities.noble_reference[slot]) - kEatNobleRowBase] = true;
            }
        }
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            const TurnChoice& choice = choices[i];
            if (!choice.is_cleanup()) [[unlikely]] {
                throw std::invalid_argument("EAT choice belongs to another phase");
            }
            auto& row = cand_out[i];
            row = {};
            row[kEatEffectColumnBase + static_cast<std::size_t>(CandidateEffect::ResourceOnly)] = 1.0F;
            for (std::size_t color = 0; color < kTokenColorCount; ++color) {
                row[kEatNetTokenColumnBase + color] =
                    signed_div7(-static_cast<int>(choice.returned(color)));
            }
            auto& ref = ref_out[i];
            ref[kEatTargetReference] = kEatNullReference;
            if (const auto noble_slot = choice.noble_slot()) {
                if (*noble_slot >= kVisibleNobleCount
                    || entities.noble_reference[*noble_slot] == kEatNullReference) [[unlikely]] {
                    throw std::invalid_argument(
                        "EAT candidate claims a noble slot that holds no visible noble");
                }
                ref[kEatNobleReference] = entities.noble_reference[*noble_slot];
            } else {
                ref[kEatNobleReference] = kEatNullReference;
            }
            elig_out[i] = {};
        }
    }
}

}  // namespace cppsml::internal
