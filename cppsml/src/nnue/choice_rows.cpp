#include "cppsml/nnue/choice_rows.hpp"

#include "rows_internal.hpp"
#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace cppsml {
namespace {

using nnue_internal::NnueBoard;

// Identity rows, in `NnueChoiceFamily` order, from the layout's identity base.
constexpr std::uint32_t kGoldPaidCap = 5;
constexpr std::uint32_t kReturnedCap = 3;
constexpr std::uint32_t kEligibleRows = 2;
constexpr std::uint32_t kKindRows = 0;
constexpr std::uint32_t kShapeRows = kKindRows + kNnueChoiceKindCount;
constexpr std::uint32_t kBlindRows = kShapeRows + kNnueTakeShapeCount;
constexpr std::uint32_t kGoldRows = kBlindRows + kTierCount;
constexpr std::uint32_t kReturnedRows = kGoldRows + kGoldPaidCap;
constexpr std::uint32_t kNobleRows = kReturnedRows + kTokenColorCount * kReturnedCap;
constexpr std::uint32_t kEligibleBase = kNobleRows + kNobleCount;
constexpr std::uint32_t kIdentityRows = kEligibleBase + kEligibleRows;

constexpr std::size_t kGold = static_cast<std::size_t>(Color::Gold);

NnueChoiceKind kind_of(const TurnChoice& choice) {
    if (choice.phase == DecisionPhase::Cleanup) return NnueChoiceKind::Cleanup;
    switch (choice.primary.family) {
        case PrimaryFamily::Take: return NnueChoiceKind::Take;
        case PrimaryFamily::ReserveVisible: return NnueChoiceKind::ReserveVisible;
        case PrimaryFamily::ReserveBlind: return NnueChoiceKind::ReserveBlind;
        case PrimaryFamily::BuyVisible: return NnueChoiceKind::BuyVisible;
        case PrimaryFamily::BuyReserved: return NnueChoiceKind::BuyReserved;
        case PrimaryFamily::PassForced: return NnueChoiceKind::PassForced;
    }
    throw std::invalid_argument("unknown primary family");
}

// The take shape of a take's net gains.
NnueTakeShape take_shape(const Primary& primary) {
    std::uint32_t colors = 0, tokens = 0;
    for (const std::int8_t delta : primary.token_delta) {
        if (delta > 0) {
            ++colors;
            tokens += static_cast<std::uint32_t>(delta);
        }
    }
    if (tokens == 0) return NnueTakeShape::Null;
    if (colors == 1 && tokens == 2) return NnueTakeShape::TwoSame;
    return colors == 1 ? NnueTakeShape::One
        : colors == 2  ? NnueTakeShape::TwoDistinct
                       : NnueTakeShape::ThreeDistinct;
}

// The actor claims a noble: its prestige and count, and the noble leaves the board when
// it is known which one (`slot`).
void claim_noble(NnueBoard& board, PlayerState& player, const std::uint16_t prestige,
                 const std::optional<std::size_t> slot) {
    player.prestige = static_cast<std::uint16_t>(player.prestige + prestige);
    ++player.noble_count;
    if (slot) board.nobles[*slot].reset();
}

// A card leaves its market slot, which the deck's top card will refill.
void vacate(NnueBoard& board, const Primary& primary) {
    const std::uint8_t tier = *primary.source_tier;
    board.market[(static_cast<std::size_t>(tier) - 1) * kMarketSlotsPerTier + *primary.source_slot].reset();
    if (board.deck[tier - 1U] > 0) --board.deck[tier - 1U];
}

void place_reserve(PlayerState& player, const Reserve& reserve) {
    for (std::optional<Reserve>& slot : player.reserves) {
        if (!slot) {
            slot = reserve;
            return;
        }
    }
    throw std::invalid_argument("a reservation needs a free reserve slot");
}

void gain_card(PlayerState& player, const Card& card) {
    ++player.bonuses[static_cast<std::size_t>(card.bonus)];
    player.prestige = static_cast<std::uint16_t>(player.prestige + card.prestige);
    ++player.purchased_cards;
}

// `board` after `choice`'s deterministic effect (see the header).
void apply_choice(NnueBoard& board, const TurnChoice& choice, const Catalog& catalog) {
    PlayerState& player = board.players[board.actor];
    if (choice.phase == DecisionPhase::Cleanup) {
        for (std::size_t color = 0; color < kTokenColorCount; ++color) {
            player.tokens[color] = static_cast<std::uint8_t>(player.tokens[color] - choice.returned[color]);
            board.bank[color] = static_cast<std::uint8_t>(board.bank[color] + choice.returned[color]);
        }
        if (choice.noble_slot) {
            const std::size_t slot = *choice.noble_slot;
            claim_noble(board, player, catalog.noble(*board.nobles[slot]).prestige, slot);
        }
        return;
    }
    const Primary& primary = choice.primary;
    for (std::size_t color = 0; color < kTokenColorCount; ++color) {
        const int net = primary.token_delta[color] - primary.payment[color];
        player.tokens[color] = static_cast<std::uint8_t>(player.tokens[color] + net);
        board.bank[color] = static_cast<std::uint8_t>(board.bank[color] - net);
    }
    switch (primary.family) {
        case PrimaryFamily::ReserveVisible:
            place_reserve(player, Reserve{*primary.source_tier, *primary.target_card_id, false});
            vacate(board, primary);
            break;
        case PrimaryFamily::ReserveBlind: {
            place_reserve(player, Reserve{*primary.source_tier, std::nullopt, true});
            std::uint32_t& deck = board.deck[*primary.source_tier - 1U];
            if (deck > 0) --deck;
            break;
        }
        case PrimaryFamily::BuyVisible:
            gain_card(player, catalog.card(*primary.target_card_id));
            vacate(board, primary);
            break;
        case PrimaryFamily::BuyReserved:
            player.reserves[*primary.reserve_slot].reset();
            gain_card(player, catalog.card(*primary.target_card_id));
            break;
        case PrimaryFamily::Take:
        case PrimaryFamily::PassForced:
            break;
    }
    // An eligible noble is claimed at the turn's cleanup; which one is known now only
    // when a single one is eligible.
    if (choice.eligible_nobles != 0) {
        std::size_t first = kMaxVisibleNobles;
        for (std::size_t slot = 0; slot < kMaxVisibleNobles; ++slot) {
            if (contains(choice.eligible_nobles, slot)) {
                first = slot;
                break;
            }
        }
        const bool single = std::popcount(static_cast<unsigned>(choice.eligible_nobles)) == 1;
        claim_noble(board, player, catalog.noble(*board.nobles[first]).prestige,
                    single ? std::optional<std::size_t>(first) : std::nullopt);
    }
}

void add_identity_rows(const TurnChoice& choice, const std::uint32_t base, std::vector<std::int32_t>& out) {
    const auto add = [&](const std::uint32_t row) { out.push_back(static_cast<std::int32_t>(base + row) + 1); };
    const NnueChoiceKind kind = kind_of(choice);
    add(kKindRows + static_cast<std::uint32_t>(kind));
    if (kind == NnueChoiceKind::Cleanup) {
        for (std::size_t color = 0; color < kTokenColorCount; ++color) {
            if (choice.returned[color] > 0) {
                add(kReturnedRows + static_cast<std::uint32_t>(color) * kReturnedCap
                    + std::min<std::uint32_t>(choice.returned[color], kReturnedCap) - 1);
            }
        }
        // The claimed noble's id is not in the choice; the caller's board names it.
        return;
    }
    const Primary& primary = choice.primary;
    if (kind == NnueChoiceKind::Take) {
        add(kShapeRows + static_cast<std::uint32_t>(take_shape(primary)));
        if (std::any_of(primary.token_delta.begin(), primary.token_delta.end(),
                        [](const std::int8_t delta) { return delta < 0; })) {
            add(kShapeRows + static_cast<std::uint32_t>(NnueTakeShape::WithReturn));
        }
    }
    if (kind == NnueChoiceKind::ReserveBlind) add(kBlindRows + *primary.source_tier - 1U);
    if (primary.payment[kGold] > 0) {
        add(kGoldRows + std::min<std::uint32_t>(primary.payment[kGold], kGoldPaidCap) - 1);
    }
    const int eligible = std::popcount(static_cast<unsigned>(choice.eligible_nobles));
    if (eligible > 0) add(kEligibleBase + (eligible > 1 ? 1U : 0U));
}

}  // namespace

std::string_view nnue_choice_family_name(const NnueChoiceFamily family) {
    switch (family) {
        case NnueChoiceFamily::Kind: return "kind";
        case NnueChoiceFamily::TakeShape: return "take_shape";
        case NnueChoiceFamily::BlindTier: return "blind_tier";
        case NnueChoiceFamily::GoldPaid: return "gold_paid";
        case NnueChoiceFamily::Returned: return "returned";
        case NnueChoiceFamily::Noble: return "noble";
        case NnueChoiceFamily::Eligible: return "eligible";
    }
    throw std::invalid_argument("unknown NNUE choice row family");
}

NnueChoiceLayout::NnueChoiceLayout(const std::uint8_t seat_offsets) : state_(seat_offsets) {}

std::uint32_t NnueChoiceLayout::size() const noexcept { return state_.size() + kIdentityRows; }

std::vector<NnueChoiceRowInfo> NnueChoiceLayout::identity_rows() const {
    std::vector<NnueChoiceRowInfo> out;
    out.reserve(kIdentityRows);
    std::uint32_t group = 0;
    for (std::uint8_t kind = 0; kind < kNnueChoiceKindCount; ++kind) {
        out.push_back({.family = NnueChoiceFamily::Kind, .variable = kind, .group = group});
    }
    ++group;
    for (std::uint8_t shape = 0; shape < kNnueTakeShapeCount; ++shape) {
        out.push_back({.family = NnueChoiceFamily::TakeShape, .variable = shape,
                       .group = shape == static_cast<std::uint8_t>(NnueTakeShape::WithReturn) ? group + 1 : group});
    }
    group += 2;
    for (std::int8_t tier = 1; tier <= static_cast<std::int8_t>(kTierCount); ++tier) {
        out.push_back({.family = NnueChoiceFamily::BlindTier, .tier = tier, .group = group});
    }
    ++group;
    for (std::int16_t value = 1; value <= static_cast<std::int16_t>(kGoldPaidCap); ++value) {
        out.push_back({.family = NnueChoiceFamily::GoldPaid,
                       .color = static_cast<std::int8_t>(kGold), .value = value, .ordered = true,
                       .group = group});
    }
    ++group;
    for (std::int8_t color = 0; color < static_cast<std::int8_t>(kTokenColorCount); ++color) {
        for (std::int16_t value = 1; value <= static_cast<std::int16_t>(kReturnedCap); ++value) {
            out.push_back({.family = NnueChoiceFamily::Returned, .color = color, .value = value,
                           .ordered = true, .group = group});
        }
        ++group;
    }
    for (std::int16_t noble = 0; noble < static_cast<std::int16_t>(kNobleCount); ++noble) {
        out.push_back({.family = NnueChoiceFamily::Noble, .noble = noble, .group = group});
    }
    ++group;
    for (std::int16_t value = 1; value <= static_cast<std::int16_t>(kEligibleRows); ++value) {
        out.push_back({.family = NnueChoiceFamily::Eligible, .value = value, .ordered = true,
                       .group = group});
    }
    if (out.size() != kIdentityRows) throw std::logic_error("NNUE choice rows disagree with their layout");
    return out;
}

void extract_nnue_choice_rows(
    const PlayerView& view, const std::span<const TurnChoice> choices, const Catalog& catalog,
    const NnueChoiceLayout& layout, NnueChoiceRows& out) {
    const NnueRowLayout& state_layout = layout.state();
    const NnueBoard board = nnue_internal::nnue_board(view, catalog, state_layout);
    // A choice changes the shared rows and the actor's own rows; of another seat's rows only
    // its relations to a card that leaves the market or a noble that leaves the board.
    nnue_internal::ActorFacts before, after;
    nnue_internal::actor_facts(board, catalog, state_layout, before);

    out.offsets.assign(1, 0);
    out.entries.clear();
    const std::uint32_t identity = layout.identity_base();
    const auto add = [&](const std::uint32_t row) { out.entries.push_back(static_cast<std::int32_t>(row) + 1); };
    const auto remove = [&](const std::uint32_t row) { out.entries.push_back(-static_cast<std::int32_t>(row) - 1); };
    for (const TurnChoice& choice : choices) {
        if (choice.phase != view.phase()) {
            throw std::invalid_argument("a choice belongs to another decision phase");
        }
        NnueBoard next = board;
        apply_choice(next, choice, catalog);
        nnue_internal::actor_facts(next, catalog, state_layout, after);
        // Keep additions in successor order and removals in predecessor order: the policy
        // sums floats in exactly this sequence. Compact each stream without a row-id table.
        std::array<std::int32_t, before.slots.size()> added, removed;
        std::size_t gains = 0, losses = 0;
        for (std::size_t i = 0; i < before.slots.size(); ++i) {
            const auto old = before.slots[i], now = after.slots[i];
            added[gains] = now;
            removed[losses] = -static_cast<std::int32_t>(old);
            gains += (old != now) & (now != 0);
            losses += (old != now) & (old != 0);
        }
        out.entries.insert(out.entries.end(), added.begin(), added.begin() + gains);
        out.entries.insert(out.entries.end(), removed.begin(), removed.begin() + losses);
        for (std::size_t slot = 0; slot < kMarketSlotCount; ++slot) {
            if (!board.market[slot] || next.market[slot]) continue;
            const std::uint16_t card = *board.market[slot];
            for (std::uint32_t offset = 1; offset < board.seats; ++offset) {
                const PlayerState& player = board.players[(board.actor + offset) % board.seats];
                remove(nnue_internal::nnue_market_relation_row(state_layout, offset, card,
                                                               purchase_deficit(player, catalog.card(card))));
            }
        }
        for (std::size_t slot = 0; slot < kMaxVisibleNobles; ++slot) {
            if (!board.nobles[slot] || next.nobles[slot]) continue;
            const std::uint16_t noble = *board.nobles[slot];
            for (std::uint32_t offset = 1; offset < board.seats; ++offset) {
                const PlayerState& player = board.players[(board.actor + offset) % board.seats];
                remove(nnue_internal::nnue_noble_relation_row(state_layout, offset, noble,
                                                              noble_deficit(player, catalog.noble(noble))));
            }
        }
        add_identity_rows(choice, identity, out.entries);
        if (choice.phase == DecisionPhase::Cleanup && choice.noble_slot) {
            add(identity + kNobleRows + *board.nobles[*choice.noble_slot]);
        }
        out.offsets.push_back(static_cast<std::uint32_t>(out.entries.size()));
    }
}

}  // namespace cppsml
