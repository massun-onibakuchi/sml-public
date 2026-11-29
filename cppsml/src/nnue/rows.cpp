#include "rows_internal.hpp"

#include "cppsml/common/purchase.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace cppsml {
namespace {

constexpr std::uint32_t kColors = kGemColorCount;
constexpr std::uint32_t kGold = static_cast<std::uint32_t>(Color::Gold);

// Seat-count rows of one offset, in `NnueSeatVariable` order.
constexpr std::uint32_t kSeatPrestige = 0;
constexpr std::uint32_t kSeatBonus = kSeatPrestige + kNnuePrestigeCap;
constexpr std::uint32_t kSeatGem = kSeatBonus + kColors * kNnueBonusCap;
constexpr std::uint32_t kSeatGold = kSeatGem + kColors * kNnueGemCap;
constexpr std::uint32_t kSeatHand = kSeatGold + kNnueGoldCap;
constexpr std::uint32_t kSeatPurchases = kSeatHand + kNnueHandCap;
constexpr std::uint32_t kSeatReserves = kSeatPurchases + kNnuePurchaseCap;
constexpr std::uint32_t kSeatNobles = kSeatReserves + kNnueReserveCap;
constexpr std::uint32_t kSeatStride = kSeatNobles + kNnueNobleCountCap;

constexpr std::uint32_t kPowerStride = kColors * kNnuePowerCap;
constexpr std::uint32_t kBankGold = kColors * kNnueGemCap;
constexpr std::uint32_t kBankRows = kBankGold + kNnueGoldCap;
constexpr std::uint32_t kDeckBands = static_cast<std::uint32_t>(kNnueDeckBands.size());
constexpr std::uint32_t kDeckRows = kTierCount * kDeckBands;

// Turn rows, in `NnueTurnVariable` order.
constexpr std::uint32_t kTurnActor = 0;
constexpr std::uint32_t kTurnStarter = kTurnActor + kMaxPlayers;
constexpr std::uint32_t kTurnSeats = kTurnStarter + kMaxPlayers;
constexpr std::uint32_t kTurnToMove = kTurnSeats + (kMaxPlayers - kMinPlayers + 1);
constexpr std::uint32_t kTurnFinalToMove = kTurnToMove + 1;
constexpr std::uint32_t kTurnFinalMoved = kTurnFinalToMove + 1;
constexpr std::uint32_t kTurnFinal = kTurnFinalMoved + 1;
constexpr std::uint32_t kTurnCleanup = kTurnFinal + 1;
constexpr std::uint32_t kTurnRows = kTurnCleanup + 1;

constexpr std::uint32_t kReserveHidden = kCardCount;
constexpr std::uint32_t kReserveConcealed = kReserveHidden + kTierCount * kNnueReserveCap;
constexpr std::uint32_t kReserveStride = kReserveConcealed + kNnueReserveCap;
constexpr std::uint32_t kCardRelationStride = kCardCount * kNnueDeficitRows;
constexpr std::uint32_t kNobleRelationStride = kNobleCount * kNnueDeficitRows;

// Active rows of one frame at `seats` seats: per seat its counts, buying powers, reserve
// rows, card relations and noble relations; then the bank, decks, nobles, turn and market.
constexpr std::size_t active_bound(const std::size_t seats) {
    const std::size_t nobles = seats + 1;
    return seats * (8 + 2 * kColors + kColors + (kReserveSlotsPerPlayer + 1)
                    + kMarketSlotCount + kReserveSlotsPerPlayer + nobles)
        + (kColors + 1) + kTierCount + nobles + 7 + kMarketSlotCount;
}
static_assert(active_bound(kMaxPlayers) <= kNnueMaxActiveRows);

// The row of a positive count: `first + min(count, cap) - 1`.
struct Rows {
    std::uint16_t* out;
    std::uint16_t count{};
    void add(const std::uint32_t row) { out[count++] = static_cast<std::uint16_t>(row); }
    void absent() {}
    void counted(const std::uint32_t first, const std::uint32_t amount, const std::uint32_t cap) {
        if (amount > 0) add(first + std::min(amount, cap) - 1);
    }
};

// Same feature definitions as Rows, but retain empty slots for positional comparison.
struct FactSlots {
    std::uint16_t* out;
    std::uint32_t base;
    void add(const std::uint32_t row) { *out++ = static_cast<std::uint16_t>(base + row + 1); }
    void absent() { *out++ = 0; }
    void counted(const std::uint32_t first, const std::uint32_t amount, const std::uint32_t cap) {
        *out++ = amount ? static_cast<std::uint16_t>(base + first + std::min(amount, cap)) : 0;
    }
};

// One seat's rows without their offset term: a frame adds `offset * stride` per family.
struct SeatRows {
    std::array<std::uint16_t, 16> counts{};
    std::array<std::uint16_t, kColors> power{};
    std::array<std::uint16_t, kReserveSlotsPerPlayer + 1> reserve{};
    std::array<std::uint16_t, kMarketSlotCount> market_relation{};
    std::array<std::uint16_t, kReserveSlotsPerPlayer> reserve_relation{};
    std::array<std::uint16_t, kMaxVisibleNobles> noble_relation{};
    std::uint16_t count_rows{}, power_rows{}, reserve_rows{};
    std::uint16_t market_relations{}, reserve_relations{}, noble_relations{};
};

template <class Sink>
void emit_seat(const nnue_internal::NnueBoard& board, const PlayerState& player, const Catalog& catalog,
               Sink& counts, Sink& power, Sink& reserve, Sink& market_relation,
               Sink& reserve_relation, Sink& noble_relation) {
    std::uint32_t hand = 0;
    for (const std::uint8_t held : player.tokens) hand += held;
    counts.counted(kSeatPrestige, player.prestige, kNnuePrestigeCap);
    for (std::uint32_t color = 0; color < kColors; ++color) {
        counts.counted(kSeatBonus + color * kNnueBonusCap, player.bonuses[color], kNnueBonusCap);
        counts.counted(kSeatGem + color * kNnueGemCap, player.tokens[color], kNnueGemCap);
        power.counted(color * kNnuePowerCap,
                      static_cast<std::uint32_t>(player.bonuses[color]) + player.tokens[color],
                      kNnuePowerCap);
    }
    counts.counted(kSeatGold, player.tokens[kGold], kNnueGoldCap);
    counts.counted(kSeatHand, hand, kNnueHandCap);
    counts.counted(kSeatPurchases, player.purchased_cards, kNnuePurchaseCap);

    std::array<std::uint32_t, kTierCount> hidden{};
    std::uint32_t held = 0, concealed = 0;
    for (const std::optional<Reserve>& slot : player.reserves) {
        if (!slot) {
            reserve.absent();
            reserve_relation.absent();
            continue;
        }
        ++held;
        if (!slot->card_id) {
            reserve.absent();
            reserve_relation.absent();
            ++hidden[slot->tier - 1U];
            continue;
        }
        const std::uint32_t card = *slot->card_id;
        reserve.add(card);
        if (slot->concealed) ++concealed;
        reserve_relation.add(card * kNnueDeficitRows + std::min<std::uint32_t>(
            purchase_deficit(player, catalog.card(*slot->card_id)), kNnueDeficitRows - 1));
    }
    for (std::uint32_t tier = 0; tier < kTierCount; ++tier) {
        reserve.counted(kReserveHidden + tier * kNnueReserveCap, hidden[tier], kNnueReserveCap);
    }
    reserve.counted(kReserveConcealed, concealed, kNnueReserveCap);
    counts.counted(kSeatReserves, held, kNnueReserveCap);
    counts.counted(kSeatNobles, player.noble_count, kNnueNobleCountCap);

    for (const std::optional<std::uint16_t>& card : board.market) {
        if (!card) {
            market_relation.absent();
            continue;
        }
        market_relation.add(*card * kNnueDeficitRows + std::min<std::uint32_t>(
            purchase_deficit(player, catalog.card(*card)), kNnueDeficitRows - 1));
    }
    for (const std::optional<std::uint16_t>& noble : board.nobles) {
        if (!noble) {
            noble_relation.absent();
            continue;
        }
        noble_relation.add(*noble * kNnueDeficitRows + std::min<std::uint32_t>(
            noble_deficit(player, catalog.noble(*noble)), kNnueDeficitRows - 1));
    }
}

void seat_rows(const nnue_internal::NnueBoard& board, const PlayerState& player, const Catalog& catalog,
               SeatRows& out) {
    Rows counts{out.counts.data()}, power{out.power.data()}, reserve{out.reserve.data()};
    Rows market_relation{out.market_relation.data()}, reserve_relation{out.reserve_relation.data()};
    Rows noble_relation{out.noble_relation.data()};
    emit_seat(board, player, catalog, counts, power, reserve, market_relation, reserve_relation, noble_relation);
    out.count_rows = counts.count;
    out.power_rows = power.count;
    out.reserve_rows = reserve.count;
    out.market_relations = market_relation.count;
    out.reserve_relations = reserve_relation.count;
    out.noble_relations = noble_relation.count;
}

void add_all(Rows& rows, const std::uint32_t base, const std::uint16_t* local, const std::uint16_t count) {
    for (std::uint16_t index = 0; index < count; ++index) rows.add(base + local[index]);
}

}  // namespace

std::string_view nnue_family_name(const NnueFamily family) {
    switch (family) {
        case NnueFamily::SeatCount: return "seat_count";
        case NnueFamily::BuyingPower: return "buying_power";
        case NnueFamily::Bank: return "bank";
        case NnueFamily::Deck: return "deck";
        case NnueFamily::Noble: return "noble";
        case NnueFamily::Turn: return "turn";
        case NnueFamily::Market: return "market";
        case NnueFamily::Reserve: return "reserve";
        case NnueFamily::CardRelation: return "card_relation";
        case NnueFamily::NobleRelation: return "noble_relation";
    }
    throw std::invalid_argument("unknown NNUE row family");
}

NnueRowLayout::NnueRowLayout(const std::uint8_t seat_offsets) : seat_offsets_(seat_offsets) {
    if (!supported_player_count(seat_offsets)) {
        throw std::invalid_argument("an NNUE row layout holds two to four seat offsets");
    }
    const std::uint32_t seats = seat_offsets;
    const std::array<std::uint32_t, kNnueFamilyCount> sizes{
        seats * kSeatStride, seats * kPowerStride, kBankRows, kDeckRows, kNobleCount, kTurnRows,
        kCardCount, seats * kReserveStride, 2 * seats * kCardRelationStride,
        seats * kNobleRelationStride};
    for (std::size_t family = 0; family < kNnueFamilyCount; ++family) {
        base_[family] = size_;
        size_ += sizes[family];
    }
}

std::vector<NnueRowInfo> NnueRowLayout::rows() const {
    std::vector<NnueRowInfo> out;
    out.reserve(size_);
    std::uint32_t group = 0, pool = 0;
    // One count: `cap` rows of ascending value in a group and pool of their own.
    const auto count = [&](NnueRowInfo info, const std::uint32_t cap) {
        info.ordered = true;
        info.group = group++;
        info.pool = pool++;
        info.pool_capacity = 1;
        for (std::uint32_t value = 1; value <= cap; ++value) {
            info.value = static_cast<std::int16_t>(value);
            out.push_back(info);
        }
    };
    const std::uint32_t seats = seat_offsets_;
    const auto noble_capacity = static_cast<std::uint16_t>(visible_noble_count(seat_offsets_));
    for (std::uint32_t offset = 0; offset < seats; ++offset) {
        NnueRowInfo info{.family = NnueFamily::SeatCount,
                         .seat_offset = static_cast<std::int8_t>(offset)};
        const auto variable = [&](const NnueSeatVariable which, const std::int8_t color = -1) {
            NnueRowInfo row = info;
            row.variable = static_cast<std::uint8_t>(which);
            row.color = color;
            return row;
        };
        count(variable(NnueSeatVariable::Prestige), kNnuePrestigeCap);
        for (std::int8_t color = 0; color < static_cast<std::int8_t>(kColors); ++color) {
            count(variable(NnueSeatVariable::Bonus, color), kNnueBonusCap);
        }
        for (std::int8_t color = 0; color < static_cast<std::int8_t>(kColors); ++color) {
            count(variable(NnueSeatVariable::Gem, color), kNnueGemCap);
        }
        count(variable(NnueSeatVariable::Gold, static_cast<std::int8_t>(kGold)), kNnueGoldCap);
        count(variable(NnueSeatVariable::Hand), kNnueHandCap);
        count(variable(NnueSeatVariable::Purchases), kNnuePurchaseCap);
        count(variable(NnueSeatVariable::Reserves), kNnueReserveCap);
        count(variable(NnueSeatVariable::Nobles), kNnueNobleCountCap);
    }
    for (std::uint32_t offset = 0; offset < seats; ++offset) {
        for (std::int8_t color = 0; color < static_cast<std::int8_t>(kColors); ++color) {
            count({.family = NnueFamily::BuyingPower,
                   .seat_offset = static_cast<std::int8_t>(offset), .color = color},
                  kNnuePowerCap);
        }
    }
    for (std::int8_t color = 0; color < static_cast<std::int8_t>(kColors); ++color) {
        count({.family = NnueFamily::Bank, .color = color}, kNnueGemCap);
    }
    count({.family = NnueFamily::Bank, .color = static_cast<std::int8_t>(kGold)}, kNnueGoldCap);
    for (std::int8_t tier = 1; tier <= static_cast<std::int8_t>(kTierCount); ++tier) {
        count({.family = NnueFamily::Deck, .tier = tier}, kDeckBands);
    }
    for (std::int16_t noble = 0; noble < static_cast<std::int16_t>(kNobleCount); ++noble) {
        out.push_back({.family = NnueFamily::Noble, .noble = noble, .group = group++,
                       .pool = pool, .pool_capacity = noble_capacity});
    }
    ++pool;
    // One exclusive group of turn rows per operand kind; flags are groups of their own.
    const auto turn = [&](const NnueTurnVariable which, const std::int16_t value) {
        out.push_back({.family = NnueFamily::Turn, .variable = static_cast<std::uint8_t>(which),
                       .value = value, .group = group, .pool = pool, .pool_capacity = 1});
    };
    for (std::int16_t offset = 0; offset < kMaxPlayers; ++offset) {
        turn(NnueTurnVariable::ActorOffset, offset);
    }
    ++group, ++pool;
    for (std::int16_t offset = 0; offset < kMaxPlayers; ++offset) {
        turn(NnueTurnVariable::StarterOffset, offset);
    }
    ++group, ++pool;
    for (std::int16_t count_ = kMinPlayers; count_ <= kMaxPlayers; ++count_) {
        turn(NnueTurnVariable::SeatCount, count_);
    }
    ++group, ++pool;
    turn(NnueTurnVariable::ToMove, -1);
    ++group, ++pool;
    turn(NnueTurnVariable::FinalToMove, -1);
    turn(NnueTurnVariable::FinalMoved, -1);
    ++group, ++pool;
    turn(NnueTurnVariable::Final, -1);
    ++group, ++pool;
    turn(NnueTurnVariable::Cleanup, -1);
    ++group, ++pool;
    for (std::int16_t card = 0; card < static_cast<std::int16_t>(kCardCount); ++card) {
        out.push_back({.family = NnueFamily::Market, .card = card, .group = group++, .pool = pool,
                       .pool_capacity = static_cast<std::uint16_t>(kMarketSlotCount)});
    }
    ++pool;
    for (std::uint32_t offset = 0; offset < seats; ++offset) {
        const auto seat = static_cast<std::int8_t>(offset);
        for (std::int16_t card = 0; card < static_cast<std::int16_t>(kCardCount); ++card) {
            out.push_back({.family = NnueFamily::Reserve,
                           .variable = static_cast<std::uint8_t>(NnueReserveVariable::Identity),
                           .seat_offset = seat, .card = card, .group = group++, .pool = pool,
                           .pool_capacity = static_cast<std::uint16_t>(kReserveSlotsPerPlayer)});
        }
        ++pool;
        for (std::int8_t tier = 1; tier <= static_cast<std::int8_t>(kTierCount); ++tier) {
            count({.family = NnueFamily::Reserve,
                   .variable = static_cast<std::uint8_t>(NnueReserveVariable::HiddenTierCount),
                   .seat_offset = seat, .tier = tier},
                  kNnueReserveCap);
        }
        count({.family = NnueFamily::Reserve,
               .variable = static_cast<std::uint8_t>(NnueReserveVariable::ConcealedCount),
               .seat_offset = seat},
              kNnueReserveCap);
    }
    // One group per (seat, card) or (seat, noble): its deficit rows exclude each other.
    const auto relation = [&](NnueRowInfo info, const std::uint16_t capacity) {
        info.group = group++;
        info.pool = pool;
        info.pool_capacity = capacity;
        for (std::uint32_t deficit = 0; deficit < kNnueDeficitRows; ++deficit) {
            info.value = static_cast<std::int16_t>(deficit);
            out.push_back(info);
        }
    };
    for (const NnueCardZone zone : {NnueCardZone::Market, NnueCardZone::Reserve}) {
        const auto capacity = static_cast<std::uint16_t>(
            zone == NnueCardZone::Market ? kMarketSlotCount : kReserveSlotsPerPlayer);
        for (std::uint32_t offset = 0; offset < seats; ++offset) {
            for (std::int16_t card = 0; card < static_cast<std::int16_t>(kCardCount); ++card) {
                relation({.family = NnueFamily::CardRelation,
                          .seat_offset = static_cast<std::int8_t>(offset),
                          .zone = static_cast<std::int8_t>(zone), .card = card},
                         capacity);
            }
            ++pool;
        }
    }
    for (std::uint32_t offset = 0; offset < seats; ++offset) {
        for (std::int16_t noble = 0; noble < static_cast<std::int16_t>(kNobleCount); ++noble) {
            relation({.family = NnueFamily::NobleRelation,
                      .seat_offset = static_cast<std::int8_t>(offset), .noble = noble},
                     noble_capacity);
        }
        ++pool;
    }
    if (out.size() != size_) throw std::logic_error("NNUE row table disagrees with its layout");
    return out;
}

namespace nnue_internal {

NnueBoard nnue_board(const PlayerView& view, const Catalog& catalog, const NnueRowLayout& layout) {
    const State& state = view.state();
    if (!supported_player_count(state.player_count) || state.player_count > layout.seat_offsets()) {
        throw std::invalid_argument("the decision has more seats than the NNUE row layout holds");
    }
    NnueBoard board;
    board.seats = state.player_count;
    board.actor = state.current_player;
    board.starter = state.starting_player;
    board.endgame = state.endgame_triggered;
    board.cleanup = view.phase() == DecisionPhase::Cleanup;
    board.players = state.players;
    board.bank = state.bank_tokens;
    board.market = state.market_card_ids;
    board.nobles = state.noble_ids;
    const TierCounts tiers = tier_counts(state, catalog);
    for (std::uint32_t tier = 0; tier < kTierCount; ++tier) {
        board.deck[tier] = static_cast<std::uint32_t>(tiers.deck[tier]);
    }
    return board;
}

namespace {

// Rows every frame shares: the bank, the decks, the nobles and the market.
template <class Sink>
void shared_rows(const NnueBoard& board, const NnueRowLayout& layout, Sink& shared) {
    const std::uint32_t bank = layout.base(NnueFamily::Bank);
    for (std::uint32_t color = 0; color < kColors; ++color) {
        shared.counted(bank + color * kNnueGemCap, board.bank[color], kNnueGemCap);
    }
    shared.counted(bank + kBankGold, board.bank[kGold], kNnueGoldCap);
    for (std::uint32_t tier = 0; tier < kTierCount; ++tier) {
        std::uint32_t band = 0;
        while (band < kDeckBands && board.deck[tier] >= kNnueDeckBands[band]) ++band;
        shared.counted(layout.base(NnueFamily::Deck) + tier * kDeckBands, band, kDeckBands);
    }
    for (const std::optional<std::uint16_t>& noble : board.nobles) {
        if (noble) shared.add(layout.base(NnueFamily::Noble) + *noble);
        else shared.absent();
    }
    for (const std::optional<std::uint16_t>& card : board.market) {
        if (card) shared.add(layout.base(NnueFamily::Market) + *card);
        else shared.absent();
    }
}

// One seat's rows at `offset` from the frame's seat.
void offset_rows(const SeatRows& seat, const std::uint32_t offset, const NnueRowLayout& layout, Rows& rows) {
    add_all(rows, layout.base(NnueFamily::SeatCount) + offset * kSeatStride, seat.counts.data(), seat.count_rows);
    add_all(rows, layout.base(NnueFamily::BuyingPower) + offset * kPowerStride, seat.power.data(), seat.power_rows);
    add_all(rows, layout.base(NnueFamily::Reserve) + offset * kReserveStride, seat.reserve.data(), seat.reserve_rows);
    const std::uint32_t relation = layout.base(NnueFamily::CardRelation);
    add_all(rows, relation + offset * kCardRelationStride, seat.market_relation.data(), seat.market_relations);
    add_all(rows, relation + (layout.seat_offsets() + offset) * kCardRelationStride,
            seat.reserve_relation.data(), seat.reserve_relations);
    add_all(rows, layout.base(NnueFamily::NobleRelation) + offset * kNobleRelationStride,
            seat.noble_relation.data(), seat.noble_relations);
}

}  // namespace

void nnue_frames(
    const NnueBoard& board, const Catalog& catalog, const NnueRowLayout& layout,
    const std::uint8_t frame_count, NnueFrames& out) {
    const std::uint32_t seats = board.seats;
    if (seats < kMinPlayers || seats > kMaxPlayers) throw std::logic_error("an NNUE board holds two to four seats");
    const std::uint32_t actor = board.actor;
    const std::uint32_t starter = board.starter;

    std::array<SeatRows, kMaxPlayers> per_seat;
    for (std::uint32_t seat = 0; seat < seats; ++seat) {
        seat_rows(board, board.players[seat], catalog, per_seat[seat]);
    }
    Rows shared{out.frames[0].rows.data()};
    shared_rows(board, layout, shared);

    // Seats still to move in this round, the actor included.
    const std::uint32_t to_go = (starter + seats - actor - 1) % seats + 1;
    const std::uint32_t turn = layout.base(NnueFamily::Turn);
    out.count = frame_count;
    for (std::uint32_t frame = 0; frame < frame_count; ++frame) {
        NnueFrame& target = out.frames[frame];
        if (frame > 0) {
            std::memcpy(target.rows.data(), out.frames[0].rows.data(),
                        shared.count * sizeof(std::uint16_t));
        }
        Rows rows{target.rows.data(), shared.count};
        const bool to_move = frame < to_go;
        rows.add(turn + kTurnActor + (seats - frame) % seats);
        rows.add(turn + kTurnStarter + (starter + 2 * seats - actor - frame) % seats);
        rows.add(turn + kTurnSeats + seats - kMinPlayers);
        if (to_move) rows.add(turn + kTurnToMove);
        if (board.endgame) {
            rows.add(turn + (to_move ? kTurnFinalToMove : kTurnFinalMoved));
            rows.add(turn + kTurnFinal);
        }
        if (board.cleanup) rows.add(turn + kTurnCleanup);

        const std::uint32_t viewer = (actor + frame) % seats;
        for (std::uint32_t offset = 0; offset < seats; ++offset) {
            offset_rows(per_seat[(viewer + offset) % seats], offset, layout, rows);
        }
        target.count = rows.count;
    }
}

void actor_facts(const NnueBoard& board, const Catalog& catalog, const NnueRowLayout& layout,
                 ActorFacts& out) {
    auto* first = out.slots.data();
    FactSlots shared{first, 0};
    shared_rows(board, layout, shared);
    const auto take = [&](const std::size_t size, const std::uint32_t base) {
        FactSlots slots{first, base};
        first += size;
        return slots;
    };
    first += ActorFacts::shared;
    auto counts = take(ActorFacts::counts, layout.base(NnueFamily::SeatCount));
    auto power = take(kColors, layout.base(NnueFamily::BuyingPower));
    auto reserve = take(ActorFacts::reserves, layout.base(NnueFamily::Reserve));
    const auto relation = layout.base(NnueFamily::CardRelation);
    auto market_relation = take(kMarketSlotCount, relation);
    auto reserve_relation = take(kReserveSlotsPerPlayer, relation + layout.seat_offsets() * kCardRelationStride);
    auto noble_relation = take(kMaxVisibleNobles, layout.base(NnueFamily::NobleRelation));
    emit_seat(board, board.players[board.actor], catalog, counts, power, reserve,
              market_relation, reserve_relation, noble_relation);
}

std::uint16_t nnue_market_relation_row(const NnueRowLayout& layout, const std::uint32_t offset,
                                       const std::uint16_t card, const std::uint32_t deficit) {
    return static_cast<std::uint16_t>(layout.base(NnueFamily::CardRelation) + offset * kCardRelationStride
                                      + card * kNnueDeficitRows + std::min(deficit, kNnueDeficitRows - 1));
}

std::uint16_t nnue_noble_relation_row(const NnueRowLayout& layout, const std::uint32_t offset,
                                      const std::uint16_t noble, const std::uint32_t deficit) {
    return static_cast<std::uint16_t>(layout.base(NnueFamily::NobleRelation) + offset * kNobleRelationStride
                                      + noble * kNnueDeficitRows + std::min(deficit, kNnueDeficitRows - 1));
}

}  // namespace nnue_internal

void extract_nnue_rows(
    const PlayerView& view, const Catalog& catalog, const NnueRowLayout& layout, NnueFrames& out) {
    const nnue_internal::NnueBoard board = nnue_internal::nnue_board(view, catalog, layout);
    nnue_internal::nnue_frames(board, catalog, layout, board.seats, out);
}

}  // namespace cppsml
