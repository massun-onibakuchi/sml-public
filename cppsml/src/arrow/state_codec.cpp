#include "state_internal.hpp"

#include "schema_internal.hpp"

#include <array>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace cppsml::arrow_internal {
namespace {

std::pair<std::int64_t, std::int64_t> list_bounds(
    const ArrowArrayView* list,
    const std::int64_t row) {
    const std::int64_t logical = list->offset + row;
    return {
        ArrowArrayViewListChildOffset(list, logical),
        ArrowArrayViewListChildOffset(list, logical + 1),
    };
}

void require_list_size(
    const ArrowArrayView* list,
    const std::int64_t row,
    const std::int64_t expected,
    const char* field) {
    const auto [begin, end] = list_bounds(list, row);
    if (begin < 0 || end - begin != expected) {
        throw std::invalid_argument(std::string(field) + " has an invalid element count");
    }
}

template <typename T, std::size_t N>
void read_unsigned_list(
    const ArrowArrayView* list,
    const std::int64_t row,
    std::array<T, N>& output,
    const char* field) {
    require_list_size(list, row, N, field);
    const auto [begin, end] = list_bounds(list, row);
    const ArrowArrayView* values = list->children[0];
    for (std::int64_t index = begin; index < end; ++index) {
        output[static_cast<std::size_t>(index - begin)] = static_cast<T>(
            ArrowArrayViewGetUIntUnsafe(values, index));
    }
}

template <typename T, typename Element, std::size_t Extent>
void read_optional_unsigned_list(
    const ArrowArrayView* list,
    const std::int64_t row,
    const std::span<Element, Extent> output,
    const char* field) {
    require_list_size(list, row, output.size(), field);
    const auto [begin, end] = list_bounds(list, row);
    const ArrowArrayView* values = list->children[0];
    for (std::int64_t index = begin; index < end; ++index) {
        const std::size_t target = static_cast<std::size_t>(index - begin);
        if (!ArrowArrayViewIsNull(values, index)) {
            output[target] = static_cast<T>(ArrowArrayViewGetUIntUnsafe(values, index));
        }
    }
}

std::optional<Reserve> decode_reserve(const ArrowArrayView* reserves, const std::int64_t index) {
    if (ArrowArrayViewIsNull(reserves, index)) return std::nullopt;
    Reserve reserve;
    reserve.tier = static_cast<std::uint8_t>(
        ArrowArrayViewGetUIntUnsafe(reserves->children[0], index));
    if (!ArrowArrayViewIsNull(reserves->children[1], index)) {
        reserve.card_id = static_cast<std::uint16_t>(
            ArrowArrayViewGetUIntUnsafe(reserves->children[1], index));
    }
    reserve.concealed = ArrowArrayViewGetUIntUnsafe(reserves->children[2], index) != 0;
    return reserve;
}

PlayerState decode_player(const ArrowArrayView* players, const std::int64_t row) {
    PlayerState output;
    read_unsigned_list(players->children[0], row, output.tokens, "player.tokens");
    read_unsigned_list(players->children[1], row, output.bonuses, "player.bonuses");
    output.prestige = static_cast<std::uint16_t>(
        ArrowArrayViewGetUIntUnsafe(players->children[2], row));
    output.purchased_cards = static_cast<std::uint8_t>(
        ArrowArrayViewGetUIntUnsafe(players->children[3], row));
    output.noble_count = static_cast<std::uint8_t>(
        ArrowArrayViewGetUIntUnsafe(players->children[4], row));
    const ArrowArrayView* reserve_list = players->children[5];
    require_list_size(reserve_list, row, kReserveSlotsPerPlayer, "player.reserves");
    const auto [begin, end] = list_bounds(reserve_list, row);
    for (std::int64_t index = begin; index < end; ++index) {
        output.reserves[static_cast<std::size_t>(index - begin)] =
            decode_reserve(reserve_list->children[0], index);
    }
    return output;
}

template <typename Range>
void append_optional_unsigned_list(ArrowArray* array, const Range& values) {
    for (const auto& value : values) {
        if (value) {
            check(ArrowArrayAppendUInt(array->children[0], *value), "append optional integer");
        } else {
            check(ArrowArrayAppendNull(array->children[0], 1), "append optional null");
        }
    }
    check(ArrowArrayFinishElement(array), "finish optional integer list");
}

void append_reserves(
    ArrowArray* array,
    const std::array<ReserveSlot, kReserveSlotsPerPlayer>& reserves) {
    ArrowArray* items = array->children[0];
    for (const auto& reserve : reserves) {
        if (!reserve) {
            check(ArrowArrayAppendNull(items, 1), "append vacant reserve");
            continue;
        }
        check(ArrowArrayAppendUInt(items->children[0], reserve->tier), "append reserve tier");
        if (reserve->card_id) {
            check(ArrowArrayAppendUInt(items->children[1], *reserve->card_id), "append reserve card");
        } else {
            check(ArrowArrayAppendNull(items->children[1], 1), "append concealed reserve card");
        }
        check(ArrowArrayAppendUInt(items->children[2], reserve->concealed ? 1 : 0),
              "append reserve concealment");
        check(ArrowArrayFinishElement(items), "finish reserve");
    }
    check(ArrowArrayFinishElement(array), "finish reserves");
}

void append_player(ArrowArray* array, const PlayerState& player) {
    append_unsigned_list(array->children[0], player.tokens);
    append_unsigned_list(array->children[1], player.bonuses);
    check(ArrowArrayAppendUInt(array->children[2], player.prestige), "append prestige");
    check(ArrowArrayAppendUInt(array->children[3], player.purchased_cards), "append cards");
    check(ArrowArrayAppendUInt(array->children[4], player.noble_count), "append nobles");
    append_reserves(array->children[5], player.reserves);
    check(ArrowArrayFinishElement(array), "finish player");
}

}  // namespace

State decode_state(const ArrowArrayView* state, const std::int64_t row) {
    State output;
    output.player_count = kPlayerCount;
    output.current_player = static_cast<std::uint8_t>(
        ArrowArrayViewGetUIntUnsafe(state->children[0], row));
    output.starting_player = static_cast<std::uint8_t>(
        ArrowArrayViewGetUIntUnsafe(state->children[1], row));
    output.game_ply = static_cast<std::uint32_t>(
        ArrowArrayViewGetUIntUnsafe(state->children[2], row));
    output.endgame_triggered = ArrowArrayViewGetUIntUnsafe(state->children[3], row) != 0;
    if (!ArrowArrayViewIsNull(state->children[4], row)) {
        output.endgame_trigger_player = static_cast<std::uint8_t>(
            ArrowArrayViewGetUIntUnsafe(state->children[4], row));
    }

    const ArrowArrayView* player_list = state->children[5];
    require_list_size(player_list, row, kPlayerCount, "state.players");
    const auto [player_begin, player_end] = list_bounds(player_list, row);
    const ArrowArrayView* players = player_list->children[0];
    for (std::int64_t index = player_begin; index < player_end; ++index) {
        output.players[static_cast<std::size_t>(index - player_begin)] =
            decode_player(players, index);
    }

    read_unsigned_list(
        state->children[6], row, output.bank_tokens, "state.bank_tokens");
    read_optional_unsigned_list<std::uint16_t>(
        state->children[7], row, std::span(output.market_card_ids), "state.market_card_ids");
    const auto [unknown_begin, unknown_end] = list_bounds(state->children[8], row);
    const ArrowArrayView* unknown_values = state->children[8]->children[0];
    int previous = -1;
    for (std::int64_t index = unknown_begin; index < unknown_end; ++index) {
        const auto id = static_cast<std::uint16_t>(ArrowArrayViewGetUIntUnsafe(unknown_values, index));
        if (id <= previous || id >= kCardCount) {
            throw std::invalid_argument("unknown card ids must be in range and strictly ascending");
        }
        output.unknown_card_ids.insert(id);
        previous = id;
    }
    read_optional_unsigned_list<std::uint16_t>(
        state->children[9], row, std::span(output.noble_ids).first(kVisibleNobleCount),
        "state.noble_ids");
    return output;
}

void append_state(ArrowArray* array, const State& state) {
    if (state.player_count != kPlayerCount) throw std::invalid_argument("a recorded state has two seats");
    check(ArrowArrayAppendUInt(array->children[0], state.current_player), "append player turn");
    check(ArrowArrayAppendUInt(array->children[1], state.starting_player), "append start player");
    check(ArrowArrayAppendUInt(array->children[2], state.game_ply), "append game ply");
    check(ArrowArrayAppendUInt(array->children[3], state.endgame_triggered ? 1 : 0),
          "append endgame flag");
    if (state.endgame_trigger_player) {
        check(ArrowArrayAppendUInt(array->children[4], *state.endgame_trigger_player),
              "append endgame player");
    } else {
        check(ArrowArrayAppendNull(array->children[4], 1), "append endgame player null");
    }
    ArrowArray* players = array->children[5];
    for (const PlayerState& player : seated(state)) append_player(players->children[0], player);
    check(ArrowArrayFinishElement(players), "finish players");
    append_unsigned_list(array->children[6], state.bank_tokens);
    append_optional_unsigned_list(array->children[7], state.market_card_ids);
    append_unsigned_list(array->children[8], state.unknown_card_ids);
    append_optional_unsigned_list(
        array->children[9], std::span(state.noble_ids).first(kVisibleNobleCount));
    check(ArrowArrayFinishElement(array), "finish state");
}

}  // namespace cppsml::arrow_internal
