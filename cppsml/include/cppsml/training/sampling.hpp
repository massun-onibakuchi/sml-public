#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace cppsml {

// sml-cache-sampling-v1: one 0/1 byte per row, payload order kept. Inputs borrowed.
void select_retained_rows(
    std::uint64_t seed,
    std::optional<std::uint64_t> group_quota,
    std::optional<std::uint64_t> row_budget,
    const std::uint64_t* start_coordinate,
    const std::uint8_t* orientation,
    const std::uint32_t* decision_ordinal,
    std::size_t row_count,
    std::uint8_t* retain);

// sml-group-split-v2: code (0 train, 1 validation, 2 test) from SHA-256 of `prefix +
// decimal(coordinate) + suffix` as big-endian integer mod `train + validation + test`, placed
// by cumulative weights.
void assign_split_groups(
    std::string_view prefix,
    std::string_view suffix,
    std::uint32_t train_weight,
    std::uint32_t validation_weight,
    std::uint32_t test_weight,
    const std::uint64_t* start_coordinate,
    std::size_t count,
    std::uint8_t* codes);

// Fisher-Yates shuffle of `[0, row_count)` drawing `derive64(sample_order_seed,
// "training-row-order", [epoch, position])`.
void training_permutation(
    std::uint64_t sample_order_seed,
    std::uint64_t epoch_index,
    std::uint64_t* rows,
    std::size_t row_count);

}  // namespace cppsml
