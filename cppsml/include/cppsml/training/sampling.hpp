#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

// Training row selection and order over borrowed identity columns; no Python objects.
namespace cppsml {

// sml-cache-sampling-v1 over aligned identity columns. Writes one 0/1 byte per row,
// retaining payload order. Inputs are borrowed for the call.
void select_retained_rows(
    std::uint64_t seed,
    std::optional<std::uint64_t> group_quota,
    std::optional<std::uint64_t> row_budget,
    const std::uint64_t* start_coordinate,
    const std::uint8_t* orientation,
    const std::uint32_t* decision_ordinal,
    std::size_t row_count,
    std::uint8_t* retain);

// sml-group-split-v2 over start coordinates: the code (0 train, 1 validation, 2 test) of
// each coordinate's SHA-256 address `prefix + decimal(coordinate) + suffix`, the address's
// canonical bytes around its quoted coordinate, read as a big-endian integer modulo
// `train + validation + test` (positive) and placed by the cumulative weights.
void assign_split_groups(
    std::string_view prefix,
    std::string_view suffix,
    std::uint32_t train_weight,
    std::uint32_t validation_weight,
    std::uint32_t test_weight,
    const std::uint64_t* start_coordinate,
    std::size_t count,
    std::uint8_t* codes);

// One epoch's training row order of `[0, row_count)`, written into `rows`: a Fisher-Yates
// shuffle drawing `derive64(sample_order_seed, "training-row-order", [epoch, position])`.
void training_permutation(
    std::uint64_t sample_order_seed,
    std::uint64_t epoch_index,
    std::uint64_t* rows,
    std::size_t row_count);

}  // namespace cppsml
