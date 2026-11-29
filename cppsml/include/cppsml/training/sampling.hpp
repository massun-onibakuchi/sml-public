#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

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

// One epoch's training row order of `[0, row_count)`, written into `rows`: a Fisher-Yates
// shuffle drawing `derive64(sample_order_seed, "training-row-order", [epoch, position])`.
void training_permutation(
    std::uint64_t sample_order_seed,
    std::uint64_t epoch_index,
    std::uint64_t* rows,
    std::size_t row_count);

}  // namespace cppsml
