#pragma once

#include <cstddef>
#include <cstdint>

// Training policy targets from stored self-play search statistics, over ragged candidate
// columns: row `i` spans `offsets[i]..offsets[i + 1]` with `offsets[0] == 0` and every row
// nonempty. Inputs are borrowed for the call and outputs are caller-owned; no Python objects.
// From the integer counts to the final float32 cast everything is float64, with NumPy's
// summation order, so results equal the reference NumPy formulation wherever both use the
// same `log`.
namespace cppsml {

// One 0/1 byte per row: whether the row's effective counts fall back to its raw visits
// under PUCT clean support.
void clean_support_fallback(
    const std::uint64_t* root_visit_totals,
    const std::uint64_t* noise_visit_totals,
    std::size_t row_count,
    std::uint8_t* fallback);

// sml-noise-cleaned-policy-target-v1: a row with noise-attributed visits trains on its
// normalized effective counts, every other row on its stored target.
void noise_cleaned_policy_targets(
    const float* stored,
    const std::uint64_t* offsets,
    std::size_t row_count,
    const std::uint64_t* visit_counts,
    const std::uint64_t* noise_visit_counts,
    float* targets);

// sml-reference-softened-policy-target-v1: each `eligible` row (one 0/1 byte per row, at
// least two candidates, some visit) trains on its effective counts mixed with the uniform
// law by the smallest `eta` lifting its entropy to
// `min(entropy_ratio * reference_entropy[row], log(candidates))`; every other row keeps its
// stored target. `mix` receives each row's `eta`, NaN where the row keeps its target.
void reference_softened_policy_targets(
    const float* stored,
    const std::uint64_t* offsets,
    std::size_t row_count,
    const std::uint64_t* visit_counts,
    const std::uint64_t* noise_visit_counts,
    const std::uint8_t* eligible,
    const double* reference_entropy,
    double entropy_ratio,
    float* targets,
    double* mix);

}  // namespace cppsml
