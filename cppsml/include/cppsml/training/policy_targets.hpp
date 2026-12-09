#pragma once

#include <cstddef>
#include <cstdint>

// Policy targets from stored self-play search stats over ragged rows: row `i` spans
// `offsets[i]..offsets[i + 1]`, `offsets[0] == 0`, rows nonempty. Inputs borrowed; outputs
// caller-owned.
namespace cppsml {

// 0/1 byte per row: effective counts fall back to raw visits under PUCT clean support.
void clean_support_fallback(
    const std::uint64_t* root_visit_totals,
    const std::uint64_t* noise_visit_totals,
    std::size_t row_count,
    std::uint8_t* fallback);

// sml-noise-cleaned-policy-target-v1: rows with noise-attributed visits use normalized
// effective counts; others their stored target.
void noise_cleaned_policy_targets(
    const float* stored,
    const std::uint64_t* offsets,
    std::size_t row_count,
    const std::uint64_t* visit_counts,
    const std::uint64_t* noise_visit_counts,
    float* targets);

// sml-reference-softened-policy-target-v1: each `eligible` row (0/1 byte) mixes effective
// counts with uniform by the smallest `eta` lifting entropy to `min(entropy_ratio *
// reference_entropy[row], log(candidates))`; others keep stored. `mix` gets `eta` or NaN.
// Float64 follows NumPy summation order to the final float32 cast.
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

// `rewrite` rows: `0.9 pi_bar + 0.1 N / sum N`, `pi_bar` the regularised policy over shrunk values
// anchored at `prior` and the actor `value`; other rows copy `stored`. Float64 until the final
// store. Instantiated for uint16 (store) or uint64 (source) visits and float or double values,
// priors and actor values, so no caller converts a column.
template <typename Visit, typename Value, typename Prior, typename RootValue>
void regularised_policy_targets(
    const std::int64_t* offsets, std::size_t rows, const Visit* visits, const Value* q,
    const Prior* prior, const RootValue* value, const std::uint8_t* rewrite, const float* stored,
    float* targets);

// Per-decision KL(target || prior) in nats (float64 accumulation, prior floored at 1e-12).
template <typename Target, typename Prior>
void policy_surprise_kl(
    const std::int64_t* offsets, std::size_t rows,
    const Target* target, const Prior* prior, double* surprise);

// Same-seat TD_seat(lambda) and multi-horizon future searched win-share targets in [0, 1].
// Native 2-4p symmetric: tracks each (game, seat) trajectory independently in store order.
// `root` is searched win - loss in [-1, 1] (NaN if unsearched); `score` is terminal win share
// in [0, 1]. Unresolved MAIN rows (phase == 0 && !resolved) form each seat's decision chain:
// - `td_out[i]`: G_t = (1 - lambda) * r_{t+1} + lambda * G_{t+1} with G_last = score (non-MAIN
//   and resolved rows inherit the next same-seat MAIN G or `score`).
// - `future_out[i * horizon_count + h]`: r_{t + horizons[h]} clamped to `score` past game end on
//   unresolved MAIN rows; NaN on non-MAIN or resolved rows.
void trajectory_value_targets(
    const std::int64_t* game,
    const std::uint8_t* seat,
    const std::uint8_t* phase,
    const std::uint8_t* resolved,
    const float* score,
    const float* root,
    std::size_t rows,
    double td_lambda,
    const std::uint32_t* horizons,
    std::size_t horizon_count,
    float* td_out,
    float* future_out);

// Per-seat PPO lambda-returns on the own-turn clock (`width` columns per row, e.g. 1 scalar or 3
// WDL). Rows must be grouped by `(game, seat)` with non-decreasing `turn` within each trajectory:
//   G_last = terminal
//   G_i    = (1 - lam[i + 1]^Delta) * estimates[i + 1] + lam[i + 1]^Delta * G_{i + 1}
// where `Delta = turn[i + 1] - turn[i]` (`0^0 = 1`).
void ppo_lambda_returns(
    const std::int64_t* game,
    const std::int64_t* seat,
    const std::int64_t* turn,
    const double* estimates,
    const double* terminal,
    const double* lam,
    std::size_t rows,
    std::size_t width,
    double* out);

}  // namespace cppsml
