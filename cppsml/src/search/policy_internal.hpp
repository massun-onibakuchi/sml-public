#pragma once

#include "tree_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

// Selection, improvement and target arithmetic over one information entry's statistics.
// Where an `eligible` mask is given (a root excluding proven-losing choices), every other
// choice is treated as absent: it holds no visit, no prior mass and no target mass.
namespace cppsml::internal {

// `result` may be `logits` itself: the checks and maximum read every input before any
// output is written, and each output overwrites only the input it was computed from.
void softmax(const std::vector<float>& logits, std::vector<double>& result);
void softmax(const std::vector<float>& logits, std::vector<double>& result, double temperature);
void softmax(const std::vector<double>& logits, std::vector<double>& result);

std::vector<double> policy_distribution(std::vector<double> values);

std::uint64_t total_visits(const InfoEntry& entry);

// Completed Q of every choice into `q`, reusing its capacity.
void completed_q(
    const InfoEntry& entry, std::vector<double>& q, const std::vector<bool>* eligible = nullptr);

// `pi_improved` into `policy`, reusing its capacity. It runs at every non-root Gumbel
// selection, so it must not allocate once the worker's scratch has grown.
void improved_policy(
    const InfoEntry& entry,
    double improvement_scale,
    std::vector<double>& policy,
    const std::vector<bool>* eligible = nullptr);

// Mean action values of an entry whose every eligible choice has a visit, as a CLEANUP
// root has after its forced visits; an ineligible choice's is minus infinity.
std::vector<double> visited_q(const InfoEntry& entry, const std::vector<bool>* eligible = nullptr);

// The completed-Q improvement of a uniform prior: `softmax((50 + max_a N[a]) * Q)`.
std::vector<double> cleanup_target(
    const InfoEntry& entry, const std::vector<bool>* eligible = nullptr);

std::size_t greatest_index(const std::vector<double>& values);

// The lowest-index maximum of `pi_improved[a] - N[a] / (1 + N_total)`; `scratch` holds
// the improved policy.
std::size_t select_non_root_gumbel(
    const InfoEntry& entry, double improvement_scale, std::vector<double>& scratch);

// The lowest-index maximum PUCT score under `root_priors`, or the entry's own priors. An
// edge's in-flight simulations count as visits at its current estimate (virtual visits):
// they lower its exploration term so a leaf batch's simulations spread, without the
// pessimism a virtual loss adds; with none in flight the score reads the real statistics.
std::size_t select_puct(
    const InfoEntry& entry,
    const PuctSearchConfig& config,
    const std::vector<double>* root_priors,
    const std::vector<bool>* eligible = nullptr);

// Pseudo-visits of the prior in a hidden-sensitive entry's sampling policy.
inline constexpr double kModelPolicyPriorWeight = 1.0;

// A choice of a hidden-sensitive entry for a root simulation: drawn by `draw`, a uniform
// word, from `(N(a) + kModelPolicyPriorWeight * P(a)) / (N + kModelPolicyPriorWeight)`, with
// `N` the model statistics (none when `model` is null) and `P` the actor's prior.
// `weights` is scratch.
std::size_t sample_model_policy(
    const InfoEntry& priors,
    const InfoEntry* model,
    std::uint64_t draw,
    std::vector<double>& weights);

std::vector<double> noisy_root_priors(
    const InfoEntry& root, const PuctSearchConfig& config, std::uint64_t decision_seed);

std::vector<std::uint64_t> effective_puct_counts(
    const InfoEntry& root, const std::vector<std::uint64_t>& noise_counts);

std::vector<double> normalized_counts(const std::vector<std::uint64_t>& counts);

std::vector<double> tempered_counts(const std::vector<std::uint64_t>& counts, double temperature);

std::vector<double> halving_scores(
    const InfoEntry& root,
    const std::vector<double>& z,
    double improvement_scale,
    const std::vector<bool>* eligible = nullptr);

}  // namespace cppsml::internal
