#pragma once

#include "tree_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

// With an `eligible` mask, other choices are absent: no visits, prior or target mass.
namespace cppsml::internal {

std::vector<double> policy_distribution(std::vector<double> values);

std::uint64_t total_visits(const InfoEntry& entry);

void completed_q(
    const InfoEntry& entry, std::vector<double>& q, const std::vector<bool>* eligible = nullptr);

// Must not allocate once scratch has grown (runs at every non-root Gumbel selection).
void improved_policy(
    const InfoEntry& entry,
    double improvement_scale,
    std::vector<double>& policy,
    const std::vector<bool>* eligible = nullptr);

// Requires every eligible choice visited; ineligible = -inf.
std::vector<double> visited_q(const InfoEntry& entry, const std::vector<bool>* eligible = nullptr);

// `softmax((50 + max_a N[a]) * Q)`.
std::vector<double> cleanup_target(
    const InfoEntry& entry, const std::vector<bool>* eligible = nullptr);

std::size_t greatest_index(const std::vector<double>& values);

// Lowest-index max of `pi_improved[a] - N[a] / (1 + N_total)`.
std::size_t select_non_root_gumbel(
    const InfoEntry& entry, double improvement_scale, std::vector<double>& scratch);

// Lowest-index max PUCT score. In-flight simulations count as visits at the current estimate
// (virtual visits, no virtual-loss pessimism).
std::size_t select_puct(
    const InfoEntry& entry,
    const PuctSearchConfig& config,
    const std::vector<double>* root_priors,
    const std::vector<bool>* eligible = nullptr);

inline constexpr double kModelPolicyPriorWeight = 1.0;

// Draws from `(N(a) + w * P(a)) / (N + w)`, `w = kModelPolicyPriorWeight`, `N` model statistics
// (none if `model` null). `weights` is scratch.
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
