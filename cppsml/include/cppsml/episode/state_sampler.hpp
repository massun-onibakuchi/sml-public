#pragma once

#include "cppsml/common/start.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace cppsml {

struct SamplerBehavior {
    RulePolicy policy;
    std::uint32_t weight{};
};

// Inclusive bounds on leader prestige and MAIN choice count.
struct SamplerStratum {
    std::uint16_t min_leader_prestige{};
    std::uint16_t max_leader_prestige{};
    std::uint16_t min_candidate_count{};
    std::uint16_t max_candidate_count{};
    std::uint32_t weight{};
};

struct StateSamplerConfig {
    std::vector<SamplerBehavior> behaviors;
    std::vector<SamplerStratum> strata;
    // Per-seat uniform-choice probability, drawn from [0, max_uniform_mix].
    double max_uniform_mix{};
    // Eligible only after this many plies and while game_ply <= max_start_ply < max_game_plies.
    std::uint32_t min_rollout_plies{};
    std::uint32_t max_start_ply{};
};

struct SampledState {
    std::uint64_t trajectory{};
    std::uint64_t start_coordinate{};
    std::uint32_t stratum{};
    std::array<std::uint32_t, kPlayerCount> seat_behaviors{};
    std::array<double, kPlayerCount> seat_uniform_mix{};
    std::uint32_t rollout_plies{};
    std::uint16_t candidate_count{};
    State state;
};

struct SampledStates {
    // Ascending trajectory order; at most one per trajectory.
    std::vector<SampledState> states;
    std::vector<std::uint64_t> stratum_attempts;
};

ValidationResult validate_state_sampler_config(
    const StateSamplerConfig& config, std::uint32_t max_game_plies);

// Trajectory `window_begin + i` rolls out from `window_starts[i]` and emits one uniform
// eligible turn start of its drawn stratum, if any.
SampledStates sample_reachable_states(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t sampling_root,
    const StateSamplerConfig& config,
    const std::vector<EpisodeStart>& window_starts,
    std::uint64_t window_begin,
    std::uint16_t parallel_workers);

}  // namespace cppsml
