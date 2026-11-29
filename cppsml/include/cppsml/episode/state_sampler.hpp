#pragma once

#include "cppsml/episode/start.hpp"
#include "cppsml/rule/rule_policy.hpp"
#include <array>
#include <cstdint>
#include <vector>

namespace cppsml {

// One seat policy and its positive draw weight.
struct SamplerBehavior {
    RulePolicy policy;
    std::uint32_t weight{};
};

// Inclusive bounds on the leading seat's prestige and on the MAIN choice count of an
// emitted turn start, with a positive draw weight.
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
    // Each seat of a trajectory replaces its behavior's choice at a decision by a uniform
    // choice with probability drawn uniformly from [0, max_uniform_mix].
    double max_uniform_mix{};
    // A turn start is eligible only after this many plies of its trajectory and only
    // while game_ply <= max_start_ply < max_game_plies.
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
    // Emitted states in ascending trajectory order; at most one per trajectory.
    std::vector<SampledState> states;
    // Trajectories that targeted each stratum, emitted or not.
    std::vector<std::uint64_t> stratum_attempts;
};

// Whether `config` is valid for games capped at `max_game_plies`: the start-ply limit, a
// mixture bound in [0, 1], nonempty positively weighted valid rule behaviors and strata
// with ordered bounds and a positive candidate minimum.
ValidationResult validate_state_sampler_config(
    const StateSamplerConfig& config, std::uint32_t max_game_plies);

// Trajectory `window_begin + i` rolls out from `window_starts[i]` through staged decisions
// and episode-chance draws, then emits one uniformly chosen eligible turn start of its
// drawn stratum, if any.
SampledStates sample_reachable_states(
    const Catalog& catalog,
    std::uint32_t max_game_plies,
    std::uint64_t sampling_root,
    const StateSamplerConfig& config,
    const std::vector<EpisodeStart>& window_starts,
    std::uint64_t window_begin,
    std::uint16_t parallel_workers);

}  // namespace cppsml
