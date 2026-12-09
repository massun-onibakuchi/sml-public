#pragma once

#include "cppsml/common/start.hpp"
#include "cppsml/episode/state_sampler.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cppsml::arrow {

void* import_start_states_arrow(
    void* state_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies);

// Replays sml-fork-source-v1; returns, in row order, the MAIN state at every marked decision
// with its first choice (null: recorded state), coordinates from zero. Replayed observations
// must match recorded ones.
void* fork_starts_arrow(
    void* source_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies);

// Only self-play accepts fork starts.
enum class ForkStarts { Reject, Accept };

std::vector<EpisodeStart> decode_selected_start_states(
    void* state_stream,
    std::span<const std::uint64_t> group_coordinates,
    ForkStarts forks = ForkStarts::Reject);

// No first choices; start_coordinate = emission index.
struct SampledStatesArrow {
    void* states{};
    void* provenance{};
    std::vector<std::uint64_t> stratum_attempts;
};

ValidationResult validate_sampling(
    std::uint32_t max_game_plies,
    const std::vector<RulePolicy>& behaviors,
    const std::vector<std::uint32_t>& behavior_weights,
    const std::vector<SamplerStratum>& strata,
    double max_uniform_mix,
    std::uint32_t min_rollout_plies,
    std::uint32_t max_start_ply);

// Non-null `selected_state_stream`: group-start selection over `state_count` states.
SampledStatesArrow sample_states_arrow(
    const std::string& catalog_path,
    std::uint32_t max_game_plies,
    std::uint64_t sampling_root,
    std::uint64_t trajectory_count,
    const std::vector<RulePolicy>& behaviors,
    const std::vector<std::uint32_t>& behavior_weights,
    const std::vector<SamplerStratum>& strata,
    double max_uniform_mix,
    std::uint32_t min_rollout_plies,
    std::uint32_t max_start_ply,
    void* selected_state_stream,
    std::uint64_t state_count,
    std::uint16_t parallel_workers);

}  // namespace cppsml::arrow
