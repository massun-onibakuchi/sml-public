#pragma once

#include "cppsml/episode/start.hpp"
#include "cppsml/episode/state_sampler.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

// sml-start-states-v2 Arrow streams and the state sampler's Arrow surfaces.
namespace cppsml::arrow {

void* import_start_states_arrow(
    void* state_stream,
    const std::string& catalog_path,
    std::uint32_t max_game_plies);

// Every row of a nonempty sml-start-states-v2 stream, in stream order. Callers
// validate the states they use.
std::vector<EpisodeStart> decode_start_states(void* state_stream);

// `starts` as an sml-start-states-v2 stream, in the given order.
void* encode_start_states(const std::vector<EpisodeStart>& starts);

std::vector<EpisodeStart> decode_selected_start_states(
    void* state_stream,
    std::span<const std::uint64_t> group_coordinates);

// Sampled states as an sml-start-states-v2 stream whose start_coordinate is the
// emission index, a provenance stream aligned to that index (the native sampled-provenance
// schema), and every stratum's attempts.
struct SampledStatesArrow {
    void* states{};
    void* provenance{};
    std::vector<std::uint64_t> stratum_attempts;
};

// `validate_state_sampler_config` of the configuration `sample_states_arrow` would build
// from these arguments.
ValidationResult validate_sampling(
    std::uint32_t max_game_plies,
    const std::vector<RulePolicy>& behaviors,
    const std::vector<std::uint32_t>& behavior_weights,
    const std::vector<SamplerStratum>& strata,
    double max_uniform_mix,
    std::uint32_t min_rollout_plies,
    std::uint32_t max_start_ply);

// Trajectories [0, trajectory_count) start from
// initial setups, or with a non-null `selected_state_stream` from the group-start
// selection over `state_count` supplied states.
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
