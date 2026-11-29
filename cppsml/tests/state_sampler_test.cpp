#include "cppsml/episode/state_sampler.hpp"
#include "splendor/catalog.hpp"
#include "splendor/detail/episode.hpp"
#include "cppsml/episode/start.hpp"
#include "cppsml/common/game.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <vector>

namespace {

splendor::Catalog standard_catalog() {
    return splendor::Catalog::load(
        CPPSML_CATALOG);
}

cppsml::StateSamplerConfig mixed_config() {
    cppsml::StateSamplerConfig config;
    config.behaviors = {
        {cppsml::PointRushConfig{}, 2},
        {cppsml::UniformRandomPolicy{}, 1},
    };
    config.strata = {
        {0, 4, 1, 31, 1},
        {5, 14, 32, 65535, 1},
        {15, 22, 1, 65535, 1},
    };
    config.max_uniform_mix = 0.3;
    config.min_rollout_plies = 2;
    config.max_start_ply = 80;
    return config;
}

}  // namespace

TEST(StateSamplerTest, EmitsStratifiedLegalStatesIndependentOfWorkerCount) {
    const splendor::Catalog catalog = standard_catalog();
    constexpr std::uint32_t max_game_plies = 160;
    const cppsml::StateSamplerConfig config = mixed_config();
    const std::vector<cppsml::EpisodeStart> starts =
        cppsml::internal::initial_setup_starts(catalog, max_game_plies, 41, 0, 96);

    const cppsml::SampledStates serial = cppsml::sample_reachable_states(
        catalog, max_game_plies, 41, config, starts, 0, 1);
    const cppsml::SampledStates parallel = cppsml::sample_reachable_states(
        catalog, max_game_plies, 41, config, starts, 0, 5);

    ASSERT_FALSE(serial.states.empty());
    ASSERT_EQ(serial.states.size(), parallel.states.size());
    EXPECT_EQ(serial.stratum_attempts, parallel.stratum_attempts);
    std::uint64_t attempts = 0;
    for (const std::uint64_t count : serial.stratum_attempts) attempts += count;
    EXPECT_EQ(attempts, starts.size());

    std::vector<std::uint64_t> emitted(config.strata.size(), 0);
    for (std::size_t index = 0; index < serial.states.size(); ++index) {
        const cppsml::SampledState& row = serial.states[index];
        const cppsml::SampledState& other = parallel.states[index];
        EXPECT_EQ(row.trajectory, other.trajectory);
        EXPECT_EQ(row.state, other.state);
        if (index > 0) EXPECT_GT(row.trajectory, serial.states[index - 1].trajectory);
        EXPECT_EQ(row.start_coordinate, starts[row.trajectory].coordinate);

        ASSERT_TRUE(splendor::validate_state(row.state, max_game_plies, catalog));
        EXPECT_EQ(
            splendor::decision_choices(
                splendor::Decision{row.state, splendor::DecisionPhase::Main}, max_game_plies,
                catalog).size(),
            row.candidate_count);
        EXPECT_GE(row.rollout_plies, config.min_rollout_plies);
        EXPECT_EQ(row.state.game_ply, row.rollout_plies);
        EXPECT_LE(row.state.game_ply, config.max_start_ply);
        const cppsml::SamplerStratum& stratum = config.strata[row.stratum];
        const std::uint16_t leader = std::max(
            row.state.players[0].prestige, row.state.players[1].prestige);
        EXPECT_GE(leader, stratum.min_leader_prestige);
        EXPECT_LE(leader, stratum.max_leader_prestige);
        EXPECT_GE(row.candidate_count, stratum.min_candidate_count);
        EXPECT_LE(row.candidate_count, stratum.max_candidate_count);
        ++emitted[row.stratum];
    }
    for (std::size_t stratum = 0; stratum < emitted.size(); ++stratum) {
        EXPECT_LE(emitted[stratum], serial.stratum_attempts[stratum]);
    }
}
