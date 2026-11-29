#include "splendor/seed.hpp"
#include "cppsml/episode/supervised.hpp"
#include "splendor/catalog.hpp"
#include "splendor/state.hpp"
#include "splendor/turn.hpp"
#include "cppsml/common/game.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

// Every gem is held, all three reserves are full and nothing is affordable, so the
// actor's only move is the forced pass, its only cleanup is empty, and the pass
// reaches the cap: the episode ends without a single discretionary decision.
TEST(SupervisedTest, AnEpisodeOfForcedDecisionsEndsWithNoRecord) {
    const auto catalog = splendor::Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 1;
    splendor::State state = splendor::initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 5);
    splendor::PlayerState& actor = state.players[state.current_player];
    actor.tokens = {4, 4, 2, 0, 0, 0};
    state.players[1 - state.current_player].tokens = {0, 0, 2, 4, 4, 0};
    state.bank_tokens = {0, 0, 0, 0, 0, 5};
    const auto affordable = [&](const std::uint16_t id) {
        const splendor::Card& card = catalog.card(id);
        for (std::size_t color = 0; color < splendor::kGemColorCount; ++color) {
            if (card.cost[color] > actor.tokens[color]) return false;
        }
        return true;
    };
    const auto take_unaffordable = [&](const std::uint8_t tier) {
        const auto found = std::find_if(
            state.unknown_card_ids.begin(), state.unknown_card_ids.end(), [&](const std::uint16_t id) {
                return (tier == 0 || catalog.card(id).tier == tier) && !affordable(id);
            });
        EXPECT_NE(found, state.unknown_card_ids.end());
        const std::uint16_t id = *found;
        state.unknown_card_ids.erase(*found);
        return id;
    };
    for (auto& slot : state.market_card_ids) {
        if (!slot || !affordable(*slot)) continue;
        const std::uint16_t swapped = *slot;
        slot = take_unaffordable(catalog.card(swapped).tier);
        state.unknown_card_ids.insert(swapped);
    }
    for (auto& reserved : actor.reserves) {
        const std::uint16_t id = take_unaffordable(0);
        reserved = splendor::Reserve{catalog.card(id).tier, id, false};
    }
    ASSERT_TRUE(splendor::validate_state(state, max_game_plies, catalog));
    const splendor::Decision main{state, splendor::DecisionPhase::Main};
    ASSERT_EQ(splendor::decision_choices(main, max_game_plies, catalog).size(), 1U);

    cppsml::TeacherConfig teacher;
    teacher.max_depth_plies = 2;
    const cppsml::SupervisedBatch batch = cppsml::generate_supervised_from_starts(
        catalog, max_game_plies, 17, {{{{teacher, 0}, {teacher, 0}}, 1}}, {{3, state}}, 0);

    ASSERT_EQ(batch.episodes.size(), 2U);
    EXPECT_TRUE(batch.decisions.empty());
    for (const cppsml::SupervisedEpisodeRecord& episode : batch.episodes) {
        EXPECT_EQ(episode.decision_count, 0U);
        EXPECT_EQ(episode.terminal.reason, splendor::TerminalReason::MaxGamePlies);
    }
}

TEST(SupervisedTest, GeneratesPairedEpisodesAndAlignedDecisions) {
    const auto catalog = splendor::Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 2;
    cppsml::TeacherConfig teacher;
    teacher.max_depth_plies = 2;
    const cppsml::SupervisedBatch batch = cppsml::generate_supervised_initial_setup(
        catalog,
        max_game_plies,
        991,
        {{{{teacher, 4}, {teacher, 9}}, 1}},
        {0, 1});

    ASSERT_EQ(batch.episodes.size(), 2);
    ASSERT_EQ(batch.decisions.size(), 4);
    const std::array<std::uint64_t, 1> setup_coordinates{0};
    for (std::size_t orientation = 0; orientation < 2; ++orientation) {
        const cppsml::SupervisedEpisodeRecord& episode = batch.episodes[orientation];
        EXPECT_EQ(episode.group_id, 0);
        EXPECT_EQ(episode.orientation, orientation);
        EXPECT_EQ(
            episode.start_coordinate,
            splendor::derive64(991, "setup", setup_coordinates));
        const std::array<std::uint64_t, 3> episode_coordinates{
            episode.start_coordinate, 0, orientation};
        EXPECT_EQ(
            episode.episode_seed,
            splendor::derive64(991, "episode", episode_coordinates));
        EXPECT_EQ(episode.decision_count, 2);
        EXPECT_EQ(episode.terminal.reason, splendor::TerminalReason::MaxGamePlies);
        EXPECT_EQ(episode.seat_teacher_indices[0], (orientation == 0 ? 4 : 9));
        EXPECT_EQ(episode.seat_teacher_indices[1], (orientation == 0 ? 9 : 4));
    }
    for (std::size_t index = 0; index < batch.decisions.size(); ++index) {
        const cppsml::DecisionRecord& decision = batch.decisions[index];
        EXPECT_EQ(decision.group_id, 0);
        EXPECT_EQ(decision.orientation, index / 2);
        EXPECT_EQ(decision.decision_ordinal, index % 2);
        EXPECT_EQ(decision.candidate_count, decision.policy_target.size());
        EXPECT_FALSE(decision.selected_action_key.empty());
    }
}

TEST(SupervisedTest, GroupWindowsPartitionOneWholePlan) {
    const auto catalog = splendor::Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 2;
    cppsml::TeacherConfig first;
    first.max_depth_plies = 2;
    cppsml::TeacherConfig second;
    second.max_depth_plies = 3;
    const std::vector<cppsml::SupervisedMatchup> matchups{
        {{{first, 0}, {second, 1}}, 3},
        {{{second, 1}, {first, 0}}, 2},
    };
    const auto whole = cppsml::generate_supervised_initial_setup(
        catalog, max_game_plies, 4242, matchups, {0, 5});

    cppsml::SupervisedBatch joined;
    for (const cppsml::GroupWindow window :
         {cppsml::GroupWindow{0, 2}, cppsml::GroupWindow{2, 1},
          cppsml::GroupWindow{3, 2}}) {
        auto part = cppsml::generate_supervised_initial_setup(
            catalog, max_game_plies, 4242, matchups, window);
        joined.episodes.insert(
            joined.episodes.end(), part.episodes.begin(), part.episodes.end());
        joined.decisions.insert(
            joined.decisions.end(), part.decisions.begin(), part.decisions.end());
    }

    ASSERT_EQ(joined.episodes.size(), whole.episodes.size());
    ASSERT_EQ(joined.decisions.size(), whole.decisions.size());
    for (std::size_t row = 0; row < whole.episodes.size(); ++row) {
        const auto& expected = whole.episodes[row];
        const auto& actual = joined.episodes[row];
        EXPECT_EQ(actual.group_id, expected.group_id);
        EXPECT_EQ(actual.orientation, expected.orientation);
        EXPECT_EQ(actual.start_coordinate, expected.start_coordinate);
        EXPECT_EQ(actual.episode_seed, expected.episode_seed);
        EXPECT_EQ(actual.decision_count, expected.decision_count);
        EXPECT_EQ(actual.seat_teacher_indices, expected.seat_teacher_indices);
    }
    for (std::size_t row = 0; row < whole.decisions.size(); ++row) {
        const auto& expected = whole.decisions[row];
        const auto& actual = joined.decisions[row];
        EXPECT_EQ(actual.group_id, expected.group_id);
        EXPECT_EQ(actual.orientation, expected.orientation);
        EXPECT_EQ(actual.decision_ordinal, expected.decision_ordinal);
        EXPECT_EQ(actual.candidate_count, expected.candidate_count);
        EXPECT_EQ(actual.selected_action_key, expected.selected_action_key);
        EXPECT_EQ(actual.policy_target, expected.policy_target);
    }
}
