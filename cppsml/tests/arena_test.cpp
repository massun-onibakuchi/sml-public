#include "cppsml/arena/arena.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/episode/start.hpp"
#include "arena/player_internal.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

// The starts of a run of one matchup of `player_a` against `player_b`.
std::vector<cppsml::ArenaStartResult> run_one(
    const splendor::Catalog& catalog,
    const std::uint32_t max_game_plies,
    const cppsml::ArenaPlayerConfig& player_a,
    const cppsml::ArenaPlayerConfig& player_b,
    const std::uint64_t arena_root,
    const std::vector<cppsml::EpisodeStart>& starts,
    const std::uint16_t concurrent_games,
    const std::uint16_t parallel_workers) {
    return cppsml::run_arenas_from_starts(
               catalog, max_game_plies, "",
               {cppsml::ArenaMatchup{{{player_a}, {player_b}}, arena_root, starts}},
               concurrent_games, parallel_workers)
        .front();
}

}  // namespace

// Stage-wise greedy: the heaviest family, then its heaviest intent, then that intent's
// first maximum logit. The tallest single logit loses to a family or an intent whose
// members together outweigh it; ties go to the family or intent earlier in choice order;
// excluded (-inf) choices carry no mass.
TEST(ArenaTest, StageGreedyTakesTheHeaviestFamilyThenIntentThenItsBestLeaf) {
    using splendor::ActionFamily;
    using splendor::ActionNode;
    // Choice order: three payments of one card (buy intent 0), a take of one return
    // (intent 1), a take gain with two returns (intent 2), a reservation (intent 3).
    const std::vector<ActionNode> nodes{
        {ActionFamily::Buy, 0, false}, {ActionFamily::Buy, 0, false},
        {ActionFamily::Buy, 0, false}, {ActionFamily::Take, 1, false},
        {ActionFamily::Take, 2, false}, {ActionFamily::Take, 2, false},
        {ActionFamily::Reserve, 3, false}};
    // Buy 3e^1 = 8.15 outweighs take e^1.5 + 2e^0.5 = 7.78 and reserve e^2 = 7.39.
    EXPECT_EQ(cppsml::select_stage_greedy(
        std::vector<float>{1.0F, 1.0F, 1.0F, 1.5F, 0.5F, 0.5F, 2.0F}, nodes), 0U);
    // Take e^1 + 2e^0.9 = 7.64 outweighs buy 3e^0.5 = 4.95; its two-return intent
    // (4.92) outweighs the taller single-return intent (2.72).
    EXPECT_EQ(cppsml::select_stage_greedy(
        std::vector<float>{0.5F, 0.5F, 0.5F, 1.0F, 0.9F, 0.9F, 0.0F}, nodes), 4U);
    // Equal masses: buy and take tie at three leaves; buy appears first.
    EXPECT_EQ(cppsml::select_stage_greedy(std::vector<float>(7, 0.0F), nodes), 0U);
    // Excluded purchases carry no mass: the reservation alone is heaviest.
    constexpr float kExcluded = -std::numeric_limits<float>::infinity();
    EXPECT_EQ(cppsml::select_stage_greedy(
        std::vector<float>{kExcluded, kExcluded, kExcluded, 0.0F, -1.0F, -1.0F, 1.5F}, nodes),
        6U);
    EXPECT_THROW(
        cppsml::select_stage_greedy(std::vector<float>{0.0F, 0.0F}, nodes), std::logic_error);
}

TEST(ArenaTest, RunsDeterministicRuleBasedPlayersWithoutOnnx) {
    using namespace cppsml;
    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 2;
    const std::vector<EpisodeStart> starts{
        {73, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 73)},
        {74, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 74)},
        {75, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 75)},
    };
    const ArenaPlayerConfig random = UniformRandomPolicy{};
    const ArenaPlayerConfig teacher = TeacherConfig{};
    const ArenaPlayerConfig point_rush = PointRushConfig{};
    const ArenaPlayerConfig reserve_anchor = ReserveAnchorConfig{};

    const std::vector<ArenaStartResult> first = run_one(
        catalog, max_game_plies, random, teacher, 991, starts, 1, 1);
    const std::vector<ArenaStartResult> second = run_one(
        catalog, max_game_plies, random, teacher, 991, starts, 8, 2);
    ASSERT_EQ(
        run_one(catalog, max_game_plies, point_rush, reserve_anchor, 991, starts, 1, 1),
        run_one(catalog, max_game_plies, point_rush, reserve_anchor, 991, starts, 8, 2));

    ASSERT_EQ(first, second);
    ASSERT_EQ(first.size(), starts.size());
    for (std::size_t start = 0; start < first.size(); ++start) {
        EXPECT_EQ(first[start].start_index, start);
        EXPECT_EQ(first[start].start_coordinate, starts[start].coordinate);
        ASSERT_EQ(first[start].games.size(), kPlayerCount);
        for (const ArenaGameResult& game : first[start].games) {
            EXPECT_EQ(game.terminal_reason, MatchTermination::MaxGamePlies);
            EXPECT_EQ(game.results, std::vector<ArenaResult>(kPlayerCount, ArenaResult::Draw));
        }
    }
}

// Matchups sharing a run's workers keep their own seeds, start indices and players: each
// plays the games it plays alone, whichever worker and slot layout carries it, and a
// player configuration two matchups share plays both.
TEST(ArenaTest, MatchupsSharingARunPlayTheirOwnGames) {
    using namespace cppsml;
    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 24;
    std::vector<EpisodeStart> starts;
    for (std::uint64_t coordinate = 80; coordinate < 85; ++coordinate) {
        starts.push_back({coordinate, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, coordinate)});
    }
    const ArenaPlayerConfig random = UniformRandomPolicy{};
    const ArenaPlayerConfig rush = PointRushConfig{};
    const ArenaPlayerConfig anchor = ReserveAnchorConfig{};
    const std::vector<ArenaMatchup> matchups{
        {{{rush}, {rush}}, 11, {starts.begin(), starts.begin() + 3}},
        {{{rush}, {anchor}}, 12, {starts.begin() + 3, starts.end()}},
        {{{random}, {rush}}, 13, {starts.begin(), starts.begin() + 2}},
    };
    for (const auto [concurrent, workers] :
         std::vector<std::pair<std::uint16_t, std::uint16_t>>{{1, 1}, {3, 2}, {8, 4}}) {
        const std::vector<std::vector<ArenaStartResult>> together = run_arenas_from_starts(
            catalog, max_game_plies, "", matchups, concurrent, workers);
        ASSERT_EQ(together.size(), matchups.size());
        for (std::size_t index = 0; index < matchups.size(); ++index) {
            const ArenaMatchup& matchup = matchups[index];
            EXPECT_EQ(
                together[index],
                run_one(
                    catalog, max_game_plies, matchup.entrants[0].player,
                    matchup.entrants[1].player,
                    matchup.arena_root, matchup.starts, 1, 1));
        }
    }
    EXPECT_THROW(
        run_arenas_from_starts(catalog, max_game_plies, "", {}, 1, 1), std::invalid_argument);
}

TEST(ArenaTest, CountsTurnsByArenaPlayerRatherThanBySeat) {
    using namespace cppsml;
    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    // An odd ply cap gives the starting seat the extra turn, so a count indexed by
    // seat instead of by arena player reports the same start in both rotations.
    constexpr std::uint32_t max_game_plies = 3;
    const std::vector<EpisodeStart> starts{
        {73, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 73)},
        {74, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 74)},
    };
    const std::vector<ArenaStartResult> results = run_one(
        catalog, max_game_plies, UniformRandomPolicy{}, TeacherConfig{},
        991, starts, 4, 1);

    for (const ArenaStartResult& start : results) {
        for (std::uint8_t rotation = 0; rotation < 2; ++rotation) {
            const ArenaGameResult& game = start.games[rotation];
            EXPECT_EQ(game.terminal_reason, MatchTermination::MaxGamePlies);
            EXPECT_EQ(game.work[0].turns, rotation == 0 ? 2U : 1U);
            EXPECT_EQ(game.work[1].turns, rotation == 0 ? 1U : 2U);
        }
    }
}

TEST(ArenaTest, RejectsInvalidExecutionSettings) {
    using namespace cppsml;
    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 1;
    const std::vector<EpisodeStart> starts{{
        9,
        initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 9),
    }};

    EXPECT_THROW(
        run_one(
        catalog, max_game_plies, UniformRandomPolicy{}, UniformRandomPolicy{},
            1, starts, 0, 1),
        std::invalid_argument);
    EXPECT_THROW(
        run_one(
        catalog, max_game_plies, UniformRandomPolicy{}, UniformRandomPolicy{},
            1, starts, 1, 0),
        std::invalid_argument);
}

TEST(ArenaTest, RejectsInvalidRulePolicyConfigBeforePlaying) {
    using namespace cppsml;
    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 1;
    const std::vector<EpisodeStart> starts{{
        9,
        initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 9),
    }};
    TeacherConfig invalid;
    invalid.max_depth_plies = 1;

    EXPECT_THROW(
        run_one(
        catalog, max_game_plies, invalid,
            UniformRandomPolicy{},
            1,
            starts,
            1,
            1),
        std::invalid_argument);
    EXPECT_THROW(
        run_one(
        catalog, max_game_plies, PointRushConfig{0.0},
            UniformRandomPolicy{},
            1,
            starts,
            1,
            1),
        std::invalid_argument);
}

// A clocked matchup records nothing and searches only open-ended; on the host's time it
// needs one game per worker (lockstep games would share their wall time), which simulated
// time does not; all is rejected before play.
TEST(ArenaTest, RejectsInvalidTimeControlledMatchupsBeforePlaying) {
    using namespace cppsml;
    const Catalog catalog = Catalog::load(
        CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 1;
    const std::vector<EpisodeStart> starts{{9, initial_state(catalog, cppsml::kPlayerCount, max_game_plies, 9)}};
    const ArenaClock bank{TimeControl{ClockKind::Bank, {60'000, 60'000}}, {}};
    const auto run = [&](ArenaMatchup matchup, const std::uint16_t concurrent_games) {
        return run_arenas_from_starts(catalog, max_game_plies, "", {matchup}, concurrent_games, 1);
    };
    const ArenaMatchup clocked{
        {{UniformRandomPolicy{}}, {UniformRandomPolicy{}}}, 1, starts, false, bank};

    EXPECT_NO_THROW(run(clocked, 1));
    EXPECT_THROW(run(clocked, 2), std::invalid_argument);
    ArenaMatchup simulated = clocked;
    simulated.clock->simulated = SimulatedTime{0.01, 1.0, 0.0};
    EXPECT_NO_THROW(run(simulated, 2));
    simulated.clock->simulated->simulation_ms = 0.0;
    EXPECT_THROW(run(simulated, 2), std::invalid_argument);
    ArenaMatchup recorded = clocked;
    recorded.entrants[0].recorded = true;
    EXPECT_THROW(run(recorded, 1), std::invalid_argument);
    ArenaMatchup unequal = clocked;
    unequal.clock->control.allowance_ms = {60'000, 0};
    EXPECT_THROW(run(unequal, 1), std::invalid_argument);
    ArenaMatchup misallocated = clocked;
    misallocated.entrants[1].allocation.minimum_turns_to_go = 1.0;
    EXPECT_THROW(run(misallocated, 1), std::invalid_argument);
    PuctSearchConfig fixed;
    fixed.simulation_budget = 8;
    fixed.c_puct = 1.0;
    ArenaMatchup searched = clocked;
    searched.entrants[0].player = ModelSearchArenaPlayer{
        ActorSource{EatOnnxActorFiles{"missing.onnx", PolicyLaw::Leaf}, "missing"}, fixed};
    EXPECT_THROW(run(searched, 1), std::invalid_argument);
    std::get<ModelSearchArenaPlayer>(searched.entrants[0].player).search =
        PuctSearchConfig{fixed.simulation_budget, fixed.c_puct, 0.0, {}, {}, true};
    EXPECT_TRUE(validate_clocked_arena_player(searched.entrants[0].player));
    ArenaMatchup crowded = clocked;
    crowded.entrants.push_back(crowded.entrants.front());
    EXPECT_THROW(run(crowded, 1), std::invalid_argument);
}
