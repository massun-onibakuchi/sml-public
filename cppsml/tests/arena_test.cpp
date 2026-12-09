#include "cppsml/arena/arena.hpp"
#include "cppsml/policy/action_law.hpp"
#include "cppsml/common/start.hpp"
#include "arena/scheduler_internal.hpp"
#include "cppsml/common/task_pool.hpp"
#include "splendor/detail/episode.hpp"
#include "arena/raw_policy_internal.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

// Excluded (-inf) choices carry no mass; ties go to the earlier family or intent.
TEST(ArenaTest, StageGreedyTakesTheHeaviestFamilyThenIntentThenItsBestLeaf) {
    using splendor::ActionFamily;
    using splendor::ActionNode;
    // Intents: buy (3 payments), take with one return, take with two returns, reserve.
    const std::vector<ActionNode> nodes{
        {ActionFamily::Buy, 0, false}, {ActionFamily::Buy, 0, false},
        {ActionFamily::Buy, 0, false}, {ActionFamily::Take, 1, false},
        {ActionFamily::Take, 2, false}, {ActionFamily::Take, 2, false},
        {ActionFamily::Reserve, 3, false}};
    // Buy 3e^1 = 8.15 > take 7.78 > reserve 7.39.
    EXPECT_EQ(cppsml::select_stage_greedy(
        std::vector<float>{1.0F, 1.0F, 1.0F, 1.5F, 0.5F, 0.5F, 2.0F}, nodes), 0U);
    // Take 7.64 > buy 4.95; two-return intent (4.92) beats the taller single-return one (2.72).
    EXPECT_EQ(cppsml::select_stage_greedy(
        std::vector<float>{0.5F, 0.5F, 0.5F, 1.0F, 0.9F, 0.9F, 0.0F}, nodes), 4U);
    EXPECT_EQ(cppsml::select_stage_greedy(std::vector<float>(7, 0.0F), nodes), 0U);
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
    // An odd ply cap gives the starting seat the extra turn, exposing seat- vs player-indexed
    // counts.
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
        {{UniformRandomPolicy{}}, {UniformRandomPolicy{}}}, 1, starts, bank};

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

// A believing searcher on a clock pays for folding its opponent's queued choices: under
// simulated time each tracker update costs one call of its hypothesis rows, charged once
// to the observing player's decision alongside its search's own work.
TEST(ArenaTest, SimulatedClockChargesBeliefUpdatesToTheObservingPlayer) {
    using namespace cppsml;
    // Prefers takes (and any CLEANUP), so its seat keeps a concealed reserve concealed.
    class TakingEvaluator final : public SearchEvaluator {
    public:
        std::vector<SearchEvaluation> evaluate(
            const std::span<const SearchEvaluationInput> inputs) override {
            std::vector<SearchEvaluation> output;
            for (const SearchEvaluationInput& input : inputs) {
                SearchEvaluation row;
                row.utility = zero_sum_utility(input.view.actor(), 0.0F);
                for (const TurnChoice& choice : input.choices) {
                    row.policy_logits.push_back(
                        choice.is_cleanup() || choice.family() == PrimaryFamily::Take
                            ? 0.0F
                            : -1000.0F);
                }
                output.push_back(std::move(row));
            }
            return output;
        }
        std::string identity() const override { return "taking"; }
    };
    const Catalog catalog = Catalog::load(CPPSML_CATALOG);
    constexpr std::uint32_t max_game_plies = 16;
    // Seat 0 blind-reserves and both seats take until seat 0 moves again, concealing one
    // card: every later take of seat 0 is a tracker update for seat 1.
    const detail::EpisodeSeeds seeds(20261201);
    Decision decision{initial_state(catalog, kPlayerCount, max_game_plies, 7), DecisionPhase::Main};
    const auto play_preferring = [&](const PrimaryFamily family) {
        const std::vector<TurnChoice> choices = decision_choices(decision, max_game_plies, catalog);
        const auto preferred = std::find_if(choices.begin(), choices.end(), [&](const TurnChoice& choice) {
            return choice.is_main() && choice.family() == family;
        });
        EXPECT_FALSE(detail::play_choice(
            decision, preferred == choices.end() ? choices.front() : *preferred, seeds,
            max_game_plies, catalog));
    };
    play_preferring(PrimaryFamily::ReserveBlind);
    while (decision.state.current_player != 1) play_preferring(PrimaryFamily::Take);
    while (decision.state.current_player != 0) play_preferring(PrimaryFamily::Take);
    ASSERT_EQ(decision.phase, DecisionPhase::Main);
    ASSERT_TRUE(decision.state.players[0].reserves[0] && decision.state.players[0].reserves[0]->concealed);

    const ModelSearchArenaPlayer believer{
        ActorSource{EatOnnxActorFiles{"unused.onnx", PolicyLaw::Leaf}, "taking"},
        PuctSearchConfig{8, 1.0, 0.0, {}, {}, true}, SearchBeliefConfig{1.0, 0.0}};
    EXPECT_TRUE(validate_clocked_arena_player(believer));
    constexpr SimulatedTime cost{1.0, 10.0, 100.0};
    const ArenaMatchup matchup{
        {{believer}, {believer}}, 5, {{1, decision.state}},
        ArenaClock{TimeControl{ClockKind::Bank, {60'000, 60'000}}, cost}};
    WorkerMatchup schedule{matchup};
    schedule.actors[0] = 0;
    schedule.actors[1] = 0;
    ArenaGameResult game;
    const std::vector<ArenaJob> jobs{ArenaJob{schedule, 0, 0, matchup.starts.front(), game}};
    const std::vector<std::shared_ptr<SearchEvaluator>> evaluators{
        std::make_shared<TakingEvaluator>()};
    TaskPool pool(0);
    TaskPool actor_pool(0);
    play_jobs(catalog, max_game_plies, evaluators, jobs, 1, pool, actor_pool);

    ASSERT_EQ(game.work.size(), 2U);
    const ArenaPlayerWork& observer = game.work[1];
    ASSERT_GT(observer.belief_calls, 0U);
    EXPECT_GT(observer.belief_evaluations, observer.belief_calls);
    for (const ArenaPlayerWork& work : game.work) {
        ASSERT_GT(work.simulations, 0U);
        const double search_ms = cost.simulation_ms * static_cast<double>(work.simulations)
            + cost.evaluation_ms * static_cast<double>(work.evaluations)
            + cost.call_ms * static_cast<double>(work.evaluator_calls);
        const double belief_ms = cost.evaluation_ms * static_cast<double>(work.belief_evaluations)
            + cost.call_ms * static_cast<double>(work.belief_calls);
        EXPECT_EQ(work.clock_ms, static_cast<std::uint64_t>(search_ms + belief_ms));
    }
}
