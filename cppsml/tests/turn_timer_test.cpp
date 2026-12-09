#include "cppsml/search/turn_timer.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <stdexcept>

namespace {

using splendor::ClockKind;
using splendor::GameClock;
using cppsml::RootStanding;
using cppsml::SimulatedTime;
using cppsml::TimeAllocation;
using cppsml::TurnTimer;
using cppsml::TurnTimerEnd;

// Simulations are time: 1 ms each.
constexpr SimulatedTime kMillisecondSimulations{1.0, 0.0, 0.0};

class Progress final : public cppsml::SearchProgress {
public:
    Progress() {
        headroom = 1'000'000;
        selects_by_visits = true;
    }
    RootStanding standing(double) const override { return root; }

    RootStanding root;
};

RootStanding stable(const std::uint64_t leader, const std::uint64_t runner_up) {
    return {leader, runner_up, false};
}

RootStanding unstable(const std::uint64_t leader, const std::uint64_t runner_up) {
    return {leader, runner_up, true};
}

// 3 s bank's first turn: 100 ms soft budget.
TimeAllocation even() { return {30.0, 8.0, std::nullopt, 1.0}; }

GameClock bank_at_first_turn(const std::uint64_t milliseconds = 3'000) {
    GameClock clock({ClockKind::Bank, {milliseconds, milliseconds}});
    clock.run(0, 0, 0.0);
    return clock;
}

std::uint64_t simulations_until_due(TurnTimer& timer, Progress& progress) {
    while (!timer.due(progress)) ++progress.simulations;
    return progress.simulations;
}

TEST(TurnTimerTest, AnUnstableRootExtendsToItsLimitAndNoFurther) {
    TimeAllocation allocation = even();
    allocation.extension = 2.0;
    const GameClock clock = bank_at_first_turn();

    Progress calm;
    calm.root = stable(60, 40);
    TurnTimer soft(allocation, clock, 0.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(soft, calm), 100U);
    EXPECT_FALSE(soft.extended());

    Progress restless;
    restless.root = unstable(60, 40);
    TurnTimer hard(allocation, clock, 0.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(hard, restless), 200U);
    EXPECT_TRUE(hard.extended());
    EXPECT_EQ(hard.end(), TurnTimerEnd::Budget);

    Progress settling;
    settling.root = unstable(60, 40);
    TurnTimer between(allocation, clock, 0.0, kMillisecondSimulations);
    while (settling.simulations < 150) {
        ASSERT_FALSE(between.due(settling));
        ++settling.simulations;
    }
    settling.root = stable(90, 60);
    EXPECT_TRUE(between.due(settling));
}

TEST(TurnTimerTest, ASettledOrResolvedRootEndsBeforeItsBudget) {
    TimeAllocation allocation = even();
    allocation.settle_after = 0.25;
    allocation.extension = 2.0;
    const GameClock clock = bank_at_first_turn();

    // Inherited lead 60 > 59 simulations left after 41 of 100.
    Progress decided;
    decided.root = stable(500, 440);
    TurnTimer settled(allocation, clock, 0.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(settled, decided), 41U);
    EXPECT_EQ(settled.end(), TurnTimerEnd::Settled);

    // 30 in flight may still land on the runner-up.
    Progress carried;
    carried.root = stable(500, 440);
    carried.in_flight = 30;
    TurnTimer waiting(allocation, clock, 0.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(waiting, carried), 71U);

    // Unstable: must outlast the extension, 200 - 141 < 60.
    Progress contested;
    contested.root = unstable(500, 440);
    TurnTimer extended(allocation, clock, 0.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(extended, contested), 141U);
    EXPECT_EQ(extended.end(), TurnTimerEnd::Settled);

    Progress exact;
    exact.resolved = true;
    TurnTimer resolved(TimeAllocation{}, clock, 0.0, kMillisecondSimulations);
    EXPECT_TRUE(resolved.due(exact));
    EXPECT_EQ(resolved.end(), TurnTimerEnd::Resolved);
}

// CLEANUP selects by value; it gets what MAIN left of the turn budget.
TEST(TurnTimerTest, ACleanupSharesItsTurnsBudgetAndIsNotJudgedByVisits) {
    TimeAllocation allocation = even();
    allocation.settle_after = 0.0;
    allocation.extension = 2.0;
    GameClock clock = bank_at_first_turn();
    clock.stop(60.0);
    clock.run(0, 0, 60.0);

    Progress cleanup;
    cleanup.selects_by_visits = false;
    cleanup.root = unstable(500, 10);
    TurnTimer timer(allocation, clock, 60.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(timer, cleanup), 40U);
    EXPECT_EQ(timer.end(), TurnTimerEnd::Budget);
}

TEST(TurnTimerTest, InvocationsOverOneDecisionShareItsBudget) {
    const GameClock clock = bank_at_first_turn();
    TurnTimer timer(even(), clock, 0.0, SimulatedTime{0.5, 1.0, 2.0});
    Progress slice;
    slice.simulations = 20;
    slice.model_simulations = 4;
    slice.evaluations = 10;
    slice.calls = 5;
    EXPECT_FALSE(timer.due(slice));
    timer.closed(slice);
    EXPECT_DOUBLE_EQ(timer.elapsed_ms(), 0.5 * 24 + 1.0 * 10 + 2.0 * 5);

    Progress next;
    while (!timer.due(next)) ++next.simulations;
    EXPECT_EQ(next.simulations, 136U) << "32 ms were spent before this invocation";
    timer.closed(next);
    Progress late;
    EXPECT_TRUE(timer.due(late));
}

// Hard budgets every turn, game 1.5x usual length: bank not emptied.
TEST(TurnTimerTest, AllocationAloneNeverExhaustsABank) {
    GameClock clock({ClockKind::Bank, {900'000, 900'000}});
    double now = 0.0;
    Progress restless;
    restless.root = unstable(60, 40);
    for (std::uint32_t ply = 0; ply < 84; ++ply) {
        clock.run(static_cast<std::uint8_t>(ply % 2), ply, now);
        TurnTimer timer(TimeAllocation{}, clock, now, kMillisecondSimulations);
        restless.simulations = 0;
        now += static_cast<double>(simulations_until_due(timer, restless));
        ASSERT_FALSE(clock.expired(now)) << "ply " << ply;
    }
    EXPECT_GT(clock.remaining_ms(0, now), 0);
}

TEST(TurnTimerTest, ATurnAllowanceIsItsBudget) {
    GameClock clock({ClockKind::Turn, {250, 250}});
    clock.run(0, 0, 0.0);
    TimeAllocation allocation = even();
    allocation.extension = 2.0;
    Progress restless;
    restless.root = unstable(60, 40);
    TurnTimer timer(allocation, clock, 0.0, kMillisecondSimulations);
    EXPECT_EQ(simulations_until_due(timer, restless), 250U);
}

TEST(TurnTimerTest, RejectsInvalidAllocationsAndSimulatedTime) {
    const GameClock clock = bank_at_first_turn();
    TimeAllocation share = even();
    share.minimum_turns_to_go = 1.0;
    EXPECT_THROW(TurnTimer(share, clock, 0.0), std::invalid_argument);
    TimeAllocation shrink = even();
    shrink.extension = 0.5;
    EXPECT_THROW(TurnTimer(shrink, clock, 0.0), std::invalid_argument);
    EXPECT_THROW(
        TurnTimer(even(), clock, 0.0, SimulatedTime{0.0, 1.0, 0.0}), std::invalid_argument);
}

}  // namespace
