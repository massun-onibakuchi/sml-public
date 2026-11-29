#pragma once

#include "splendor/clock.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/game.hpp"

#include <chrono>
#include <cstdint>
#include <optional>

namespace cppsml {

// How a searched player spends its clock (docs/specs/versus.md#time-allocation). The
// defaults are the allocation every clocked surface plays unless told otherwise.
//
// A bank turn's soft budget is its starting bank divided by the expected remaining
// turns: `max(minimum_turns_to_go, horizon_turns - own turns played)`. Each allocation
// leaves a fraction of the bank for later turns; the match clock adjudicates overruns.
//
// The search may end before the soft budget and run past it:
// - A resolved root ends at once, independently of heuristic settling.
// - `settle_after`, when set, ends a visit-selecting search once that fraction of the
//   soft budget is spent and its leader exceeds projected remaining visits plus in-flight
//   work. The rate is heuristic.
// - `extension` lets a root search on past the soft budget while it is unstable, to at
//   most that multiple of the soft budget and a third of the bank. A root is unstable
//   while it is challenged (`RootStanding`): a choice holding an eighth of the leader's
//   visits is valued above the leader. One is no extension.
struct TimeAllocation {
    double horizon_turns{30.0};
    double minimum_turns_to_go{8.0};
    std::optional<double> settle_after{};
    double extension{1.0};
    bool operator==(const TimeAllocation&) const = default;
};

ValidationResult validate_time_allocation(const TimeAllocation& allocation);

// The resolved JSON form of a time allocation (`parse_search_config`'s convention): null
// for the default allocation, or the closed object of its fields (`settle_after` null or a
// number). `time_allocation_json` writes the canonical form, every field present.
TimeAllocation parse_time_allocation(const splendor::Json& raw);
splendor::Json time_allocation_json(const TimeAllocation& allocation);

// Time charged by work instead of measured: each completed simulation, evaluator row
// and evaluator call costs a fixed time. The three costs describe one game
// searching alone on some host at some leaf batch.
struct SimulatedTime {
    double simulation_ms{};
    double evaluation_ms{};
    double call_ms{};
    bool operator==(const SimulatedTime&) const = default;
};

ValidationResult validate_simulated_time(const SimulatedTime& time);

enum class TurnTimerEnd : std::uint8_t { None, Budget, Settled, Resolved };

// One clocked decision's search limit: it ends the search by the player's allocation,
// the clock at the decision's start and the search's own progress. It is built when the
// decision's search starts, from the running clock at `now_ms`, and serves every
// invocation over that decision (a board searches in slices), accumulating their work. A
// turn's MAIN and CLEANUP share the turn's budget: a CLEANUP's timer starts with what its
// MAIN used. Under a turn allowance the budget is the allowance, never extended.
//
// Time runs on the host's monotonic clock from construction, or, under `simulated`, by
// the work the invocations report.
class TurnTimer final : public SearchLimit {
public:
    TurnTimer(
        const TimeAllocation& allocation,
        const GameClock& clock,
        double now_ms,
        std::optional<SimulatedTime> simulated = std::nullopt);

    bool due(const SearchProgress& progress) override;
    void closed(const SearchProgress& progress) override;

    TurnTimerEnd end() const noexcept { return end_; }
    // Whether the search ran past its soft budget on an unstable root.
    bool extended() const noexcept { return extended_; }
    // The time the decision's search has taken: under simulated time, that of the work its
    // ended invocations reported.
    double elapsed_ms() const;

private:
    struct Work {
        std::uint64_t simulations{};
        std::uint64_t model_simulations{};
        std::uint64_t evaluations{};
        std::uint64_t calls{};
    };

    Work with(const SearchProgress& progress) const;
    double elapsed_ms(const Work& work) const;
    bool finish(TurnTimerEnd end);

    TimeAllocation allocation_;
    std::optional<SimulatedTime> simulated_;
    std::chrono::steady_clock::time_point start_;
    // The turn's time before this decision, and its soft and hard budgets, all counted
    // from the turn's start.
    double used_before_ms_{};
    double soft_ms_{};
    double hard_ms_{};
    // The work of the decision's ended invocations.
    Work closed_;
    // The latest window of the decision's search: where it began, and the rate of root
    // simulations over the window before it. A late root's simulations get cheaper, so
    // the decision's mean rate alone would understate what the turn can still add.
    double window_ms_{};
    std::uint64_t window_simulations_{};
    double window_rate_{};
    TurnTimerEnd end_{TurnTimerEnd::None};
    bool extended_{};
};

}  // namespace cppsml
