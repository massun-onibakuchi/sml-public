#pragma once

#include "splendor/clock.hpp"
#include "cppsml/search/search.hpp"
#include "cppsml/common/game.hpp"

#include <chrono>
#include <cstdint>
#include <optional>

namespace cppsml {

// How a searched player spends its clock (docs/specs/versus.md#time-allocation).
//
// Soft budget = bank / `max(minimum_turns_to_go, horizon_turns - own turns played)`.
// - `settle_after`: end a visit-selecting search after that fraction of the soft budget
//   once the leader exceeds projected remaining plus in-flight visits.
// - `extension`: an unstable root (`RootStanding`) may run to that multiple of the soft
//   budget, at most a third of the bank. 1 = none.
struct TimeAllocation {
    double horizon_turns{30.0};
    double minimum_turns_to_go{8.0};
    std::optional<double> settle_after{};
    double extension{1.0};
    bool operator==(const TimeAllocation&) const = default;
};

ValidationResult validate_time_allocation(const TimeAllocation& allocation);

// JSON form: null = default, else the closed field object.
TimeAllocation parse_time_allocation(const splendor::Json& raw);
splendor::Json time_allocation_json(const TimeAllocation& allocation);

// Work-charged time: fixed cost per simulation, evaluator row and call.
struct SimulatedTime {
    double simulation_ms{};
    double evaluation_ms{};
    double call_ms{};
    bool operator==(const SimulatedTime&) const = default;
};

ValidationResult validate_simulated_time(const SimulatedTime& time);

enum class TurnTimerEnd : std::uint8_t { None, Budget, Settled, Resolved };

// One clocked decision's search limit, built from the clock at `now_ms` and shared by every
// invocation over that decision. MAIN and CLEANUP share the turn's budget; a turn allowance is
// never extended.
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
    bool extended() const noexcept { return extended_; }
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
    // Counted from the turn's start.
    double used_before_ms_{};
    double soft_ms_{};
    double hard_ms_{};
    Work closed_;
    // Late roots get cheaper, so the mean rate would understate.
    double window_ms_{};
    std::uint64_t window_simulations_{};
    double window_rate_{};
    TurnTimerEnd end_{TurnTimerEnd::None};
    bool extended_{};
};

}  // namespace cppsml
