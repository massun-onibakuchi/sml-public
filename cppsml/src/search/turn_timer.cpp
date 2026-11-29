#include "cppsml/search/turn_timer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cppsml {

namespace {

// A settled stop needs this many new simulations of the decision: fewer cannot measure
// the search's rate.
constexpr std::uint64_t kSettleSimulations = 32;
// An extension never takes more than this share of the bank.
constexpr double kExtensionBankShare = 1.0 / 3.0;
// The rate window is this share of the soft budget.
constexpr double kRateWindowShare = 0.125;
// A choice challenges the leader only with this share of the leader's visits.
constexpr double kChallengerSupport = 0.125;

ValidationResult invalid(const char* message) { return ValidationResult{false, message}; }

}  // namespace

ValidationResult validate_time_allocation(const TimeAllocation& allocation) {
    if (!std::isfinite(allocation.horizon_turns) || allocation.horizon_turns <= 0.0) {
        return invalid("time allocation horizon_turns must be positive");
    }
    // A share of the bank below one is what keeps the bank from running out.
    if (!std::isfinite(allocation.minimum_turns_to_go) || allocation.minimum_turns_to_go <= 1.0) {
        return invalid("time allocation minimum_turns_to_go must exceed one");
    }
    if (allocation.settle_after
        && !(*allocation.settle_after >= 0.0 && *allocation.settle_after <= 1.0)) {
        return invalid("time allocation settle_after must be in [0, 1]");
    }
    if (!std::isfinite(allocation.extension) || allocation.extension < 1.0) {
        return invalid("time allocation extension must be at least one");
    }
    return ValidationResult{true, {}};
}

TimeAllocation parse_time_allocation(const splendor::Json& raw) {
    if (raw.is_null()) return TimeAllocation{};
    raw.closed({"horizon_turns", "minimum_turns_to_go", "settle_after", "extension"}, "time allocation");
    const splendor::Json& settle_after = raw.at("settle_after");
    return TimeAllocation{
        raw.at("horizon_turns").as_double("horizon_turns"),
        raw.at("minimum_turns_to_go").as_double("minimum_turns_to_go"),
        settle_after.is_null() ? std::nullopt : std::optional(settle_after.as_double("settle_after")),
        raw.at("extension").as_double("extension")};
}

splendor::Json time_allocation_json(const TimeAllocation& allocation) {
    using splendor::Json;
    return Json(Json::Object{
        {"horizon_turns", allocation.horizon_turns},
        {"minimum_turns_to_go", allocation.minimum_turns_to_go},
        {"settle_after", allocation.settle_after ? Json(*allocation.settle_after) : Json()},
        {"extension", allocation.extension}});
}

ValidationResult validate_simulated_time(const SimulatedTime& time) {
    // A free simulation would let an evaluation-free search run to its visit limit.
    if (!std::isfinite(time.simulation_ms) || time.simulation_ms <= 0.0) {
        return invalid("simulated time needs a positive simulation cost");
    }
    if (!std::isfinite(time.evaluation_ms) || time.evaluation_ms < 0.0) {
        return invalid("simulated time needs a non-negative evaluation cost");
    }
    if (!std::isfinite(time.call_ms) || time.call_ms < 0.0) {
        return invalid("simulated time needs a non-negative call cost");
    }
    return ValidationResult{true, {}};
}

TurnTimer::TurnTimer(
    const TimeAllocation& allocation,
    const GameClock& clock,
    const double now_ms,
    const std::optional<SimulatedTime> simulated)
    : allocation_(allocation),
      simulated_(simulated),
      start_(std::chrono::steady_clock::now()),
      used_before_ms_(static_cast<double>(clock.used_ms(now_ms))) {
    if (const ValidationResult result = validate_time_allocation(allocation_); !result) {
        throw std::invalid_argument(result.message);
    }
    if (simulated_) {
        if (const ValidationResult result = validate_simulated_time(*simulated_); !result) {
            throw std::invalid_argument(result.message);
        }
    }
    const double limit = std::max(0.0, static_cast<double>(clock.limit_ms()));
    if (clock.control().kind == ClockKind::Turn) {
        soft_ms_ = hard_ms_ = limit;
        return;
    }
    const double turn = clock.own_turns();
    soft_ms_ = limit
        / std::max(allocation_.minimum_turns_to_go, allocation_.horizon_turns - turn);
    hard_ms_ = std::max(
        soft_ms_, std::min(allocation_.extension * soft_ms_, kExtensionBankShare * limit));
}

TurnTimer::Work TurnTimer::with(const SearchProgress& progress) const {
    return Work{
        closed_.simulations + progress.simulations,
        closed_.model_simulations + progress.model_simulations,
        closed_.evaluations + progress.evaluations,
        closed_.calls + progress.calls,
    };
}

double TurnTimer::elapsed_ms(const Work& work) const {
    if (!simulated_) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start_)
            .count();
    }
    return simulated_->simulation_ms
            * static_cast<double>(work.simulations + work.model_simulations)
        + simulated_->evaluation_ms * static_cast<double>(work.evaluations)
        + simulated_->call_ms * static_cast<double>(work.calls);
}

double TurnTimer::elapsed_ms() const { return elapsed_ms(closed_); }

bool TurnTimer::finish(const TurnTimerEnd end) {
    end_ = end;
    return true;
}

bool TurnTimer::due(const SearchProgress& progress) {
    if (end_ != TurnTimerEnd::None) return true;
    if (progress.resolved) return finish(TurnTimerEnd::Resolved);
    const Work work = with(progress);
    const double decision_ms = elapsed_ms(work);
    const double turn_ms = used_before_ms_ + decision_ms;
    if (decision_ms - window_ms_ >= kRateWindowShare * soft_ms_ && decision_ms > window_ms_) {
        window_rate_ = static_cast<double>(work.simulations - window_simulations_)
            / (decision_ms - window_ms_);
        window_ms_ = decision_ms;
        window_simulations_ = work.simulations;
    }
    if (turn_ms >= hard_ms_) return finish(TurnTimerEnd::Budget);
    // Only a selection by visits is read from the root's visit standing.
    const bool judged = progress.selects_by_visits;
    const bool past_soft = turn_ms >= soft_ms_;
    const bool extends = judged && hard_ms_ > soft_ms_;
    const bool settles = judged && allocation_.settle_after
        && turn_ms >= *allocation_.settle_after * soft_ms_
        && work.simulations >= kSettleSimulations && decision_ms > 0.0;
    if (past_soft && !extends) return finish(TurnTimerEnd::Budget);
    if (!past_soft && !settles) return false;
    const RootStanding standing = progress.standing(kChallengerSupport);
    const bool unstable = standing.challenged;
    if (past_soft) {
        if (!unstable) return finish(TurnTimerEnd::Budget);
        extended_ = true;
    }
    if (!settles) return false;
    // What the turn can still add: an unstable root may search on to the hard budget, and
    // the simulations in flight land wherever they were sent.
    const double rate =
        std::max(static_cast<double>(work.simulations) / decision_ms, window_rate_);
    const double left_ms = (unstable && extends ? hard_ms_ : soft_ms_) - turn_ms;
    const double addable =
        std::min(rate * left_ms, static_cast<double>(progress.headroom))
        + static_cast<double>(progress.in_flight);
    const double lead =
        static_cast<double>(standing.leader_visits - standing.runner_up_visits);
    return lead > addable && finish(TurnTimerEnd::Settled);
}

void TurnTimer::closed(const SearchProgress& progress) { closed_ = with(progress); }

}  // namespace cppsml
