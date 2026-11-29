from splendor_game.engine cimport GameClock, TimeControl, time_control as _time_control


cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass SearchLimit:
        pass


cdef extern from "cppsml/search/turn_timer.hpp" namespace "cppsml":
    cppclass TimeAllocation:
        TimeAllocation() except +
        double horizon_turns
        double minimum_turns_to_go
        optional[double] settle_after
        double extension
    ValidationResult validate_time_allocation(const TimeAllocation&) except +
    cppclass SimulatedTime:
        SimulatedTime() except +
        double simulation_ms
        double evaluation_ms
        double call_ms
    ValidationResult validate_simulated_time(const SimulatedTime&) except +
    cppclass TurnTimer(SearchLimit):
        TurnTimer(const TimeAllocation&, const GameClock&, double) except +


cdef extern from *:
    """
    #include "cppsml/search/turn_timer.hpp"
    static int sml_turn_timer_end(const cppsml::TurnTimer& timer) {
        return static_cast<int>(timer.end());
    }
    """
    int sml_turn_timer_end(const TurnTimer&)


def _validate_time_control(str kind, allowance_ms):
    """Raise unless `kind` and one allowance per seat or player make a native time control."""
    _time_control(kind, allowance_ms)


cdef TimeAllocation _time_allocation(allocation):
    """A native time allocation from its resolved fields; `settle_after` may be `None`."""
    cdef TimeAllocation native
    native.horizon_turns = allocation["horizon_turns"]
    native.minimum_turns_to_go = allocation["minimum_turns_to_go"]
    native.settle_after.reset()
    if allocation["settle_after"] is not None:
        native.settle_after.emplace(<double>allocation["settle_after"])
    native.extension = allocation["extension"]
    _require_valid(validate_time_allocation(native))
    return native


def _default_time_allocation():
    """The native default time allocation, as resolved fields."""
    cdef TimeAllocation native
    return {
        "horizon_turns": native.horizon_turns,
        "minimum_turns_to_go": native.minimum_turns_to_go,
        "settle_after": native.settle_after.value() if native.settle_after.has_value() else None,
        "extension": native.extension,
    }


def _validate_time_allocation(allocation):
    """Raise unless resolved time-allocation fields make a native allocation."""
    _time_allocation(allocation)


cdef SimulatedTime _simulated_time(simulated):
    """Native simulated time from its resolved per-work costs in microseconds."""
    cdef SimulatedTime native
    native.simulation_ms = simulated["simulation_microseconds"] / 1000.0
    native.evaluation_ms = simulated["evaluation_microseconds"] / 1000.0
    native.call_ms = simulated["call_microseconds"] / 1000.0
    _require_valid(validate_simulated_time(native))
    return native


def _validate_simulated_time(simulated):
    """Raise unless resolved simulated-time costs make native simulated time."""
    _simulated_time(simulated)
