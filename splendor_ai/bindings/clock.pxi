from splendor_game.engine cimport GameClock, TimeControl, time_control as _time_control


cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass SearchLimit:
        pass


cdef extern from "cppsml/search/turn_timer.hpp" namespace "cppsml":
    cppclass TimeAllocation:
        TimeAllocation() except +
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
    #include <stdexcept>
    static int sml_turn_timer_end(const cppsml::TurnTimer& timer) {
        return static_cast<int>(timer.end());
    }
    static cppsml::TimeAllocation sml_time_allocation(const std::string& text) {
        const cppsml::TimeAllocation allocation =
            cppsml::parse_time_allocation(splendor::Json::parse(text));
        const cppsml::ValidationResult result = cppsml::validate_time_allocation(allocation);
        if (!result.valid) throw std::invalid_argument(result.message);
        return allocation;
    }
    static std::string sml_resolve_time_allocation(const std::string& text) {
        return cppsml::time_allocation_json(sml_time_allocation(text)).dump();
    }
    """
    int sml_turn_timer_end(const TurnTimer&)
    TimeAllocation sml_time_allocation(const string&) except +
    string sml_resolve_time_allocation(const string&) except +


def _validate_time_control(str kind, allowance_ms):
    """Raise unless `kind` and one allowance per seat or player make a native time control."""
    _time_control(kind, allowance_ms)


cdef TimeAllocation _time_allocation(object allocation) except *:
    """The native time allocation of its resolved JSON form (`parse_time_allocation`)."""
    return sml_time_allocation(_json_text(allocation))


def _resolve_time_allocation(object raw):
    """The canonical resolved time allocation: null is the native default."""
    return _json.loads(sml_resolve_time_allocation(_json_text(raw)))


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
