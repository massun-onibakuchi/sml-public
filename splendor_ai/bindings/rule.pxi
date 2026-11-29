cdef extern from "cppsml/rule/rule_policy.hpp" namespace "cppsml":
    cppclass UniformRandomPolicy:
        pass
    cppclass TeacherConfig:
        uint32_t max_depth_plies
        uint32_t root_top_k
        uint32_t opponent_top_k
        uint32_t self_continuation_top_k
        double depth2_opponent_scale
        double depth3_self_weight
        double prior_probability_floor
        double output_temperature
    cppclass PointRushConfig:
        double output_temperature
    cppclass ReserveAnchorConfig:
        double output_temperature
    cdef enum class DenialOpponentProfile:
        EngineBuilder
        ReserveAnchor
        PointRush
    cppclass OpponentDenialConfig:
        DenialOpponentProfile opponent_profile
        double output_temperature
    # `std::variant` of the configurations above; each converts to it.
    cppclass RulePolicy:
        RulePolicy() except +
        RulePolicy(const UniformRandomPolicy&) except +
        RulePolicy(const TeacherConfig&) except +
        RulePolicy(const PointRushConfig&) except +
        RulePolicy(const ReserveAnchorConfig&) except +
        RulePolicy(const OpponentDenialConfig&) except +
    ValidationResult validate_rule_policy(const RulePolicy&) except +


cdef TeacherConfig _teacher_config(dict raw):
    cdef TeacherConfig config
    config.max_depth_plies = raw["max_depth_plies"]
    config.root_top_k = raw["root_top_k"]
    config.opponent_top_k = raw["opponent_top_k"]
    config.self_continuation_top_k = raw["self_continuation_top_k"]
    config.depth2_opponent_scale = raw["depth2_opponent_scale"]
    config.depth3_self_weight = raw["depth3_self_weight"]
    config.prior_probability_floor = raw["prior_probability_floor"]
    config.output_temperature = raw["output_temperature"]
    return config


cdef OpponentDenialConfig _opponent_denial_config(dict raw):
    cdef OpponentDenialConfig config
    profile = raw["opponent_profile"]
    if profile == "engine-builder":
        config.opponent_profile = DenialOpponentProfile.EngineBuilder
    elif profile == "reserve-anchor":
        config.opponent_profile = DenialOpponentProfile.ReserveAnchor
    elif profile == "point-rush":
        config.opponent_profile = DenialOpponentProfile.PointRush
    else:
        raise ValueError(
            "opponent denial opponent_profile must be engine-builder, reserve-anchor, "
            "or point-rush"
        )
    config.output_temperature = raw["output_temperature"]
    return config


cdef RulePolicy _rule_policy(dict raw) except *:
    """The native rule policy of one resolved rule-policy configuration."""
    cdef UniformRandomPolicy uniform
    cdef PointRushConfig point_rush
    cdef ReserveAnchorConfig reserve_anchor
    contract = raw["contract"]
    if contract == RANDOM_POLICY_CONTRACT:
        return RulePolicy(uniform)
    if contract == TEACHER_POLICY_CONTRACT:
        return RulePolicy(_teacher_config(raw))
    if contract == POINT_RUSH_POLICY_CONTRACT:
        point_rush.output_temperature = raw["output_temperature"]
        return RulePolicy(point_rush)
    if contract == RESERVE_ANCHOR_POLICY_CONTRACT:
        reserve_anchor.output_temperature = raw["output_temperature"]
        return RulePolicy(reserve_anchor)
    if contract == OPPONENT_DENIAL_POLICY_CONTRACT:
        return RulePolicy(_opponent_denial_config(raw))
    raise ValueError("unsupported rule policy contract")


def _validate_rule_policy(dict policy):
    """Raise unless a resolved rule-policy configuration satisfies its native policy."""
    _require_valid(validate_rule_policy(_rule_policy(policy)))
