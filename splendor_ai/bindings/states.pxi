cdef extern from "cppsml/arrow/states.hpp" namespace "cppsml::arrow":
    void* import_start_states_arrow(
        void* state_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
    ) except +
    void* fork_starts_arrow(
        void* source_stream,
        const string& catalog_path,
        uint32_t max_game_plies,
    ) except +


cdef extern from "cppsml/episode/state_sampler.hpp" namespace "cppsml":
    cppclass SamplerStratum:
        uint16_t min_leader_prestige
        uint16_t max_leader_prestige
        uint16_t min_candidate_count
        uint16_t max_candidate_count
        uint32_t weight

cdef extern from "cppsml/arrow/states.hpp" namespace "cppsml::arrow":
    cppclass SampledStatesArrow:
        void* states
        void* provenance
        vector[uint64_t] stratum_attempts
    SampledStatesArrow sample_states_arrow(
        const string&, uint32_t, uint64_t, uint64_t,
        const vector[RulePolicy]&, const vector[uint32_t]&,
        const vector[SamplerStratum]&, double, uint32_t, uint32_t,
        void*, uint64_t, uint16_t,
    ) except +
    ValidationResult validate_sampling(
        uint32_t, const vector[RulePolicy]&, const vector[uint32_t]&,
        const vector[SamplerStratum]&, double, uint32_t, uint32_t,
    ) except +


def _import_start_states_arrow(str catalog_path, uint32_t max_game_plies, state_reader):
    """Native-validate and canonicalize one complete start-state stream."""
    cdef bytes path_bytes = catalog_path.encode("utf-8")
    cdef string native_path = path_bytes
    input_capsule = state_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "state_reader")
    cdef void* output = import_start_states_arrow(input_stream, native_path, max_game_plies)
    return _export_stream(output)


def _fork_starts_arrow(str catalog_path, uint32_t max_game_plies, source_reader):
    """Marked fork starts of a natively replayed sml-fork-source-v1 stream."""
    cdef string native_path = catalog_path.encode("utf-8")
    input_capsule = source_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(input_capsule, "source_reader")
    cdef void* output = fork_starts_arrow(input_stream, native_path, max_game_plies)
    return _export_stream(output)


cdef void _sampler_inputs(
    list behaviors,
    list strata,
    vector[RulePolicy]& native_behaviors,
    vector[uint32_t]& native_weights,
    vector[SamplerStratum]& native_strata,
) except *:
    """A resolved sampling request's behaviors and strata as native sampler inputs."""
    cdef SamplerStratum stratum
    for behavior in behaviors:
        native_behaviors.push_back(_rule_policy(behavior["policy"]))
        native_weights.push_back(behavior["weight"])
    for raw in strata:
        stratum.min_leader_prestige = raw["leader_prestige"][0]
        stratum.max_leader_prestige = raw["leader_prestige"][1]
        stratum.min_candidate_count = raw["candidate_count"][0]
        stratum.max_candidate_count = raw["candidate_count"][1]
        stratum.weight = raw["weight"]
        native_strata.push_back(stratum)


def _validate_sampling(dict request):
    cdef vector[RulePolicy] native_behaviors
    cdef vector[uint32_t] native_weights
    cdef vector[SamplerStratum] native_strata
    _sampler_inputs(
        request["behaviors"], request["strata"], native_behaviors, native_weights, native_strata
    )
    _require_valid(validate_sampling(
        request["max_game_plies"], native_behaviors, native_weights, native_strata,
        request["max_uniform_mix"], request["min_rollout_plies"], request["max_start_ply"],
    ))


def _sample_states_arrow(
    str catalog_path,
    uint32_t max_game_plies,
    sampling_root,
    trajectory_count,
    list behaviors,
    list strata,
    double max_uniform_mix,
    uint32_t min_rollout_plies,
    uint32_t max_start_ply,
    selected_state_reader,
    state_count,
    uint16_t parallel_workers,
):
    """Roll out rule-policy trajectories and emit at most one stratified state each."""
    cdef string native_path = catalog_path.encode("utf-8")
    cdef vector[RulePolicy] native_behaviors
    cdef vector[uint32_t] native_weights
    cdef vector[SamplerStratum] native_strata
    cdef void* input_stream = NULL
    cdef SampledStatesArrow output

    if not 0 <= sampling_root <= 0xffffffffffffffff:
        raise ValueError("sampling_root must be a uint64")
    if not 0 < trajectory_count <= 0xffffffffffffffff:
        raise ValueError("trajectory_count must be a positive uint64")
    _sampler_inputs(behaviors, strata, native_behaviors, native_weights, native_strata)
    if selected_state_reader is not None:
        if not 0 < state_count <= 0xffffffffffffffff:
            raise ValueError("supplied sampling requires a positive state_count")
        input_capsule = selected_state_reader.__arrow_c_stream__()
        input_stream = _stream_pointer(input_capsule, "selected_state_reader")
    output = sample_states_arrow(
        native_path, max_game_plies, sampling_root, trajectory_count,
        native_behaviors, native_weights, native_strata, max_uniform_mix,
        min_rollout_plies, max_start_ply, input_stream, state_count, parallel_workers,
    )
    states, provenance = _export_stream_pair(output.states, output.provenance)
    attempts = _row_array(
        output.stratum_attempts.data(), output.stratum_attempts.size(), np.uint64
    )
    return states, provenance, attempts
