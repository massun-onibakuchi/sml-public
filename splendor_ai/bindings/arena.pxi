cdef extern from "cppsml/arena/arena.hpp" namespace "cppsml":
    cppclass ArenaStartResult:
        pass
    cppclass ArenaEntrant:
        uint32_t leaf_batch
        bint recorded
        TimeAllocation allocation
    cppclass ArenaClock:
        ArenaClock() except +
        TimeControl control
        optional[SimulatedTime] simulated

cdef extern from "cppsml/bindings/arena.hpp" namespace "cppsml::bindings":
    ArenaEntrant make_rule_arena_entrant(const RulePolicy&) except +
    ArenaEntrant make_model_raw_arena_entrant(
        const ActorSource&, const string&, double, bint, double, bint, const SearchProofConfig&,
    ) except +
    ArenaEntrant make_model_search_arena_entrant(const ActorSource&, const SearchConfig&) except +
    ValidationResult validate_entrant(const ArenaEntrant&) except +
    ValidationResult validate_clocked_entrant(const ArenaEntrant&) except +
    cppclass ArenaMatchupRequest:
        ArenaMatchupRequest() except +
        vector[ArenaEntrant] entrants
        uint64_t arena_root
        uint64_t start_count
        void* selected_state_stream
        uint64_t state_count
        bint privileged
        optional[ArenaClock] clock
    vector[vector[ArenaStartResult]] run_arenas(
        const string&, uint32_t, const string&, const vector[ArenaMatchupRequest]&,
        uint16_t, uint16_t,
    ) except + nogil
    vector[string] native_arena_work_fields "cppsml::bindings::arena_work_fields" () except +
    cppclass ArenaGameCounts:
        size_t choices
        size_t key_bytes
    cppclass ArenaGameColumns:
        uint64_t* start_coordinate
        uint64_t* episode_seed
        uint8_t* terminal_reason
        uint8_t* result
        uint16_t* final_prestige
        uint8_t* purchased_cards
        uint64_t* work
        int64_t* choice_offsets
        int64_t* key_offsets
        char* keys
        double* log_probability
        uint8_t* has_log_probability
    ArenaGameCounts count_arena_games(const vector[ArenaStartResult]&) except +
    void write_arena_games(const vector[ArenaStartResult]&, const ArenaGameColumns&) except + nogil

cdef extern from "cppsml/bindings/arena.hpp" namespace "cppsml::bindings":
    cppclass ArenaRowCounts:
        size_t decisions
        size_t candidates
    cppclass ArenaRowColumns:
        int64_t* game
        uint8_t* seat
        uint8_t* phase
        uint32_t* turn
        uint32_t* chosen
        double* behavior_log_probability
        float* reward
        float* entity_tokens
        uint8_t* entity_masks
        uint8_t* unknown_cards
        float* decision_context
        float* privileged_entity_tokens
        uint8_t* privileged_entity_masks
        uint8_t* privileged_unknown_cards
        int64_t* candidate_offsets
        float* candidate_action_tokens
        int64_t* entity_reference_indices
        uint8_t* eligible_nobles
        uint16_t* leader_prestige
        uint8_t* bonuses
        uint8_t* blind
        uint8_t* finishing
        uint8_t* tree_family
        uint16_t* tree_intent
        uint8_t* null_take
    ArenaRowCounts count_arena_rows(const vector[vector[ArenaStartResult]]&) except +
    void write_arena_rows(vector[vector[ArenaStartResult]]&, const ArenaRowColumns&) except + nogil


ARENA_WORK_FIELDS = _names(native_arena_work_fields())
# Names of the native `ArenaResult` and `MatchTermination` codes, indexed by code: the
# game's terminal reasons, then a bank run out in a time-controlled arena.
ARENA_RESULTS = ("loss", "draw", "win")
ARENA_TERMINAL_REASONS = ("target_score_equal_turns", "max_game_plies", "timeout")


cdef ArenaEntrant _arena_entrant(dict raw, dict actor):
    """The native entrant of a resolved policy, every other field at its default. A model
    policy plays `actor`, a published actor's `native` description; validation, which
    reads only the configuration, passes none."""
    cdef SearchProofConfig raw_proof
    cdef ActorSource source
    # Every contract but the model policies' is a rule policy.
    if raw["contract"] not in {SEARCH_POLICY_CONTRACT, RAW_POLICY_CONTRACT}:
        return make_rule_arena_entrant(_rule_policy(raw))
    if actor is not None:
        source = _actor_source(actor)
    if raw["contract"] == RAW_POLICY_CONTRACT:
        exploration = raw["exploration"]
        null_share = None if exploration is None else exploration["reference"]["null_share"]
        if raw["proof"] is not None:
            raw_proof = _search_proof_config(raw["proof"])
        return make_model_raw_arena_entrant(
            source, raw["selection"].encode("utf-8"),
            0.0 if exploration is None else exploration["floor"],
            null_share is not None, 0.0 if null_share is None else null_share,
            raw["proof"] is not None, raw_proof,
        )
    return make_model_search_arena_entrant(source, _search_config(raw["search"]))


def _validate_policy(dict policy):
    """Raise unless a resolved evaluation policy is a valid native arena player."""
    _require_valid(validate_entrant(_arena_entrant(policy, None)))


def _validate_clocked_policy(dict policy):
    """Raise unless a resolved evaluation policy can play a time-controlled arena."""
    _require_valid(validate_clocked_entrant(_arena_entrant(policy, None)))


cdef dict _arena_games(const vector[ArenaStartResult]& starts, size_t players):
    """One matchup of `players` entrants' games as typed columns written once natively
    (`write_arena_games`): `[start, rotation]` per game, per-player results `[start,
    rotation, player]`, physical-seat facts `[start, rotation, seat]`, work `[start,
    rotation, player, ARENA_WORK_FIELDS]`; every game's exposed choice keys and behavior
    log-probabilities as Arrow lists over the games in start-major order."""
    import numpy as np
    import pyarrow as pa
    cdef ArenaGameCounts counts = count_arena_games(starts)
    cdef ArenaGameColumns columns
    cdef size_t start_count = starts.size()
    games = (start_count, players)
    out = {
        "start_coordinate": np.empty(start_count, dtype=np.uint64),
        "episode_seed": np.empty(games, dtype=np.uint64),
        "terminal_reason": np.empty(games, dtype=np.uint8),
        "result": np.empty((*games, players), dtype=np.uint8),
        "final_prestige": np.empty((*games, PLAYER_COUNT), dtype=np.uint16),
        "purchased_cards": np.empty((*games, PLAYER_COUNT), dtype=np.uint8),
        "work": np.empty((*games, players, len(ARENA_WORK_FIELDS)), dtype=np.uint64),
    }
    choice_offsets = np.empty(start_count * players + 1, dtype=np.int64)
    key_offsets = np.empty(counts.choices + 1, dtype=np.int64)
    keys = np.empty(counts.key_bytes, dtype=np.uint8)
    log_probability = np.empty(counts.choices, dtype=np.float64)
    has_log_probability = np.empty(counts.choices, dtype=np.bool_)
    columns.start_coordinate = <uint64_t*>_data(out["start_coordinate"])
    columns.episode_seed = <uint64_t*>_data(out["episode_seed"])
    columns.terminal_reason = <uint8_t*>_data(out["terminal_reason"])
    columns.result = <uint8_t*>_data(out["result"])
    columns.final_prestige = <uint16_t*>_data(out["final_prestige"])
    columns.purchased_cards = <uint8_t*>_data(out["purchased_cards"])
    columns.work = <uint64_t*>_data(out["work"])
    columns.choice_offsets = <int64_t*>_data(choice_offsets)
    columns.key_offsets = <int64_t*>_data(key_offsets)
    columns.keys = <char*>_data(keys)
    columns.log_probability = <double*>_data(log_probability)
    columns.has_log_probability = <uint8_t*>_data(has_log_probability)
    with nogil:
        write_arena_games(starts, columns)
    out["choices"] = pa.LargeListArray.from_arrays(
        choice_offsets,
        pa.LargeStringArray.from_buffers(
            counts.choices, pa.py_buffer(key_offsets), pa.py_buffer(keys)
        ),
    )
    out["choice_log_probabilities"] = pa.LargeListArray.from_arrays(
        choice_offsets, pa.array(log_probability, mask=~has_log_probability)
    )
    return out


cdef dict _arena_rows(vector[vector[ArenaStartResult]]& matchups, bint privileged):
    """The recorded rows of a run's matchups as one set of NumPy columns, each written once
    natively (the native trajectories are released as they are copied)."""
    import numpy as np
    cdef ArenaRowCounts counts = count_arena_rows(matchups)
    cdef ArenaRowColumns columns
    layout = dict(EAT_LAYOUT)
    decisions, candidates = counts.decisions, counts.candidates
    entities, width = layout["entity_count"], layout["entity_width"]
    view_shapes = {
        "entity_tokens": ((decisions, entities, width), np.float32),
        "entity_masks": ((decisions, entities), np.bool_),
        "unknown_cards": ((decisions, layout["card_count"]), np.bool_),
    }
    out = {name: np.empty(shape, dtype=dtype) for name, (shape, dtype) in {
        **view_shapes,
        "game": ((decisions,), np.int64),
        "seat": ((decisions,), np.uint8),
        "phase": ((decisions,), np.uint8),
        "turn": ((decisions,), np.uint32),
        "chosen": ((decisions,), np.uint32),
        "behavior_logp": ((decisions,), np.float64),
        "reward": ((decisions,), np.float32),
        "decision_context": ((decisions, layout["decision_context_width"]), np.float32),
        "candidate_offsets": ((decisions + 1,), np.int64),
        "candidate_action_tokens": ((candidates, layout["candidate_width"]), np.float32),
        "entity_reference_indices": ((candidates, layout["reference_width"]), np.int64),
        "eligible_nobles": ((candidates, layout["visible_noble_count"]), np.bool_),
        "leader_prestige": ((decisions,), np.uint16),
        "bonuses": ((decisions,), np.uint8),
        "blind": ((candidates,), np.bool_),
        "finishing": ((candidates,), np.bool_),
        "tree_family": ((candidates,), np.uint8),
        "tree_intent": ((candidates,), np.uint16),
        "null_take": ((candidates,), np.bool_),
    }.items()}
    hidden = (
        {name: np.empty(shape, dtype=dtype) for name, (shape, dtype) in view_shapes.items()}
        if privileged else None
    )
    columns.game = <int64_t*>_data(out["game"])
    columns.seat = <uint8_t*>_data(out["seat"])
    columns.phase = <uint8_t*>_data(out["phase"])
    columns.turn = <uint32_t*>_data(out["turn"])
    columns.chosen = <uint32_t*>_data(out["chosen"])
    columns.behavior_log_probability = <double*>_data(out["behavior_logp"])
    columns.reward = <float*>_data(out["reward"])
    columns.entity_tokens = <float*>_data(out["entity_tokens"])
    columns.entity_masks = <uint8_t*>_data(out["entity_masks"])
    columns.unknown_cards = <uint8_t*>_data(out["unknown_cards"])
    columns.decision_context = <float*>_data(out["decision_context"])
    columns.candidate_offsets = <int64_t*>_data(out["candidate_offsets"])
    columns.candidate_action_tokens = <float*>_data(out["candidate_action_tokens"])
    columns.entity_reference_indices = <int64_t*>_data(out["entity_reference_indices"])
    columns.eligible_nobles = <uint8_t*>_data(out["eligible_nobles"])
    columns.leader_prestige = <uint16_t*>_data(out["leader_prestige"])
    columns.bonuses = <uint8_t*>_data(out["bonuses"])
    columns.blind = <uint8_t*>_data(out["blind"])
    columns.finishing = <uint8_t*>_data(out["finishing"])
    columns.tree_family = <uint8_t*>_data(out["tree_family"])
    columns.tree_intent = <uint16_t*>_data(out["tree_intent"])
    columns.null_take = <uint8_t*>_data(out["null_take"])
    if hidden is not None:
        columns.privileged_entity_tokens = <float*>_data(hidden["entity_tokens"])
        columns.privileged_entity_masks = <uint8_t*>_data(hidden["entity_masks"])
        columns.privileged_unknown_cards = <uint8_t*>_data(hidden["unknown_cards"])
    with nogil:
        write_arena_rows(matchups, columns)
    out["privileged"] = hidden
    return out


def _run_arenas(
    str catalog_path,
    uint32_t max_game_plies,
    str runtime_library_path,
    list matchups,
    concurrent_games,
    parallel_workers,
):
    """Run native arenas, every matchup over one set of workers, each start in every seat
    rotation.

    Each matchup is a dict: `entrants`, one per seat, each a dict of `policy` (a resolved
    policy), `actor` (a model player's published actor as its `native` description, `None`
    for a rule player), `leaf_batch` (simulations a searched player descends per evaluator
    call), `record` (whether its decisions return as training rows) and `allocation` (its
    resolved time allocation, `None` for the default); `arena_root`, `start_count`, a
    `selected_state_reader` (`None` plays initial setups, otherwise the `arena-start`
    selection from a population of `state_count`), `privileged`, and `time_control`
    (`None`, or a resolved clock: `kind`, the `milliseconds` each player is allowed, and
    `simulated`, `None` for the host's time or resolved per-work costs). Returns every
    matchup's games as typed columns (`_arena_games`) and the run's recorded rows as one set
    of columns (`None` when nothing is recorded).
    """
    cdef vector[ArenaMatchupRequest] requests
    cdef ArenaMatchupRequest request
    cdef ArenaEntrant entrant
    cdef ArenaClock clock
    cdef vector[vector[ArenaStartResult]] results
    cdef bytes catalog_bytes = catalog_path.encode("utf-8")
    cdef bytes library_bytes = runtime_library_path.encode("utf-8")
    cdef string native_catalog = catalog_bytes
    cdef string native_library = library_bytes
    cdef uint16_t native_concurrent
    cdef uint16_t native_workers
    cdef size_t index

    if not 0 < concurrent_games <= 0xffff:
        raise ValueError("concurrent_games must be a positive uint16")
    if not 0 < parallel_workers <= 0xffff:
        raise ValueError("parallel_workers must be a positive uint16")
    # The streams' capsules stay referenced until native play has consumed them.
    capsules = []
    for matchup in matchups:
        if not 0 <= matchup["arena_root"] <= 0xffffffffffffffff:
            raise ValueError("arena_root must be a uint64")
        if not 0 < matchup["start_count"] <= 0xffffffffffffffff:
            raise ValueError("start_count must be a positive uint64")
        request.entrants.clear()
        for described in matchup["entrants"]:
            entrant = _arena_entrant(described["policy"], described["actor"])
            entrant.leaf_batch = described["leaf_batch"]
            entrant.recorded = described["record"]
            if described["allocation"] is not None:
                entrant.allocation = _time_allocation(described["allocation"])
            request.entrants.push_back(entrant)
        request.arena_root = matchup["arena_root"]
        request.start_count = matchup["start_count"]
        request.selected_state_stream = NULL
        request.state_count = 0
        reader = matchup["selected_state_reader"]
        if reader is not None:
            if not 0 < matchup["state_count"] <= 0xffffffffffffffff:
                raise ValueError("state_count must be a positive uint64")
            capsules.append(reader.__arrow_c_stream__())
            request.selected_state_stream = _stream_pointer(capsules[-1], "selected_state_reader")
            request.state_count = matchup["state_count"]
        request.privileged = matchup["privileged"]
        request.clock.reset()
        time_control = matchup["time_control"]
        if time_control is not None:
            clock.control = _time_control(
                time_control["kind"],
                (time_control["milliseconds"],) * len(matchup["entrants"]),
            )
            clock.simulated.reset()
            if time_control["simulated"] is not None:
                clock.simulated = optional[SimulatedTime](_simulated_time(time_control["simulated"]))
            request.clock = optional[ArenaClock](clock)
        requests.push_back(request)
    recorded = [m for m in matchups if any(e["record"] for e in m["entrants"])]
    privileged = {bool(m["privileged"]) for m in recorded}
    if len(privileged) > 1:
        raise ValueError("recorded matchups disagree on the privileged view")
    native_concurrent, native_workers = concurrent_games, parallel_workers
    # Native play holds no Python state: other Python threads run meanwhile.
    with nogil:
        results = run_arenas(
            native_catalog, max_game_plies, native_library, requests,
            native_concurrent, native_workers,
        )
    games = [
        _arena_games(results[index], len(matchups[index]["entrants"]))
        for index in range(results.size())
    ]
    rows = _arena_rows(results, privileged == {True}) if recorded else None
    return games, rows
