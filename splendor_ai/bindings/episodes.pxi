cdef extern from "cppsml/episode/supervised.hpp" namespace "cppsml":
    cppclass SupervisedTeacher:
        TeacherConfig config
        uint16_t index
    cppclass SupervisedMatchup:
        vector[SupervisedTeacher] teachers
        uint64_t group_count
    cppclass GroupWindow:
        uint64_t begin
        uint64_t count


cdef extern from "cppsml/arrow/supervised.hpp" namespace "cppsml::arrow":
    ArrowStreamPair generate_supervised_arrow(
        const string& catalog_path,
        uint32_t max_game_plies,
        uint64_t execution_root,
        const vector[SupervisedMatchup]& matchups,
        GroupWindow window,
        void* selected_state_stream,
        uint64_t state_count,
    ) except +


cdef extern from "cppsml/episode/self_play.hpp" namespace "cppsml":
    cppclass PlayoutCap:
        pass
    cppclass SelfPlayExecution:
        uint16_t concurrent_games
        uint16_t parallel_workers
        bint defer_world_policy

cdef extern from *:
    """
    #include "cppsml/episode/self_play.hpp"
    static std::optional<cppsml::PlayoutCap> sml_playout_cap(const std::string& text) {
        return cppsml::parse_playout_cap(splendor::Json::parse(text));
    }
    static std::string sml_resolve_playout_cap(const std::string& cap, const std::string& search) {
        const std::optional<cppsml::PlayoutCap> parsed = sml_playout_cap(cap);
        if (parsed) {
            const cppsml::ValidationResult result = cppsml::validate_playout_cap(
                cppsml::parse_search_config(splendor::Json::parse(search)), *parsed);
            if (!result.valid) throw std::invalid_argument(result.message);
        }
        return cppsml::playout_cap_json(parsed).dump();
    }
    """
    optional[PlayoutCap] sml_playout_cap(const string&) except +
    string sml_resolve_playout_cap(const string&, const string&) except +

cdef extern from "cppsml/arrow/self_play.hpp" namespace "cppsml::arrow":
    void* search_states_arrow(
        void*, const uint64_t*, size_t, const string&, uint32_t,
        const ActorSource&, const string&, const SearchConfig&,
        uint64_t, uint16_t, const float*,
    ) except + nogil
    ArrowStreamPair generate_self_play_arrow(
        const string& catalog_path,
        uint32_t max_game_plies,
        const ActorSource& generator,
        const string& runtime_library_path,
        const SearchConfig& search_config,
        const optional[PlayoutCap]& playout_cap,
        const optional[SearchBeliefConfig]& belief,
        uint64_t execution_root,
        uint64_t group_count,
        void* selected_state_stream,
        uint64_t state_count,
        const string& start_domain,
        SelfPlayExecution execution,
    ) except +


def _resolve_playout_cap(object playout_cap, object search):
    """Null or the canonical playout cap, validated against its full search."""
    return _json.loads(sml_resolve_playout_cap(_json_text(playout_cap), _json_text(search)))


def _generate_supervised_arrow(
    str catalog_path,
    uint32_t max_game_plies,
    execution_root,
    list matchups,
    group_begin,
    group_count,
    selected_state_reader,
    state_count,
):
    """One group window's episode and decision RecordBatchReaders. A matchup is
    `teachers` (one per seat: resolved `config`, source `index`) and `group_count`; a
    `None` reader plays initial setups, else selects from `state_count` states."""
    cdef vector[SupervisedMatchup] native_matchups
    cdef SupervisedMatchup native_matchup
    cdef SupervisedTeacher native_teacher
    cdef ArrowStreamPair streams
    cdef GroupWindow window
    cdef string native_path = catalog_path.encode("utf-8")
    cdef void* input_stream = NULL

    if not 0 <= execution_root <= 0xffffffffffffffff:
        raise ValueError("execution_root must be a uint64")
    if not 0 <= group_begin <= 0xffffffffffffffff:
        raise ValueError("group_begin must be a uint64")
    if not 0 < group_count <= 0xffffffffffffffff:
        raise ValueError("group_count must be a positive uint64")

    for matchup in matchups:
        if set(matchup) != {"teachers", "group_count"}:
            raise ValueError("native supervised matchup fields are invalid")
        native_matchup.teachers.clear()
        for teacher in matchup["teachers"]:
            native_teacher.config = sml_teacher_config(_json_text(teacher["config"]))
            native_teacher.index = teacher["index"]
            native_matchup.teachers.push_back(native_teacher)
        native_matchup.group_count = matchup["group_count"]
        native_matchups.push_back(native_matchup)

    if selected_state_reader is not None:
        if not 0 < state_count <= 0xffffffffffffffff:
            raise ValueError("state_count must be a positive uint64")
        input_capsule = selected_state_reader.__arrow_c_stream__()
        input_stream = _stream_pointer(input_capsule, "selected_state_reader")
    window.begin = <uint64_t>group_begin
    window.count = <uint64_t>group_count
    streams = generate_supervised_arrow(
        native_path,
        max_game_plies,
        <uint64_t>execution_root,
        native_matchups,
        window,
        input_stream,
        <uint64_t>state_count,
    )
    return _export_stream_pair(streams.episodes, streams.decisions)


def _generate_self_play_arrow(
    str catalog_path,
    uint32_t max_game_plies,
    dict generator,
    str runtime_library_path,
    dict search,
    playout_cap,
    belief,
    execution_root,
    group_count,
    selected_state_reader,
    state_count,
    str start_domain,
    concurrent_games,
    parallel_workers,
    bint defer_world_policy,
):
    """Search self-play episode and decision streams, `generator` in both seats. A `None`
    reader plays initial setups, else `start_domain` (`group-start` samples, `fork-start`
    takes each fork once) selects from `state_count`; `belief` is null or resolved."""
    cdef ArrowStreamPair streams
    cdef string native_catalog = catalog_path.encode("utf-8")
    cdef ActorSource native_generator = _actor_source(generator)
    cdef string native_library = runtime_library_path.encode("utf-8")
    cdef string native_domain = start_domain.encode("utf-8")
    cdef void* input_stream = NULL
    if not 0 <= execution_root <= 0xffffffffffffffff:
        raise ValueError("execution_root must be a uint64")
    if not 0 < group_count <= 0xffffffffffffffff:
        raise ValueError("group_count must be a positive uint64")
    if not 0 < concurrent_games <= 0xffff:
        raise ValueError("concurrent_games must be a positive uint16")
    if not 0 < parallel_workers <= 0xffff:
        raise ValueError("parallel_workers must be a positive uint16")
    if selected_state_reader is not None:
        if not 0 < state_count <= 0xffffffffffffffff:
            raise ValueError("state_count must be a positive uint64")
        input_capsule = selected_state_reader.__arrow_c_stream__()
        input_stream = _stream_pointer(input_capsule, "selected_state_reader")
    cdef SelfPlayExecution execution
    execution.concurrent_games = concurrent_games
    execution.parallel_workers = parallel_workers
    execution.defer_world_policy = defer_world_policy
    streams = generate_self_play_arrow(
        native_catalog, max_game_plies, native_generator, native_library,
        _search_config(search), sml_playout_cap(_json_text(playout_cap)), _search_belief(belief),
        execution_root, group_count, input_stream, state_count, native_domain,
        execution,
    )
    return _export_stream_pair(streams.episodes, streams.decisions)


def _search_states_arrow(state_reader, const uint64_t[::1] coordinates, str catalog_path,
                         uint32_t max_game_plies, dict actor, str runtime_library_path,
                         dict search, uint64_t execution_root, uint16_t concurrent_roots=32,
                         beliefs=None):
    """Detached target rows from one native search batch over supplied states.
    `coordinates`: contiguous uint64, read in place. Refuses staged-law actors (targets
    train the leaf law). `beliefs`: float32 `[roots, opponents, reserve slots, cards]`
    weights over opponents' concealed reserves (all zero: uniform)."""
    cdef SearchConfig config = _search_config(search)
    cdef string catalog = catalog_path.encode("utf-8")
    cdef ActorSource source = _actor_source(actor)
    cdef string library = runtime_library_path.encode("utf-8")
    cdef const float* weights = NULL
    cdef cnp.ndarray belief_array
    if coordinates.shape[0] == 0:
        raise ValueError("selected start coordinates are empty")
    if beliefs is not None:
        layout = _EAT_LAYOUT
        belief_array = np.ascontiguousarray(beliefs, dtype=np.float32)
        if belief_array.ndim != 4 or belief_array.shape[0] != coordinates.shape[0] \
                or belief_array.shape[1] != PLAYER_COUNT - 1 \
                or belief_array.shape[2] != layout["reserve_slots_per_player"] \
                or belief_array.shape[3] != layout["card_count"]:
            raise ValueError("beliefs must be [roots, opponents, reserve slots, cards]")
        weights = <const float*>_data(belief_array)
    capsule = state_reader.__arrow_c_stream__()
    cdef void* input_stream = _stream_pointer(capsule, "state_reader")
    cdef void* output
    with nogil:
        output = search_states_arrow(input_stream, &coordinates[0],
            coordinates.shape[0], catalog, max_game_plies, source, library, config,
            execution_root, concurrent_roots, weights)
    return _export_stream(output)
