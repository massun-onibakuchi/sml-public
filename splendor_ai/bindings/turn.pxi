from splendor_game.engine cimport Episode, Clock, NativeCatalog, NativeTurnEpisode

cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass SearchStop:
        void request() noexcept

cdef extern from "cppsml/play/turn.hpp" namespace "cppsml":
    cppclass TurnFeatures:
        vector[float] entity_tokens
        vector[uint8_t] entity_masks
        vector[uint8_t] unknown_cards
        vector[float] pool_card_tokens
        vector[float] decision_context
        vector[float] candidate_action_tokens
        vector[int64_t] entity_reference_indices
        vector[uint8_t] eligible_nobles
    cppclass TurnSearchRoot:
        pass
    cppclass TurnSearchReport:
        size_t selected_index
        vector[uint64_t] visit_counts
        vector[double] policy_target
        vector[optional[double]] mean_action_values
        float root_evaluator_value
        float root_value
        uint32_t completed_simulations
        bint reused_tree
    TurnFeatures turn_features(const NativeTurnEpisode&, bint) except +
    vector[double] turn_exploration_law(const NativeTurnEpisode&, const StageReference&) except +
    cppclass NativeTurnSearchPlayer "cppsml::TurnSearchPlayer":
        NativeTurnSearchPlayer(
            const string&, uint32_t, const ActorSource&, const string&, const SearchConfig&,
            uint32_t) except +
        TurnSearchReport search(
            const TurnSearchRoot&, const SearchStop&, uint32_t, SearchLimit*) except + nogil
        void warm(const TurnSearchRoot&) except + nogil
        const NativeCatalog& catalog()
    string report_summary(
        const TurnSearchReport&, const TurnSearchRoot&, uint8_t, const NativeCatalog&) except +
    uint64_t root_visits(const TurnSearchReport&)

cdef extern from *:
    """
    static cppsml::TurnSearchRoot* sml_new_search_root(
        const splendor::TurnEpisode& episode) {
        return new cppsml::TurnSearchRoot(cppsml::turn_search_root(episode));
    }
    """
    TurnSearchRoot* sml_new_search_root(const NativeTurnEpisode&) except +

cdef object _turn_features(const TurnFeatures& row):
    """One decision's `sml-eat-semantic-v5` tensors as a batch row."""
    import numpy as np
    layout = dict(EAT_LAYOUT)
    count = row.candidate_action_tokens.size() // layout["candidate_width"]
    return {
        "entity_tokens": _row_array(
            row.entity_tokens.data(), row.entity_tokens.size(), np.float32,
            (layout["entity_count"], layout["entity_width"])),
        "entity_masks": _row_array(
            row.entity_masks.data(), row.entity_masks.size(), np.bool_,
            (row.entity_masks.size(),)),
        "unknown_cards": _row_array(
            row.unknown_cards.data(), row.unknown_cards.size(), np.bool_,
            (layout["card_count"],)),
        "pool_card_tokens": _row_array(
            row.pool_card_tokens.data(), row.pool_card_tokens.size(), np.float32,
            (layout["card_count"], layout["entity_width"])),
        "decision_context": _row_array(
            row.decision_context.data(), row.decision_context.size(), np.float32,
            (row.decision_context.size(),)),
        "candidate_action_tokens": _row_array(
            row.candidate_action_tokens.data(), row.candidate_action_tokens.size(),
            np.float32, (count, layout["candidate_width"])),
        "entity_reference_indices": _row_array(
            row.entity_reference_indices.data(), row.entity_reference_indices.size(),
            np.int64, (count, layout["reference_width"])),
        "eligible_nobles": _row_array(
            row.eligible_nobles.data(), row.eligible_nobles.size(), np.bool_,
            (count, layout["visible_noble_count"])),
    }

cdef class AnalysisEpisode(Episode):
    """AI feature and search adapters over an independently owned native game."""

    def features(self):
        """The decision's `sml-eat-semantic-v5` tensors for one batch row."""
        return _turn_features(turn_features(self._episode[0], False))

    def privileged_features(self):
        """The decision's tensors as a training-time critic may see them: every seat's
        concealed reserve identified, the unknown pool reduced to the physical deck.
        Never a policy's input."""
        return _turn_features(turn_features(self._episode[0], True))

    def exploration_law(self, null_share=None):
        """The actor-view exploration law q under the stage reference with `null_share`,
        aligned with `choices()`."""
        import numpy as np
        cdef vector[double] law = turn_exploration_law(
            self._episode[0], _stage_reference_of(null_share))
        return _row_array(law.data(), law.size(), np.float64)

cdef class _TurnSearchRoot:
    cdef TurnSearchRoot* _root

    def __cinit__(self):
        self._root = NULL

    def __dealloc__(self):
        if self._root != NULL:
            del self._root


def search_root(Episode episode not None):
    """Detach the actor's native view without passing game data through Python."""
    cdef _TurnSearchRoot root = _TurnSearchRoot.__new__(_TurnSearchRoot)
    root._root = sml_new_search_root(episode._episode[0])
    return root


cdef class _SearchStop:
    """Ends one open-ended search; `request` is safe from any thread."""

    cdef SearchStop* _stop

    def __cinit__(self):
        self._stop = new SearchStop()

    def __dealloc__(self):
        del self._stop

    def request(self):
        self._stop.request()

# Why a `_TurnTimer` ended its decision's search, by native `TurnTimerEnd` code.
_TURN_TIMER_ENDS = (None, "budget", "settled", "resolved")


cdef class _TurnTimer:
    """One clocked decision's native search limit (`cppsml::TurnTimer`), built from the
    running clock at `now_ms` when the decision's search starts: it ends the search by
    the default time allocation and serves every search slice over that decision."""

    cdef TurnTimer* _timer

    def __cinit__(self, Clock clock not None, double now_ms):
        self._timer = new TurnTimer(TimeAllocation(), clock._clock[0], now_ms)

    def __dealloc__(self):
        del self._timer

    def end(self):
        """Why the timer ended the search: `budget`, `settled`, `resolved`, or `None`
        while it has not."""
        return _TURN_TIMER_ENDS[sml_turn_timer_end(self._timer[0])]


cdef class _TurnSearchPlayer:
    """A published actor searching detached native decisions, one search at a time.

    Each search is open-ended: it runs without the GIL until its stop is requested or
    its timer, if any, ends it, and its root can produce a result, or until the root's
    aggregate visits reach the limit. The tree is kept, and the next search re-roots into
    it; a search whose root is not in the kept tree (`reused_tree` false) draws as a newly
    constructed player's would. `leaf_batch` simulations descend per evaluator call
    (search spec, leaf batches). `actor` is the actor's `native` description.
    """

    cdef NativeTurnSearchPlayer* _player

    def __cinit__(self, str catalog_path, uint32_t max_game_plies, dict actor,
                  str runtime_library_path, dict search, uint32_t leaf_batch):
        cdef SearchConfig config = _search_config(search)
        self._player = new NativeTurnSearchPlayer(
            catalog_path.encode("utf-8"), max_game_plies, _actor_source(actor),
            runtime_library_path.encode("utf-8"), config, leaf_batch)

    def __dealloc__(self):
        del self._player

    def warm(self, _TurnSearchRoot root not None):
        """Evaluate `root` once outside any search: the model's first evaluation builds
        its session, which a clocked match pays for before its clock runs."""
        if root._root == NULL:
            raise ValueError("search_root must create the root")
        with nogil:
            self._player.warm(root._root[0])

    def search(self, _TurnSearchRoot root not None, _SearchStop stop not None,
               uint32_t root_visit_limit, uint8_t seat, _TurnTimer timer=None):
        """One slice: its report for display in `seat`'s perspective as JSON text
        (`report_summary`), the simulations it completed, the root's aggregate visits and
        the selected choice index."""
        if root._root == NULL:
            raise ValueError("search_root must create the root")
        cdef TurnSearchReport report
        cdef SearchLimit* limit = NULL
        if timer is not None:
            limit = timer._timer
        with nogil:
            report = self._player.search(
                root._root[0], stop._stop[0], root_visit_limit, limit)
        summary = report_summary(report, root._root[0], seat, self._player.catalog()).decode("utf-8")
        return summary, report.completed_simulations, root_visits(report), report.selected_index
