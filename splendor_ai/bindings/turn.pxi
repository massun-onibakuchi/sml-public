from splendor_game.engine cimport Episode, Clock, NativeCatalog, NativeTurnEpisode

cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass SearchStop:
        void request() noexcept

cdef extern from "cppsml/play/turn.hpp" namespace "cppsml":
    cppclass TurnSearchRoot:
        pass
    cppclass TurnSearchReport:
        size_t selected_index
        float root_evaluator_value
        float root_value
        uint32_t completed_simulations
        bint reused_tree
    string report_summary(
        const TurnSearchReport&, const TurnSearchRoot&, uint8_t, const NativeCatalog&) except +
    uint64_t root_visits(const TurnSearchReport&)

cdef extern from "cppsml/play/turn_player.hpp" namespace "cppsml":
    cppclass NativeTurnSearchPlayer "cppsml::TurnSearchPlayer":
        NativeTurnSearchPlayer(
            const string&, uint32_t, uint8_t, const ActorSource&, const string&,
            const SearchConfig&, const optional[SearchBeliefConfig]&, uint32_t) except +
        TurnSearchReport search(
            const TurnSearchRoot&, const SearchStop&, uint32_t, SearchLimit*) except + nogil
        void warm(const TurnSearchRoot&) except + nogil
        const NativeCatalog& catalog()

cdef extern from *:
    """
    #include "cppsml/eat/features.hpp"
    #include "cppsml/policy/action_law.hpp"
    #include "splendor/action_tree.hpp"
    #include <algorithm>
    #include <stdexcept>

    static cppsml::TurnSearchRoot* sml_new_search_root(
        const splendor::TurnEpisode& episode) {
        return new cppsml::TurnSearchRoot(cppsml::turn_search_root(episode));
    }

    static std::size_t sml_turn_choice_count(const splendor::TurnEpisode& episode) {
        if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
        return episode.legal_choices().size();
    }

    static void sml_write_turn_features(
        const splendor::TurnEpisode& episode, bool privileged,
        float* entity_tokens, std::uint8_t* entity_masks, std::uint8_t* unknown_cards,
        float* pool_card_tokens, float* decision_context, float* candidate_tokens,
        std::int64_t* reference_indices, std::uint8_t* eligible_nobles) {
        if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
        cppsml::EatFeatureRow row;
        const splendor::PlayerView view = privileged
            ? splendor::reveal(episode.world())
            : episode.view(episode.current_player());
        const auto& choices = episode.legal_choices();
        cppsml::extract_eat_features(
            view, choices, episode.max_game_plies(), episode.catalog(), row);
        for (std::size_t entity = 0; entity < cppsml::kEatEntityCount; ++entity) {
            entity_tokens = std::copy(
                row.entity_tokens[entity].begin(), row.entity_tokens[entity].end(), entity_tokens);
            entity_masks[entity] = row.entity_masks[entity] ? 1 : 0;
        }
        for (std::size_t card = 0; card < splendor::kCardCount; ++card) {
            unknown_cards[card] = row.unknown_cards[card] ? 1 : 0;
        }
        for (const auto& card : cppsml::eat_pool_card_tokens(episode.catalog())) {
            pool_card_tokens = std::copy(card.begin(), card.end(), pool_card_tokens);
        }
        std::copy(row.decision_context.begin(), row.decision_context.end(), decision_context);
        for (std::size_t index = 0; index < choices.size(); ++index) {
            candidate_tokens = std::copy(
                row.candidate_action_tokens[index].begin(),
                row.candidate_action_tokens[index].end(), candidate_tokens);
            reference_indices = std::copy(
                row.entity_reference_indices[index].begin(),
                row.entity_reference_indices[index].end(), reference_indices);
            for (const bool eligible : row.eligible_nobles[index]) {
                *eligible_nobles++ = eligible ? 1 : 0;
            }
        }
    }

    static void sml_write_turn_exploration_law(
        const splendor::TurnEpisode& episode, const cppsml::StageReference& reference,
        double* out) {
        if (episode.is_terminal()) throw std::logic_error("a finished episode has no decision");
        const std::vector<double> law = cppsml::exploration_law(
            splendor::action_tree(episode.legal_choices()), reference);
        std::copy(law.begin(), law.end(), out);
    }
    """
    TurnSearchRoot* sml_new_search_root(const NativeTurnEpisode&) except +
    size_t sml_turn_choice_count(const NativeTurnEpisode&) except +
    void sml_write_turn_features(
        const NativeTurnEpisode&, bint,
        float*, uint8_t*, uint8_t*, float*, float*, float*, int64_t*, uint8_t*,
    ) except + nogil
    void sml_write_turn_exploration_law(
        const NativeTurnEpisode&, const StageReference&, double*,
    ) except + nogil


cdef dict _turn_features(const NativeTurnEpisode& episode, bint privileged):
    cdef size_t count = sml_turn_choice_count(episode)
    layout = _EAT_LAYOUT
    out = {
        "entity_tokens": np.empty(
            (layout["entity_count"], layout["entity_width"]), dtype=np.float32
        ),
        "entity_masks": np.empty(layout["entity_count"], dtype=np.bool_),
        "unknown_cards": np.empty(layout["card_count"], dtype=np.bool_),
        "pool_card_tokens": np.empty(
            (layout["card_count"], layout["entity_width"]), dtype=np.float32
        ),
        "decision_context": np.empty(layout["decision_context_width"], dtype=np.float32),
        "candidate_action_tokens": np.empty(
            (count, layout["candidate_width"]), dtype=np.float32
        ),
        "entity_reference_indices": np.empty(
            (count, layout["reference_width"]), dtype=np.int64
        ),
        "eligible_nobles": np.empty(
            (count, layout["visible_noble_count"]), dtype=np.bool_
        ),
    }
    cdef float* entity_tokens = <float*>_data(out["entity_tokens"])
    cdef uint8_t* entity_masks = <uint8_t*>_data(out["entity_masks"])
    cdef uint8_t* unknown_cards = <uint8_t*>_data(out["unknown_cards"])
    cdef float* pool_card_tokens = <float*>_data(out["pool_card_tokens"])
    cdef float* decision_context = <float*>_data(out["decision_context"])
    cdef float* candidate_tokens = <float*>_data(out["candidate_action_tokens"])
    cdef int64_t* reference_indices = <int64_t*>_data(out["entity_reference_indices"])
    cdef uint8_t* eligible_nobles = <uint8_t*>_data(out["eligible_nobles"])
    with nogil:
        sml_write_turn_features(
            episode, privileged, entity_tokens, entity_masks, unknown_cards,
            pool_card_tokens, decision_context, candidate_tokens, reference_indices,
            eligible_nobles,
        )
    return out


cdef class AnalysisEpisode(Episode):
    def features(self):
        """`sml-eat-semantic-v5` tensors for one batch row."""
        return _turn_features(self._episode[0], False)

    def privileged_features(self):
        """Critic-only, never a policy input: concealed reserves revealed, unknown pool is the deck."""
        return _turn_features(self._episode[0], True)

    def exploration_law(self, null_share=None):
        """Actor-view exploration law q, aligned with `choices()`."""
        cdef size_t count = sml_turn_choice_count(self._episode[0])
        cdef StageReference reference = _stage_reference_of(null_share)
        out = np.empty(count, dtype=np.float64)
        cdef double* out_ptr = <double*>_data(out)
        with nogil:
            sml_write_turn_exploration_law(self._episode[0], reference, out_ptr)
        return out

cdef class _TurnSearchRoot:
    cdef TurnSearchRoot* _root

    def __cinit__(self):
        self._root = NULL

    def __dealloc__(self):
        if self._root != NULL:
            del self._root


def search_root(Episode episode not None):
    """Detach the actor's view natively."""
    cdef _TurnSearchRoot root = _TurnSearchRoot.__new__(_TurnSearchRoot)
    root._root = sml_new_search_root(episode._episode[0])
    return root


cdef class _SearchStop:
    """`request` is thread-safe."""

    cdef SearchStop* _stop

    def __cinit__(self):
        self._stop = new SearchStop()

    def __dealloc__(self):
        del self._stop

    def request(self):
        self._stop.request()

_TURN_TIMER_ENDS = (None, "budget", "settled", "resolved")


cdef class _TurnTimer:
    """Search limit from the clock at `now_ms`, shared by the decision's slices."""

    cdef TurnTimer* _timer

    def __cinit__(self, Clock clock not None, double now_ms):
        self._timer = new TurnTimer(TimeAllocation(), clock._clock[0], now_ms)

    def __dealloc__(self):
        del self._timer

    def end(self):
        """`budget`, `settled`, `resolved`, or `None` while running."""
        return _TURN_TIMER_ENDS[sml_turn_timer_end(self._timer[0])]


cdef class _TurnSearchPlayer:
    """One seat's searches of detached decisions without the GIL until stopped, timed out, or
    at the visit limit; keeps the tree and, with a `belief`, its posterior over other seats'
    concealed reserves. A root outside the tree (`reused_tree` false) draws as a fresh player."""

    cdef NativeTurnSearchPlayer* _player

    def __cinit__(self, str catalog_path, uint32_t max_game_plies, uint8_t seat, dict actor,
                  str runtime_library_path, dict search, object belief, uint32_t leaf_batch):
        cdef SearchConfig config = _search_config(search)
        cdef optional[SearchBeliefConfig] native_belief = _search_belief(belief)
        self._player = new NativeTurnSearchPlayer(
            catalog_path.encode("utf-8"), max_game_plies, seat, _actor_source(actor),
            runtime_library_path.encode("utf-8"), config, native_belief, leaf_batch)

    def __dealloc__(self):
        del self._player

    def warm(self, _TurnSearchRoot root not None):
        """Build the model session before a clocked match's clock runs."""
        if root._root == NULL:
            raise ValueError("search_root must create the root")
        with nogil:
            self._player.warm(root._root[0])

    def search(self, _TurnSearchRoot root not None, _SearchStop stop not None,
               uint32_t root_visit_limit, uint8_t seat, _TurnTimer timer=None):
        """Run one slice; returns (`seat`-perspective JSON `report_summary`, completed
        simulations, root visits, selected choice index)."""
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
