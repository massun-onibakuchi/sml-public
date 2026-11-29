cdef extern from "cppsml/search/search.hpp" namespace "cppsml":
    cppclass PuctRootNoise:
        double alpha
        double epsilon
    cppclass PuctOpeningMoveSelection:
        uint32_t turns
        double temperature
    cppclass PuctMoveSelection:
        double temperature
        optional[PuctOpeningMoveSelection] opening
    cppclass PuctCleanupAllocation:
        uint32_t minimum_visits
        uint32_t additional_simulations
    cppclass SearchProofConfig:
        uint32_t horizon_turns
        uint32_t root_node_budget
        uint32_t entry_node_budget
    cppclass PuctPriorOpening:
        uint32_t before_game_ply
        double temperature
    cppclass PuctSearchConfig:
        uint32_t simulation_budget
        double c_puct
        double prior_temperature
        optional[PuctPriorOpening] prior_opening
        double fpu_reduction
        optional[PuctRootNoise] root_noise
        PuctMoveSelection move_selection
        bint reuse_tree
        optional[PuctCleanupAllocation] cleanup
        uint32_t model_simulations
        optional[SearchProofConfig] proof
    cppclass GumbelSearchConfig:
        uint32_t simulation_budget
        uint16_t max_considered_candidates
        double improvement_scale
        bint reuse_tree
        uint32_t model_simulations
        optional[SearchProofConfig] proof
    cppclass SearchConfig:
        SearchConfig()
        SearchConfig(PuctSearchConfig)
        SearchConfig(GumbelSearchConfig)
    ValidationResult validate_search_config(const SearchConfig&) except +


cdef SearchProofConfig _search_proof_config(dict raw):
    cdef SearchProofConfig config
    config.horizon_turns = raw["horizon_turns"]
    config.root_node_budget = raw["root_node_budget"]
    config.entry_node_budget = raw["entry_node_budget"]
    return config


cdef PuctSearchConfig _puct_search_config(dict raw):
    cdef PuctSearchConfig config
    cdef PuctRootNoise noise
    cdef PuctOpeningMoveSelection opening
    cdef PuctCleanupAllocation cleanup
    cdef PuctPriorOpening prior_opening
    config.simulation_budget = raw["simulation_budget"]
    config.c_puct = raw["c_puct"]
    config.prior_temperature = raw["prior_temperature"]
    if raw.get("prior_opening") is not None:
        prior_opening.before_game_ply = raw["prior_opening"]["before_game_ply"]
        prior_opening.temperature = raw["prior_opening"]["temperature"]
        config.prior_opening = prior_opening
    config.fpu_reduction = raw["fpu_reduction"]
    config.move_selection.temperature = raw["move_selection"]["temperature"]
    if raw["move_selection"]["opening"] is not None:
        opening.turns = raw["move_selection"]["opening"]["turns"]
        opening.temperature = raw["move_selection"]["opening"]["temperature"]
        config.move_selection.opening = opening
    config.reuse_tree = raw["reuse_tree"]
    if raw["root_noise"] is not None:
        noise.alpha = raw["root_noise"]["alpha"]
        noise.epsilon = raw["root_noise"]["epsilon"]
        config.root_noise = noise
    if raw["cleanup"] is not None:
        cleanup.minimum_visits = raw["cleanup"]["minimum_visits"]
        cleanup.additional_simulations = raw["cleanup"]["additional_simulations"]
        config.cleanup = cleanup
    config.model_simulations = raw["model_simulations"]
    if raw["proof"] is not None:
        config.proof = _search_proof_config(raw["proof"])
    return config


cdef GumbelSearchConfig _gumbel_search_config(dict raw):
    cdef GumbelSearchConfig config
    config.simulation_budget = raw["simulation_budget"]
    config.max_considered_candidates = raw["max_considered_candidates"]
    config.improvement_scale = raw["improvement_scale"]
    config.reuse_tree = raw["reuse_tree"]
    config.model_simulations = raw["model_simulations"]
    if raw["proof"] is not None:
        config.proof = _search_proof_config(raw["proof"])
    return config


cdef SearchConfig _search_config(dict raw):
    if raw["contract"] == PUCT_CONTRACT:
        return SearchConfig(_puct_search_config(raw))
    if raw["contract"] == GUMBEL_CONTRACT:
        return SearchConfig(_gumbel_search_config(raw))
    raise ValueError("unsupported search contract")


def _validate_search(dict search):
    """Raise unless a resolved search satisfies the native search semantics."""
    _require_valid(validate_search_config(_search_config(search)))
