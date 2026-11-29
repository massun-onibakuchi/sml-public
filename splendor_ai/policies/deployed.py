"""Deployed board-play settings shared by self-play and strength evaluation."""

MAX_GAME_PLIES = 160


def board_search(budget: int) -> dict:
    """The board's search (`ui/versus.json`) at one player's simulation budget."""
    return {
        "contract": "sml-puct-v12", "simulation_budget": budget, "model_simulations": budget,
        "proof": {"horizon_turns": 4, "root_node_budget": 100000, "entry_node_budget": 0},
        "c_puct": 0.75, "prior_temperature": 1.0, "fpu_reduction": 0.0, "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None}, "reuse_tree": True,
        "cleanup": {"minimum_visits": 128, "additional_simulations": 0},
    }
