"""Deployed searches for self-play, evaluation and the board.

EAT operators add the 1-card reserve belief (docs/specs/search.md#belief-tracking) to
`board_search`; measured in the 2026-12-02 information-limits study:

- `EAT_SELF_PLAY`: gen 7 self-play, PUCT-128 plus 128 opponent-model simulations
  (dropping them cost root value).
- `EAT_PLAY["eat"]`: gen 7 promotion arena, PUCT-512, no opponent-model simulations.
- `EAT_PLAY["eat-wcle"]`: plus own-world leaves (docs/specs/search.md#world-valued-leaves).
  The isolated leaf ablation used gen 6; the combined gen 7 pilot is not an ablation.

`board_play` is the board's operator per actor family: an EAT plays `eat-wcle`, which beat
the November incumbent operator at equal turn time (2026-12-03 combined pilot).
"""

from __future__ import annotations

from dataclasses import dataclass

from splendor_ai.bindings import PUCT_CONTRACT

MAX_GAME_PLIES = 160


def board_search(budget: int, model_simulations: int | None = None, *, world_leaves: str | None = None,
                 world_leaf_calibration: dict[str, float] | None = None) -> dict:
    """The deployed PUCT; a concealed reserve adds `model_simulations` (default: the budget)
    public-belief simulations.
    """
    return {
        "contract": PUCT_CONTRACT, "simulation_budget": budget,
        "model_simulations": budget if model_simulations is None else model_simulations,
        "proof": {"horizon_turns": 4, "root_node_budget": 100000, "entry_node_budget": 0},
        "c_puct": 0.75, "prior_temperature": 1.0, "fpu_reduction": 0.0, "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None}, "reuse_tree": True,
        "cleanup": {"minimum_visits": 128, "additional_simulations": 0},
        **({} if world_leaves is None else {"world_leaves": world_leaves}),
        **({} if world_leaf_calibration is None else {"world_leaf_calibration": dict(world_leaf_calibration)}),
    }


@dataclass(frozen=True)
class _EatOperator:
    """`world_leaves` None: actor-view leaves."""

    simulations: int
    model_simulations: int
    world_leaves: str | None = None
    world_leaf_calibration: dict[str, float] | None = None

    def search(self) -> dict:
        return board_search(self.simulations, self.model_simulations, world_leaves=self.world_leaves,
                            world_leaf_calibration=self.world_leaf_calibration)

    @staticmethod
    def belief() -> dict:
        """Fresh per caller."""
        return {"temperature": 1.0, "floor": 0.01}


EAT_SELF_PLAY = _EatOperator(simulations=128, model_simulations=128)
EAT_PLAY = {
    "eat": _EatOperator(simulations=512, model_simulations=0),
    "eat-wcle": _EatOperator(simulations=512, model_simulations=0, world_leaves="own"),
    "eat-wcle-known": _EatOperator(simulations=512, model_simulations=0, world_leaves="own_known"),
}
# Arena driver setting, not search (docs/specs/search.md#leaf-batches).
EAT_PLAY_LEAF_BATCH = 16


def board_play() -> dict[str, dict]:
    """`{search, belief}` by actor family (`eat`, `nnue`); fresh per caller. Open-ended play
    reads `simulation_budget` only to pace model simulations. No change above was measured on
    NNUE, which keeps one model simulation per root simulation and no belief."""
    return {
        "eat": {"search": EAT_PLAY["eat-wcle"].search(), "belief": _EatOperator.belief()},
        "nnue": {"search": board_search(128), "belief": None},
    }
