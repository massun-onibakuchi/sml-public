"""PPO rollouts: the training seats' decisions, recorded natively by the arenas that played
them, as one columnar bank.

A rollout is one native arena run whose training seats sample the policy. The run
records those seats' exposed decisions as it makes them (`record_initial_setups`): the
acting seat's features in the packed training layout (optionally the privileged view a
training-time critic may read), the chosen candidate, the behavior log-probability that
chose it, the seat's own-turn clock, its terminal reward, the game facts the update's
label schedules and diagnostics read (leading prestige, the seat's bonuses, blind and
finishing candidates) and each candidate's place in its decision's action tree. The rows
are the policy's own inputs at sampling time, so nothing replays a game or decodes
features, and they reach NumPy as one native copy per column, which the bank keeps; the
declared stage reference over the tree is written natively once per rollout. A row
belongs to the seat that decided and rewards are per seat, so nothing assumes two seats.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from splendor_ai.bindings._cppsml import _eat_pool_card_tokens, _stage_reference
from splendor_ai.eat.rows import pack_decision_rows
from splendor_ai.ppo.value_targets import Trajectories, leader_progress

# Per-decision feature columns; the privileged view replaces the first three.
_VIEW_FIELDS = ("entity_tokens", "entity_masks", "unknown_cards")
_DECISION_FIELDS = (*_VIEW_FIELDS, "decision_context")
# Per-candidate feature columns, stored flat behind `candidate_offsets`.
_CANDIDATE_FIELDS = ("candidate_action_tokens", "entity_reference_indices", "eligible_nobles")
# Per-candidate action-tree columns (`ACTION_FAMILIES` codes, intents, the null move).
_TREE_FIELDS = ("tree_family", "tree_intent", "null_take")
_ROW_FIELDS = (
    "seat", "phase", "turn", "chosen", "behavior_logp", "reward", "leader_prestige",
    "bonuses", "blind", "finishing",
)


@dataclass(frozen=True)
class RolloutBank:
    """Recorded rows of the training seats, columnar. Rows are grouped by (game, seat)
    trajectory and in play order within it; `features` is `pack_decision_rows` storage."""

    features: Mapping[str, np.ndarray]  # the acting seat's own view
    privileged: Mapping[str, np.ndarray] | None  # `_VIEW_FIELDS`, concealed cards identified
    conceals: np.ndarray | None  # the privileged view identifies a card the actor cannot see
    blind: np.ndarray  # [candidates] bool, a blind reservation, flat
    finishing: np.ndarray  # [candidates] bool, takes the actor to the target and the lead, flat
    tree: Mapping[str, np.ndarray]  # `_TREE_FIELDS` and `stage_reference`, flat per candidate
    game: np.ndarray  # game ordinal within the rollout
    seat: np.ndarray  # physical seat that decided
    phase: np.ndarray  # 0 MAIN, 1 CLEANUP
    turn: np.ndarray  # the seat's completed own turns before this decision
    chosen: np.ndarray  # chosen candidate index
    behavior_logp: np.ndarray  # recorded behavior log-probability
    reward: np.ndarray  # the deciding seat's terminal reward
    leader_prestige: np.ndarray  # the leading seat's prestige
    bonuses: np.ndarray  # the deciding seat's bonus total
    progress: np.ndarray  # leading seat's prestige toward the target, in [0, 1]
    trajectories: Trajectories  # one columnar return plan for every label schedule

    def __len__(self) -> int:
        return len(self.game)

    def batch(
        self, indices: np.ndarray, *, privileged: bool = False
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """`pack_decision_rows` of `indices`, optionally under the privileged view."""
        columns = self.features
        if privileged:
            if self.privileged is None:
                raise ValueError("the bank was recorded without the privileged view")
            columns = {**columns, **self.privileged}
        return pack_decision_rows(columns, np.asarray(indices, dtype=np.int64))


def rollout_bank(
    rows: Mapping[str, Any], *, catalog_path: str | Path, null_share: float | None
) -> RolloutBank:
    """The bank of a rollout's recorded rows (`record_initial_setups`): the columns as
    recorded, no copy; games keep their run's order and each game its (game, seat)
    trajectories in seat order. `stage_reference` holds each candidate's log masses of the
    declared stage reference with `null_share` (None: the null is an ordinary gain)."""
    if not len(rows["game"]):
        raise ValueError("the rollout has no training decision")
    features = {
        name: rows[name]
        for name in (*_DECISION_FIELDS, *_CANDIDATE_FIELDS, "candidate_offsets")
    }
    features["pool_card_tokens"] = _eat_pool_card_tokens(str(catalog_path))
    tree = {name: rows[name] for name in _TREE_FIELDS}
    tree["stage_reference"] = _stage_reference(
        rows["candidate_offsets"], *(rows[name] for name in _TREE_FIELDS), null_share
    )
    hidden_view = rows["privileged"]
    conceals = None
    if hidden_view is not None:
        conceals = hidden_view["unknown_cards"].sum(axis=1) < features["unknown_cards"].sum(
            axis=1
        )
    return RolloutBank(
        features=features,
        privileged=hidden_view,
        conceals=conceals,
        tree=tree,
        game=rows["game"],
        progress=leader_progress(rows["leader_prestige"]),
        trajectories=Trajectories.from_rows(rows["game"], rows["seat"], rows["turn"]),
        **{name: rows[name] for name in _ROW_FIELDS},
    )


__all__ = ["RolloutBank", "rollout_bank"]
