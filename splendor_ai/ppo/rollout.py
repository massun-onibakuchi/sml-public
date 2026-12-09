"""PPO rollouts: training seats' decisions, recorded natively by the arenas that played them, as one
columnar bank. Rows belong to the deciding seat, so nothing assumes two seats.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from splendor_ai.bindings._cppsml import _eat_pool_card_tokens, _stage_reference
from splendor_ai.eat.features import pack_decision_rows
from splendor_ai.ppo.value_targets import leader_progress

# Per-decision view columns.
_DECISION_FIELDS = ("entity_tokens", "entity_masks", "unknown_cards", "decision_context")
# Per-candidate, flat behind `candidate_offsets`.
_CANDIDATE_FIELDS = ("candidate_action_tokens", "entity_reference_indices", "eligible_nobles")
# Per-candidate tree columns.
_TREE_FIELDS = ("tree_family", "tree_intent", "null_take")
_ROW_FIELDS = (
    "seat", "phase", "turn", "chosen", "behavior_logp", "reward", "leader_prestige",
    "bonuses", "blind", "finishing",
)


@dataclass(frozen=True)
class RolloutBank:
    """Training-seat rows grouped by (game, seat) trajectory in play order; `features` is
    `pack_decision_rows` storage.
    """

    features: Mapping[str, np.ndarray]
    blind: np.ndarray  # [candidates] bool
    finishing: np.ndarray  # [candidates] bool, reaches target and lead
    tree: Mapping[str, np.ndarray]  # flat per candidate
    game: np.ndarray
    seat: np.ndarray
    phase: np.ndarray  # 0 MAIN, 1 CLEANUP
    turn: np.ndarray  # own turns completed before
    chosen: np.ndarray
    behavior_logp: np.ndarray
    reward: np.ndarray  # deciding seat's
    leader_prestige: np.ndarray
    bonuses: np.ndarray  # deciding seat's
    progress: np.ndarray  # leader prestige / target, in [0, 1]

    def __len__(self) -> int:
        return len(self.game)

    def batch(self, indices: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return pack_decision_rows(self.features, np.asarray(indices, dtype=np.int64))


def rollout_bank(
    rows: Mapping[str, Any], *, catalog_path: str | Path, null_share: float | None
) -> RolloutBank:
    """Recorded rows, no copy: games in run order, trajectories in seat order. `stage_reference`
    uses `null_share` (None: null an ordinary gain).
    """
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
    return RolloutBank(
        features=features,
        tree=tree,
        game=rows["game"],
        progress=leader_progress(rows["leader_prestige"]),
        **{name: rows[name] for name in _ROW_FIELDS},
    )


__all__ = ["RolloutBank", "rollout_bank"]
