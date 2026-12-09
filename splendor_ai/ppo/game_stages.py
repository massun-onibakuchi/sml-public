"""Game stages of recorded decisions, the strata PPO iteration records summarize.

CLEANUP is its own stage; MAIN takes the first passing test:

- `opening`: fewer than three own turns completed (two token turns cannot buy tier 2-3).
- `finish`: some legal candidate finishes.
- `lost`: another seat holds the target.
- `decided`: pre-update `|p(win) - p(loss)| >= .9`.
- `race`: the leader holds at least 10 prestige.
- `engine`: the seat owns fewer than 6 bonuses.
- `midgame`: the rest.

Only `decided` reads the network.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from splendor_ai.bindings import TARGET_PRESTIGE

if TYPE_CHECKING:
    from splendor_ai.ppo.rollout import RolloutBank

GAME_STAGES = ("opening", "engine", "midgame", "race", "finish", "decided", "lost", "cleanup")

_OPENING_TURNS = 3
_RACE_PRESTIGE = 10
_ENGINE_BONUSES = 6
_DECIDED_VALUE = 0.9


def game_stages(bank: RolloutBank, values: np.ndarray) -> np.ndarray:
    """`values`: pre-update `p(win) - p(loss)` in bank order."""
    finish = np.logical_or.reduceat(bank.finishing, bank.features["candidate_offsets"][:-1])
    tests = (
        ("cleanup", bank.phase != 0),
        ("opening", bank.turn < _OPENING_TURNS),
        ("finish", finish),
        # The actor never decides after holding the target itself.
        ("lost", bank.leader_prestige >= TARGET_PRESTIGE),
        ("decided", np.abs(values) >= _DECIDED_VALUE),
        ("race", bank.leader_prestige >= _RACE_PRESTIGE),
        ("engine", bank.bonuses < _ENGINE_BONUSES),
    )
    return np.select(
        [test for _, test in tests],
        [GAME_STAGES.index(name) for name, _ in tests],
        GAME_STAGES.index("midgame"),
    ).astype(np.uint8)


__all__ = ["GAME_STAGES", "game_stages"]
