"""Game stages of recorded decisions: the strata PPO iteration records summarize.

A CLEANUP decision is its own stage. A MAIN decision takes the first stage whose test it
passes:

- `opening`: the deciding seat has completed fewer than three own turns; two token turns
  cannot pay for a tier-2 or tier-3 card.
- `finish`: some legal candidate finishes (the recording's `finishing` candidates).
- `lost`: another seat already holds the target, so this is the final round and every
  candidate loses.
- `decided`: the pre-update value `|p(win) - p(loss)|` is at least .9.
- `race`: the leading seat holds at least 10 prestige.
- `engine`: the deciding seat owns fewer than 6 bonuses.
- `midgame`: the rest.

The opening is a clock because the rules make the first own turns alike at any pace; the
body splits by the deciding seat's engine, its bonuses, and nearness to the end by the
leading prestige the end condition reads. Every test but `decided`'s reads only game facts
the arena recorded from the actor's view; `decided` reads the acting network, so its
membership, and that of the stages tested after it, moves with the network's confidence.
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
    """Each row's index into `GAME_STAGES`, given the acting network's pre-update scalar
    values `p(win) - p(loss)` in bank order."""
    # Every recorded decision has a candidate, so each segment is nonempty.
    finish = np.logical_or.reduceat(bank.finishing, bank.features["candidate_offsets"][:-1])
    tests = (
        ("cleanup", bank.phase != 0),
        ("opening", bank.turn < _OPENING_TURNS),
        ("finish", finish),
        # The actor never decides again once it holds the target itself.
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
