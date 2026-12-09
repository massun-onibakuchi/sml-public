"""Per-seat λ-returns on the own-turn clock, λ following game progress.

Between a seat's consecutive exposed decisions the trace decays by `λ^Δ`, `Δ` its own turns
completed in between (`λ^0 = 1` even at `λ = 0`); γ is 1.
`λ(s) = opening + (end - opening) * progress(s)` reads only the bootstrap state, so a correct
estimator's λ-return stays unbiased. WDL targets keep their draw mass.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from splendor_ai.bindings import TARGET_PRESTIGE
from splendor_ai.bindings._cppsml import _ppo_lambda_returns


def leader_progress(leader_prestige: np.ndarray) -> np.ndarray:
    """`min(1, leading prestige / target)`, the same in every view."""
    return np.minimum(np.asarray(leader_prestige, dtype=np.float64) / TARGET_PRESTIGE, 1.0)


def lambda_at(schedule: Mapping[str, float], progress: np.ndarray) -> np.ndarray:
    return schedule["opening"] + (schedule["end"] - schedule["opening"]) * progress


def lambda_returns(
    estimates: np.ndarray,
    terminal: np.ndarray,
    lam: np.ndarray,
    game: np.ndarray,
    seat: np.ndarray,
    turn: np.ndarray,
) -> np.ndarray:
    """Per-row λ-returns in the deciding seat's perspective (scalar or WDL):

        G_last = terminal
        G_i    = (1 - lam[i+1]^Δ) estimates[i+1] + lam[i+1]^Δ G_{i+1}
    """
    return _ppo_lambda_returns(game, seat, turn, estimates, terminal, lam)


__all__ = [
    "lambda_at",
    "lambda_returns",
    "leader_progress",
]
