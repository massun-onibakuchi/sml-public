"""Per-seat outcome labels on the own-turn clock: λ-returns whose λ follows game progress.

A seat's trajectory is its exposed decisions (MAIN and, when offered, CLEANUP) in play
order; chance, forced choices and the other seats' moves are environment transitions.
Between consecutive decisions of one seat the trace decays by `λ^Δ`, `Δ` the seat's own
turns completed in between (0 from a MAIN to its CLEANUP, and `λ^0 = 1` even at `λ = 0`);
a forced turn still advances the clock. γ is 1.

λ may depend on the observable state where the return bootstraps: `λ(s) = opening +
(end - opening) * progress(s)`, `progress` the leading seat's prestige toward the target.
Early in a game the terminal outcome is mostly chance and later moves, so a low opening λ
leans on the estimate; near the end the outcome is nearly decided, so a high end λ trusts
it. Because λ reads only the bootstrap state, never the realized future, the λ-return of a
correct estimator stays an unbiased target. Equal opening and end give classic TD(λ);
both 1 give the terminal outcome (Monte Carlo).

The recurrence is the same for scalar values and for `[loss, draw, win]` distributions,
so WDL labels keep their draw mass.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from splendor_ai.bindings import TARGET_PRESTIGE


def leader_progress(leader_prestige: np.ndarray) -> np.ndarray:
    """`min(1, leading seat's prestige / target)` of each row; every seat's prestige is
    public, so the measure is the same in every seat's view."""
    return np.minimum(np.asarray(leader_prestige, dtype=np.float64) / TARGET_PRESTIGE, 1.0)


def lambda_at(schedule: Mapping[str, float], progress: np.ndarray) -> np.ndarray:
    return schedule["opening"] + (schedule["end"] - schedule["opening"]) * progress


@dataclass(frozen=True)
class Trajectories:
    """Columnar return plan shared by a bank's advantage and critic labels.

    Trajectories are longest-first; the rows still recursing at a step are a prefix.
    `steps[i]` is the own-turn distance from row i to i+1 within a trajectory.
    """

    ends: np.ndarray
    lengths: np.ndarray
    steps: np.ndarray

    @classmethod
    def from_rows(
        cls, game: np.ndarray, seat: np.ndarray, turn: np.ndarray
    ) -> Trajectories:
        """Plan grouped (game, seat) rows in play order, checking their clock once. Rows
        group by the pair itself, so any seat count plans the same way."""
        game = game.astype(np.int64, copy=False)
        seat = seat.astype(np.int64, copy=False)
        boundaries = np.flatnonzero((np.diff(game) != 0) | (np.diff(seat) != 0)) + 1
        offsets = np.concatenate(([0], boundaries, [len(game)])) if len(game) else np.array([0])
        starts, ends = offsets[:-1], offsets[1:]
        pairs = np.stack((game[starts], seat[starts]), axis=1)
        if len(np.unique(pairs, axis=0)) != len(starts):
            raise ValueError("trajectory rows are not grouped by game and seat")
        steps = np.diff(turn.astype(np.int64, copy=False)).astype(np.float64)
        within = np.ones(len(turn), dtype=bool)
        within[starts] = False
        if np.any(steps[within[1:]] < 0):
            raise ValueError("a seat's own-turn clock runs backwards")
        order = np.argsort(starts - ends, kind="stable")
        return cls(ends[order], (ends - starts)[order], steps)


def lambda_returns(
    estimates: np.ndarray,
    terminal: np.ndarray,
    lam: np.ndarray,
    trajectories: Trajectories,
) -> np.ndarray:
    """Per-row λ-returns, each row in its deciding seat's perspective.

    `estimates[i]` is the estimate at row i (a scalar value or a WDL distribution),
    `terminal[i]` the seat's terminal outcome in the same shape and `lam[i]` the λ of
    row i's state. `trajectories` supplies the deciding seat's own-turn distances:

        G_last = terminal
        G_i    = (1 - lam[i+1]^Δ) estimates[i+1] + lam[i+1]^Δ G_{i+1}

    The backward recursion steps every trajectory at once, one row from its end per step.
    """
    returns = np.empty(estimates.shape, dtype=np.float64)
    ends, lengths, steps = trajectories.ends, trajectories.lengths, trajectories.steps
    if not len(ends):
        return returns
    estimates = estimates.astype(np.float64, copy=False)
    following = terminal[ends - 1].astype(np.float64)
    returns[ends - 1] = following
    for back in range(1, int(lengths[0])):
        active = int(np.count_nonzero(lengths > back))
        rows = ends[:active] - 1 - back
        decay = lam[rows + 1] ** steps[rows]
        if estimates.ndim > 1:
            decay = decay[:, None]
        following = (1.0 - decay) * estimates[rows + 1] + decay * following[:active]
        returns[rows] = following
    return returns


__all__ = [
    "Trajectories",
    "lambda_at",
    "lambda_returns",
    "leader_progress",
]
