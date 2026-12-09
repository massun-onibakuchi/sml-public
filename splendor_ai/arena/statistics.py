"""Paired pair-score statistics and the one-sided promotion gate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from splendor_ai.bindings import PLAYER_COUNT

PROMOTION_GATE_CONTRACT = "sml-promotion-gate-v2"
# Promotion needs ~3pp power; the monitor only catches collapses.
PROMOTION_MINIMUM_PAIRS = 800
MONITOR_MINIMUM_PAIRS = 200
PARITY_SCORE = 1.0 / PLAYER_COUNT


def score_to_elo(score: float, *, clip: float | None = None) -> float:
    """Plackett-Luce Elo edge against `PLAYER_COUNT - 1` equal opponents."""
    if clip is not None:
        score = min(max(score, clip), 1.0 - clip)
    return 400.0 * math.log10((PLAYER_COUNT - 1) * score / (1.0 - score))


def pair_statistics(pair_scores: Sequence[float] | np.ndarray) -> dict[str, float]:
    scores = np.asarray(pair_scores, dtype=np.float64)
    n = len(scores)
    sample_mean = math.fsum(scores) / n
    sample_sd = float(np.std(scores, ddof=1)) if n > 1 else math.nan
    return {
        "sample_mean": sample_mean,
        "sample_sd": sample_sd,
        "standard_error": sample_sd / math.sqrt(n),
    }


def paired_t_interval(
    pair_scores: Sequence[float] | np.ndarray, *, alpha: float, minimum_pairs: int
) -> dict[str, float]:
    """Paired mean with one-sided `1 - alpha` t bounds on both sides."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError("alpha must be a finite float64 in (0, 0.05]")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 < alpha <= 0.05:
        raise ValueError("alpha must be a finite float64 in (0, 0.05]")
    scores = np.asarray(pair_scores, dtype=np.float64)
    if (
        len(scores) < max(2, minimum_pairs)
        or not (np.isfinite(scores) & (0.0 <= scores) & (scores <= 1.0)).all()
    ):
        raise ValueError(
            f"paired evidence requires at least {minimum_pairs} valid pair scores"
        )
    # Lazy: evaluation arenas skip scipy's import.
    from scipy.stats import t

    # `ppf(1 - alpha)` can round to `ppf(1.0) = inf`.
    t_critical = float(t.isf(alpha, len(scores) - 1))
    statistics = pair_statistics(scores)
    return {
        "alpha": alpha,
        **statistics,
        "t_critical": t_critical,
        "lower_bound": statistics["sample_mean"] - t_critical * statistics["standard_error"],
        "upper_bound": statistics["sample_mean"] + t_critical * statistics["standard_error"],
    }


def promotion_gate(
    pair_scores: Sequence[float] | np.ndarray,
    *,
    alpha: float,
) -> tuple[dict[str, Any], str]:
    """Exact one-sided t gate: evidence and decision."""
    interval = paired_t_interval(
        pair_scores, alpha=alpha, minimum_pairs=PROMOTION_MINIMUM_PAIRS
    )
    gate = {
        "config": {"contract": PROMOTION_GATE_CONTRACT, "alpha": interval["alpha"]},
        **{
            field: interval[field]
            for field in (
                "sample_mean",
                "sample_sd",
                "standard_error",
                "t_critical",
                "lower_bound",
            )
        },
    }
    return gate, "promote" if gate["lower_bound"] > PARITY_SCORE else "reject"


__all__ = [
    "MONITOR_MINIMUM_PAIRS",
    "PARITY_SCORE",
    "PROMOTION_GATE_CONTRACT",
    "PROMOTION_MINIMUM_PAIRS",
    "pair_statistics",
    "paired_t_interval",
    "promotion_gate",
    "score_to_elo",
]
