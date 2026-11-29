"""Paired statistics of arena pair scores and the one-sided promotion gate."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

PROMOTION_GATE_CONTRACT = "sml-promotion-gate-v2"
# A blocking promotion needs power near 3pp; an asynchronous regression monitor only
# needs to catch collapses and trades precision for lag on a slower CPU host.
PROMOTION_MINIMUM_PAIRS = 800
MONITOR_MINIMUM_PAIRS = 200


def pair_statistics(pair_scores: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Mean, Bessel-corrected SD and standard error of pair scores; the spread of a single
    pair is undefined (NaN)."""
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
    """Return the paired mean with one-sided `1 - alpha` t bounds on both sides."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise ValueError("alpha must be a finite float64 in (0, 0.05]")
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 < alpha <= 0.05:
        raise ValueError("alpha must be a finite float64 in (0, 0.05]")
    scores = np.asarray(pair_scores, dtype=np.float64)
    if len(scores) < minimum_pairs or not np.isin(scores, (0, 0.25, 0.5, 0.75, 1)).all():
        raise ValueError(
            f"paired evidence requires at least {minimum_pairs} valid pair scores"
        )
    # Evaluation arenas never apply the interval; they skip scipy's import time.
    from scipy.stats import t

    # `isf` stays finite where `ppf(1 - alpha)` rounds to `ppf(1.0) = inf`.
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
    """Apply the exact one-sided t gate and return evidence plus decision."""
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
    return gate, "promote" if gate["lower_bound"] > 0.5 else "reject"


__all__ = [
    "MONITOR_MINIMUM_PAIRS",
    "PROMOTION_GATE_CONTRACT",
    "PROMOTION_MINIMUM_PAIRS",
    "pair_statistics",
    "paired_t_interval",
    "promotion_gate",
]
