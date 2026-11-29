"""Offline metrics of a network's scores on an evidence store, per decision and summarised.

Statistics read unresolved MAIN decisions with a choice (`EvidenceStore.main`) unless named
`_all`. Value is the win-share log loss in millinats (a draw scores one half); prestige bands
split by the leading seat's public prestige `P` (< 7, 7-9, >= 10). Against a fixed-state
reference search (`reference_n` visits, `reference_q` values) the policy reads
`KL(reference || policy)`, the top-1 NLL `-log policy(reference argmax)`, the tail share
`policy(reference argmax) < .01` and the top-1 agreement. Intervals resample whole opening
groups, so decisions of one game never split.
"""
from __future__ import annotations

import numpy as np

from splendor_ai.preparation.evidence.store import EvidenceStore

BANDS = (("P<7", 0, 7), ("P7-9", 7, 10), ("P>=10", 10, 99))


class Segments:
    """Per-decision reductions over flat candidate rows."""

    def __init__(self, offsets):
        self.offsets = np.asarray(offsets, np.int64)
        self.counts = np.diff(self.offsets)
        self.owner = np.repeat(np.arange(len(self.counts)), self.counts)

    def sum(self, values):
        return np.add.reduceat(values, self.offsets[:-1]) if len(values) else np.zeros(0)

    def max(self, values):
        return np.maximum.reduceat(values, self.offsets[:-1])

    def normalise(self, values):
        return values / np.maximum(self.sum(values)[self.owner], 1e-300)

    def first_max(self, values):
        """Flat index of each decision's first maximum."""
        peak = self.max(values)
        at = np.where(values >= peak[self.owner], np.arange(len(values)), len(values))
        return np.minimum.reduceat(at, self.offsets[:-1])


def value_losses(wdl: np.ndarray, score: np.ndarray) -> np.ndarray:
    """Per-decision win-share log loss in millinats."""
    share = np.clip(wdl[:, 2].astype(np.float64) + 0.5 * wdl[:, 1], 1e-9, 1 - 1e-9)
    score = np.asarray(score, np.float64)
    return -1000 * (score * np.log(share) + (1 - score) * np.log1p(-share))


def prestige(store: EvidenceStore) -> np.ndarray:
    return np.rint(np.asarray(store.progress, np.float64) * 15.0)


def decision_rows(store: EvidenceStore, wdl: np.ndarray, policy: np.ndarray) -> dict[str, np.ndarray]:
    """Per-decision metric rows of one network's `(wdl, policy)` on `store`."""
    seg = Segments(store.offsets)
    log_policy = np.log(np.clip(np.asarray(policy, np.float64), 1e-30, 1))
    rows = {"value": value_losses(wdl, store.score),
            "policy_ce": -seg.sum(np.asarray(store.qpi, np.float64) * log_policy),
            "utility": wdl[:, 2].astype(np.float64) - wdl[:, 0]}
    if store.has("reference_n"):
        reference = seg.normalise(np.asarray(store.reference_n, np.float64))
        top = seg.first_max(reference)
        rows["kl"] = seg.sum(np.where(reference > 0, reference * (
            np.log(np.clip(reference, 1e-300, 1)) - log_policy), 0.0))
        rows["nll"] = -log_policy[top]
        rows["tail"] = (np.exp(log_policy[top]) < 0.01).astype(np.float64)
        rows["top1"] = (seg.first_max(np.asarray(policy, np.float64)) == top).astype(np.float64)
    return rows


def group_interval(values: np.ndarray, groups: np.ndarray, draws: int = 2000, seed: int = 2):
    """`(mean, low, high)`: the mean and its 95% interval resampling whole groups."""
    values = np.asarray(values, np.float64)
    keep = ~np.isnan(values)
    values, groups = values[keep], np.asarray(groups)[keep]
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    means = sums[picks].sum(1) / counts[picks].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def summary(store: EvidenceStore, rows: dict[str, np.ndarray], baseline: dict[str, np.ndarray] | None = None):
    """Means (with group intervals) of `rows`, or of the paired difference `rows - baseline`,
    on unresolved MAIN decisions; value also over every decision and by prestige band."""
    main = store.main()
    groups = np.asarray(store.group)
    bands = prestige(store)
    out = {}
    for name, values in rows.items():
        delta = values - baseline[name] if baseline is not None else values
        mean, low, high = group_interval(delta[main], groups[main])
        out[name] = {"mean": mean, "low": low, "high": high, "n": int(main.sum())}
    delta = rows["value"] - baseline["value"] if baseline is not None else rows["value"]
    mean, low, high = group_interval(delta, groups)
    out["value_all"] = {"mean": mean, "low": low, "high": high, "n": len(delta)}
    for label, lo, hi in BANDS:
        band = main & (bands >= lo) & (bands < hi)
        mean, low, high = group_interval(delta[band], groups[band])
        out[f"value_{label}"] = {"mean": mean, "low": low, "high": high, "n": int(band.sum())}
    return out


__all__ = ["BANDS", "Segments", "decision_rows", "group_interval", "prestige", "summary",
           "value_losses"]
