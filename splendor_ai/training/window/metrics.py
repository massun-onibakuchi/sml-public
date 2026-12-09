"""Offline metrics of a network's scores on an evidence store.

Default rows: unresolved MAIN decisions with a choice (`_all`: every decision). Value: win-share
log loss in millinats (draw = ½); prestige bands of the leader's `P` (< 7, 7-9, >= 10). Policy
vs a reference search: KL, top-1 NLL, tail share `< .01`, top-1 agreement. 95% intervals
resample whole opening groups.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from splendor_ai.bindings.columns import Segments
from splendor_ai.preparation.evidence.labels import logit_fit
from splendor_ai.preparation.evidence.store import EvidenceStore

BANDS = (("P<7", 0, 7), ("P7-9", 7, 10), ("P>=10", 10, 99))


def value_losses(wdl: np.ndarray, score: np.ndarray) -> np.ndarray:
    share = np.clip(wdl[:, 2].astype(np.float64) + 0.5 * wdl[:, 1], 1e-9, 1 - 1e-9)
    score = np.asarray(score, np.float64)
    return -1000 * (score * np.log(share) + (1 - score) * np.log1p(-share))


def prestige(store: EvidenceStore) -> np.ndarray:
    return np.rint(np.asarray(store.progress, np.float64) * 15.0)


def decision_rows(store: EvidenceStore, wdl: np.ndarray, policy: np.ndarray, *, start: int = 0) -> dict[str, np.ndarray]:
    """Per-decision metric rows for consecutive predictions starting at decision `start`."""
    stop = start + len(wdl)
    offsets = store.offsets[start:stop + 1]
    candidates = slice(offsets[0], offsets[-1])
    seg = Segments(offsets - offsets[0] if offsets[0] else offsets)
    log_policy = np.log(np.clip(np.asarray(policy, np.float64), 1e-30, 1))
    rows = {"value": value_losses(wdl, store.score[start:stop]),
            "policy_ce": -seg.sum(np.asarray(store.qpi[candidates], np.float64) * log_policy),
            "utility": wdl[:, 2].astype(np.float64) - wdl[:, 0]}
    if store.has("reference_n"):
        reference = seg.normalise(np.asarray(store.reference_n[candidates], np.float64))
        top = seg.first_max(reference)
        rows["kl"] = seg.sum(np.where(reference > 0, reference * (
            np.log(np.clip(reference, 1e-300, 1)) - log_policy), 0.0))
        rows["nll"] = -log_policy[top]
        rows["tail"] = (np.exp(log_policy[top]) < 0.01).astype(np.float64)
        rows["top1"] = (seg.first_max(np.asarray(policy, np.float64)) == top).astype(np.float64)
    return rows


def scored_rows(store: EvidenceStore, scores: Path, net: str, name: str) -> dict[str, np.ndarray]:
    """`decision_rows` of the score archive `scores/<net>-<name>.npz`; `{s}` in `net` is the set name's
    trailing lineage digit (1 without one)."""
    lineage = name[-1] if name[-1].isdigit() else "1"
    archive = np.load(scores / f"{net.format(s=lineage)}-{name}.npz")
    return decision_rows(store, archive["wdl"][:len(store)], archive["policy"][:int(store.offsets[-1])])


def group_draws(values: np.ndarray, groups: np.ndarray, draws: int = 2000,
                seed: int = 2) -> tuple[float, np.ndarray]:
    """The mean of non-NaN `values` and its bootstrap draws over whole groups (none without values)."""
    values = np.asarray(values, np.float64)
    keep = ~np.isnan(values)
    values, groups = values[keep], np.asarray(groups)[keep]
    if len(values) == 0:
        return float("nan"), np.empty(0)
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(draws, len(sums)))
    return float(values.mean()), sums[picks].sum(1) / counts[picks].sum(1)


def group_interval(values: np.ndarray, groups: np.ndarray, draws: int = 2000, seed: int = 2):
    mean, means = group_draws(values, groups, draws, seed)
    if len(means) == 0:
        return mean, float("nan"), float("nan")
    low, high = np.quantile(means, [0.025, 0.975])
    return mean, float(low), float(high)


def root_rows(store: EvidenceStore) -> dict[str, np.ndarray]:
    """The recorded search root as a value predictor (NaN where a row was not searched)."""
    root = np.asarray(store.root, np.float64)
    wdl = np.stack([(1 - root) / 2, np.zeros_like(root), (1 + root) / 2], axis=1)
    return {"value": np.where(np.isfinite(root), value_losses(np.nan_to_num(wdl, nan=0.5), store.score), np.nan)}


def contrast(parts: Sequence[tuple[EvidenceStore, dict[str, np.ndarray], dict[str, np.ndarray] | None]]) -> dict:
    """Means with intervals of each set's `rows`, or of paired `rows - baseline`, pooled over the
    sets with their opening groups kept apart. Metrics both sides lack are dropped."""
    main = np.concatenate([store.main() for store, _, _ in parts])
    groups = np.concatenate([np.asarray(store.group, np.int64) + (np.int64(k) << 48)
                             for k, (store, _, _) in enumerate(parts)])
    bands = np.concatenate([prestige(store) for store, _, _ in parts])
    names = set.intersection(*(set(rows) & (set(rows) if base is None else set(base)) for _, rows, base in parts))

    def pooled(name):
        return np.concatenate([rows[name] - (0 if base is None else base[name]) for _, rows, base in parts])

    def entry(values, keep):
        mean, low, high = group_interval(values[keep], groups[keep])
        return {"mean": mean, "low": low, "high": high, "n": int(keep.sum())}

    out = {name: entry(pooled(name), main) for name in sorted(names)}
    delta = pooled("value")
    out["value_all"] = entry(delta, np.ones(len(delta), bool))
    for label, lo, hi in BANDS:
        out[f"value_{label}"] = entry(delta, main & (bands >= lo) & (bands < hi))
    return out


def _early_logits(parts: Sequence[tuple[EvidenceStore, np.ndarray]]):
    logits, outcomes, seats, groups = [], [], [], []
    for k, (store, share) in enumerate(parts):
        rows = store.main() & (prestige(store) < 7)
        clipped = np.clip(np.nan_to_num(np.asarray(share, np.float64)[rows], nan=0.5), 1e-6, 1 - 1e-6)
        logits.append(np.log(clipped) - np.log1p(-clipped))
        outcomes.append(np.asarray(store.score, np.float64)[rows])
        seats.append(np.asarray(store.seat)[rows])
        groups.append(np.asarray(store.group, np.int64)[rows] + (np.int64(k) << 48))
    return tuple(np.concatenate(item) for item in (logits, outcomes, seats, groups))


def _recalibrated(x: np.ndarray, y: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Per-row loss (mnat) after the affine calibration fitted on the other half of the opening groups."""
    loss = np.empty(len(x))
    fold = group % 2 == 0
    for held in (fold, ~fold):
        a, b = logit_fit(x[~held], y[~held]) if (~held).any() else (1.0, 0.0)
        z = a * x[held] + b
        loss[held] = 1000 * (np.logaddexp(0, z) - y[held] * z)
    return loss


def value_health(parts: Sequence[tuple[EvidenceStore, np.ndarray]],
                 baseline: Sequence[tuple[EvidenceStore, np.ndarray]] | None = None,
                 draws: int = 200, seed: int = 2) -> dict:
    """Calibration of win shares `[D]` on each store's unresolved MAIN decisions below 7 prestige,
    pooled over the sets: the logistic slope and bias of the outcome on the share's logit (a slope
    above one is under-confidence), per absolute seat the mean outcome minus share, and the loss
    after a cross-fitted affine recalibration (`recalibrated`: resolution without calibration; with
    `baseline` shares on the same stores, their paired difference). A value target without the
    outcome has no term that restores calibration, so a loop tracks these on unseen hold-outs.
    Intervals resample whole opening groups."""
    x, y, seat, group = _early_logits(parts)
    if not len(x):
        return {"n": 0}
    residual = y - 1.0 / (1.0 + np.exp(-x))
    _, inverse = np.unique(group, return_inverse=True)
    group_count = int(inverse.max()) + 1
    rng = np.random.default_rng(seed)
    slopes = []
    for _ in range(draws):
        picks = rng.integers(0, group_count, group_count)
        mult = np.bincount(picks, minlength=group_count).astype(np.float64)
        slopes.append(logit_fit(x, y, mult[inverse])[0])
    slope, bias = logit_fit(x, y)
    low, high = (float(v) for v in np.quantile(slopes, [0.025, 0.975])) if slopes else (float("nan"),) * 2
    out = {"n": int(len(x)), "slope": slope, "slope_low": low, "slope_high": high, "bias": bias}
    for s in np.unique(seat):
        mean, lo, hi = group_interval(residual[seat == s], group[seat == s])
        out[f"seat{int(s)}_error"] = {"mean": mean, "low": lo, "high": hi}
    recalibrated = _recalibrated(x, y, group)
    if baseline is not None:
        recalibrated = recalibrated - _recalibrated(_early_logits(baseline)[0], y, group)
    mean, lo, hi = group_interval(recalibrated, group)
    out["recalibrated"] = {"mean": mean, "low": lo, "high": hi}
    return out


__all__ = ["BANDS", "contrast", "decision_rows", "group_interval", "prestige", "root_rows",
           "scored_rows", "value_health", "value_losses"]
