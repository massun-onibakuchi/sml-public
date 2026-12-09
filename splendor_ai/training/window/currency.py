"""Offline strength currency of a scored network against a baseline (docs/specs/eat-generations.md#offline-metrics).

A currency pairs hold-out value sets with reference stores (`reference_*` columns of a deep fixed-state
search over decisions of the same generation). On unresolved MAIN decisions whose leader is below 7
prestige it reads the paired change in win-share log loss `dV` (mnat) on the value sets and in
`KL(reference visits ‖ policy)` `dKL` (nats) on the reference stores, and prices them as
`RawElo = -w_value · dV - w_policy · dKL`. Several currencies (generations) are averaged. Intervals
resample whole opening groups, the two components and the currencies independently; a RawElo
interval takes the percentiles of the priced and averaged draws.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.bindings.columns import Segments
from splendor_ai.training.window.metrics import BANDS, group_draws, prestige, scored_rows

WEIGHTS = {"value": 15.0, "policy": 250.0}


def _interval(draws: np.ndarray) -> tuple[float, float]:
    if len(draws) == 0:
        return float("nan"), float("nan")
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)


def _paired(sets: Mapping[str, EvidenceStore], scores: Path, net: str, baseline: str, metric: str,
            seed: int, extra=None) -> tuple[dict[str, dict[str, float]], np.ndarray]:
    """Band statistics, and the P<7 mean's bootstrap draws."""
    deltas, groups, bands, keep = [], [], [], []
    for k, (name, store) in enumerate(sorted(sets.items())):
        a, b = scored_rows(store, scores, net, name), scored_rows(store, scores, baseline, name)
        deltas.append(a[metric] - b[metric])
        groups.append(np.asarray(store.group, np.int64) + (np.int64(k) << 48))
        bands.append(prestige(store))
        keep.append(store.main() & (np.ones(len(store), bool) if extra is None else extra(store)))
    delta, group, band, main = (np.concatenate(x) for x in (deltas, groups, bands, keep))
    out, main_draws = {}, np.empty(0)
    for label, low, high in BANDS:
        rows = main & (band >= low) & (band < high) & np.isfinite(delta)
        mean, draws = group_draws(delta[rows], group[rows], seed=seed)
        lo, hi = _interval(draws)
        out[label] = {"mean": mean, "low": lo, "high": hi, "n": int(rows.sum())}
        if label == "P<7":
            main_draws = draws
    return out, main_draws


def _contested(store: EvidenceStore) -> np.ndarray:
    seg = Segments(store.offsets)
    return seg.first_max(np.asarray(store.reference_n, np.float64)) != seg.first_max(np.asarray(store.prior, np.float64))


def _currency(value_sets: Mapping[str, EvidenceStore], reference_sets: Mapping[str, EvidenceStore], scores: Path,
              net: str, baseline: str, weights: Mapping[str, float], seed: int) -> tuple[dict, np.ndarray]:
    """`*_sets`: score-archive set name -> store; archives are `scores/<net>-<name>.npz` (`{s}` in a
    network name is the set name's trailing lineage digit). Returns the report and RawElo's draws."""
    value, dv = _paired(value_sets, scores, net, baseline, "value", seed)
    policy, dkl = _paired(reference_sets, scores, net, baseline, "kl", seed + 1)
    contested, _ = _paired(reference_sets, scores, net, baseline, "kl", seed + 1, _contested)
    mean = -weights["value"] * value["P<7"]["mean"] - weights["policy"] * policy["P<7"]["mean"]
    draws = -weights["value"] * dv - weights["policy"] * dkl
    low, high = _interval(draws)
    return ({"dV": value, "dKL": policy, "dKL_contested": contested,
             "raw_elo": {"mean": float(mean), "low": low, "high": high}}, draws)


def currencies(config: Mapping, scores: Path, net: str, baseline: str) -> dict:
    """`config`: `{"currencies": {name: {"value": {set: store}, "reference": {set: store}}}[, "weights"]}`;
    adds `raw_elo_mean`, the mean over currencies."""
    weights = {**WEIGHTS, **config.get("weights", {})}
    report, draws = {}, []
    for k, (name, item) in enumerate(config["currencies"].items()):
        report[name], priced = _currency({s: EvidenceStore(v) for s, v in item["value"].items()},
                                         {s: EvidenceStore(v) for s, v in item["reference"].items()},
                                         scores, net, baseline, weights, seed=2 + 2 * k)
        draws.append(priced)
    mean = float(np.mean([entry["raw_elo"]["mean"] for entry in report.values()]))
    low, high = _interval(np.mean(draws, axis=0))
    return {"net": net, "baseline": baseline, "weights": weights, "currencies": report,
            "raw_elo_mean": {"mean": mean, "low": low, "high": high}}


__all__ = ["WEIGHTS", "currencies"]
