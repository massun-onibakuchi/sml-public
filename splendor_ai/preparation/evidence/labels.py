"""Fit-time targets from stored search evidence (docs/specs/eat-generations.md#targets-at-fit-time).

Policy on `visit_share` rows: `qpi = 0.9 pi_bar(N, Q; P_A, v_A) + 0.1 N / sum N`, `pi_bar` the
regularised policy (Grill et al., ICML 2020) over `Qt = (N Q + k v_mix) / (N + k)` (`v_mix`
unvisited); `P_A`, `v_A = p_win - p_loss` the anchor's. Other rows keep the stored target.

Value: `(1 - w) onehot(outcome) + w [(1 - r) / 2, 0, (1 + r) / 2]`, `r` the root value, default
`w = 0.75`.

Hybrid teacher (`Mix`): policy `(1 - t) qpi_T + t P_T` with `t` by prestige band; value
`z onehot(outcome) + a root + b WDL_T` (`root` as WDL, the outcome if unsearched). Inputs pass
through float16 as the measured recipe stored them; mixing is float32.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from splendor_ai.bindings._cppsml import _policy_surprise, _regularise_policy, _trajectory_value_targets
from splendor_ai.preparation.evidence.store import EvidenceStore

# Prestige bands of the policy mix: the leader's prestige rounded from public progress.
BAND_EDGES = (7, 10)
DEFAULT_FUTURE_HORIZONS = (4, 8)


@dataclass(frozen=True)
class Mix:
    """Hybrid target of one row class: `t` is the teacher prior's share of the policy target
    per prestige band (below 7, 7-9, 10 and above); `outcome`, `root`, `teacher`, `td` the value
    target's weights (summing to one, with `td` using same-seat `TD_seat(td_lambda)`);
    `policy_weight`/`value_weight` the row's mass in each loss; optional `surprise_weight`
    (`[0, 1]`, KataGo policy surprise weighting) re-allocates policy mass toward
    high-KL(qpi || prior) roots, capped at `surprise_cap`× mean surprise. `calibrated` passes
    every root through its store's band calibration (`calibrated_roots`) before it enters the
    `root` term and the TD chain."""
    t: tuple[float, float, float]
    outcome: float
    root: float
    teacher: float
    policy_weight: float = 1.0
    value_weight: float = 1.0
    surprise_weight: float = 0.0
    surprise_cap: float = 4.0
    td: float = 0.0
    td_lambda: float = 0.8
    calibrated: bool = False

    def __post_init__(self) -> None:
        if len(self.t) != 3 or any(not 0 <= float(x) <= 1 for x in self.t):
            raise ValueError("a mix needs three prior shares in [0, 1], one per prestige band")
        if min(self.outcome, self.root, self.teacher, self.td, self.policy_weight, self.value_weight) < 0:
            raise ValueError("mix weights are nonnegative")
        if abs(self.outcome + self.root + self.teacher + self.td - 1) > 1e-9:
            raise ValueError("value weights of a mix sum to one")
        if not 0.0 <= float(self.surprise_weight) <= 1.0:
            raise ValueError("surprise_weight must lie in [0, 1]")
        if not float(self.surprise_cap) >= 1.0:
            raise ValueError("surprise_cap must be at least 1.0")
        if not 0.0 <= float(self.td_lambda) <= 1.0:
            raise ValueError("td_lambda must lie in [0, 1]")

    @classmethod
    def parse(cls, raw: Mapping[str, Any]) -> Mix:
        extra = set(raw) - {"t", "outcome", "root", "teacher", "td", "td_lambda", "calibrated",
                            "policy_weight", "value_weight", "surprise_weight", "surprise_cap"}
        if extra:
            raise ValueError(f"unknown mix fields {sorted(extra)}")
        t = raw["t"]
        if not isinstance(raw.get("calibrated", False), bool):
            raise ValueError("calibrated is a boolean")
        return cls(t=tuple(float(x) for x in (t if isinstance(t, list) else [t] * 3)),
                   outcome=float(raw["outcome"]), root=float(raw["root"]), teacher=float(raw["teacher"]),
                   policy_weight=float(raw.get("policy_weight", 1.0)),
                   value_weight=float(raw.get("value_weight", 1.0)),
                   surprise_weight=float(raw.get("surprise_weight", 0.0)),
                   surprise_cap=float(raw.get("surprise_cap", 4.0)),
                   td=float(raw.get("td", 0.0)),
                   td_lambda=float(raw.get("td_lambda", 0.8)),
                   calibrated=raw.get("calibrated", False))

    def key(self) -> list:
        """Canonical JSON identity of the files this mix produces."""
        base = [list(self.t), self.outcome, self.root, self.teacher, self.policy_weight, self.value_weight]
        if self.surprise_weight > 0.0:
            base.extend([self.surprise_weight, self.surprise_cap])
        if self.td > 0.0:
            base.extend(["td", self.td, self.td_lambda])
        if self.calibrated:
            base.append("calibrated")
        return base


def _prestige_band(progress) -> np.ndarray:
    """`[D]` band index 0, 1, 2 from the store's public progress column."""
    return np.searchsorted(np.asarray(BAND_EDGES), np.rint(np.asarray(progress, np.float64) * 15.0), side="right")


def regularised_targets(offsets, n, q, prior, value, rewrite, stored) -> np.ndarray:
    """`[M]` float32: `rewrite` rows re-anchored natively at `prior` and `value = p_win - p_loss`, the
    others `stored`. Visits stay uint16 (store) or uint64 (source); values and priors float32 or
    float64."""
    raw_value = np.ascontiguousarray(value)
    if raw_value.dtype not in (np.float32, np.float64):
        raw_value = np.ascontiguousarray(raw_value, np.float64)
    raw_rewrite = np.ascontiguousarray(rewrite)
    rewrite_u8 = (
        raw_rewrite.view(np.uint8)
        if raw_rewrite.dtype == np.bool_
        else np.ascontiguousarray(raw_rewrite, np.uint8)
    )
    return _regularise_policy(
        np.ascontiguousarray(offsets, np.int64), np.ascontiguousarray(n), np.ascontiguousarray(q),
        np.ascontiguousarray(prior), raw_value,
        rewrite_u8, np.ascontiguousarray(stored, np.float32),
    )


def value_targets(store: EvidenceStore, search_weight: float = 0.75, rows=slice(None)) -> np.ndarray:
    """`[D, 3]` float32 `[loss, draw, win]`."""
    score = np.asarray(store.score[rows], np.float64)
    outcome = np.stack((score == 0, score == 0.5, score == 1), axis=-1).astype(np.float64)
    searched_root = store.root[rows]
    root = np.nan_to_num(np.asarray(searched_root, np.float64))
    searched = np.stack(((1 - root) / 2, np.zeros_like(root), (1 + root) / 2), axis=-1)
    weight = np.where(np.isnan(searched_root), 0.0, search_weight)[:, None]
    return ((1 - weight) * outcome + weight * searched).astype(np.float32)


def _stored_float16(values) -> np.ndarray:
    """float32, then float16, as the measured recipe stored them."""
    raw = np.asarray(values)
    if raw.dtype == np.float16:
        return raw.astype(np.float32)
    return raw.astype(np.float32, copy=False).astype(np.float16).astype(np.float32)


def fast_rows(store: EvidenceStore) -> np.ndarray:
    """`[D]` playout-capped fast turns: decisions without a full search."""
    return ~np.asarray(store.full, bool) if store.has("full") else np.zeros(len(store), bool)


def row_mixes(store: EvidenceStore, full: Mix, fast: Mix | None) -> dict[str, np.ndarray]:
    """Per-row coefficients of a store's hybrid targets: `t` `[D]`, `value` `[D, 3]` (outcome, root,
    teacher), `policy_weight` and `value_weight` `[D]`. Fast turns of a playout-capped store take
    `fast`; a store without fast turns needs none."""
    band = _prestige_band(store.progress)
    is_fast = fast_rows(store)
    if fast is None and is_fast.any():
        raise ValueError("a playout-capped store needs a mix for its fast turns")

    def per_row(field):
        a, b = np.asarray(getattr(full, field), np.float32), np.asarray(getattr(fast or full, field), np.float32)
        if a.ndim == 0:
            return np.where(is_fast, b, a).astype(np.float32)
        return np.where(is_fast, b[band], a[band]).astype(np.float32)

    value = np.stack([per_row(name) for name in ("outcome", "root", "teacher")], axis=-1)
    return {"t": per_row("t"), "value": value, "td": per_row("td"),
            "policy_weight": per_row("policy_weight"), "value_weight": per_row("value_weight")}


def logit_fit(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None
) -> tuple[float, float]:
    """Newton fit of `sigmoid(a x + b)` to shares `y` in `[0, 1]`."""
    a, b = 1.0, 0.0
    for _ in range(12):
        p = 1.0 / (1.0 + np.exp(-(a * x + b)))
        residual = p - y
        w = p * (1.0 - p)
        if weights is not None:
            residual = weights * residual
            w = weights * w
        gradient = np.array([np.dot(residual, x), np.sum(residual)])
        hessian = np.array([[np.dot(w, x * x), np.dot(w, x)], [np.dot(w, x), np.sum(w)]])
        da, db = np.linalg.solve(hessian + 1e-9 * np.eye(2), gradient)
        a, b = a - da, b - db
    return float(a), float(b)


# Below this many fitted decisions a band keeps its roots as searched.
CALIBRATION_ROWS = 1000


def calibrated_roots(store: EvidenceStore) -> np.ndarray:
    """`[D]` float32 searched roots (win - loss, NaN unsearched) after the store's own calibration:
    per prestige band, the logistic map of the outcome on the root's win-share logit, fitted on the
    unresolved MAIN decisions of the band and applied to its every unresolved searched row (a proven
    root is already the outcome). A network fitted to its own searches under-rates decided early
    positions; the map restores what only the outcome term of a value target does otherwise, from
    two numbers per band instead of one outcome per row."""
    root = np.asarray(store.root, np.float64)
    searched = np.isfinite(root)
    share = np.clip((1 + np.where(searched, root, 0.0)) / 2, 1e-6, 1 - 1e-6)
    logit = np.log(share) - np.log1p(-share)
    band = _prestige_band(store.progress)
    unresolved = searched & ~np.asarray(store.resolved, bool)
    fitted = unresolved & (np.asarray(store.phase) == 0)
    score = np.asarray(store.score, np.float64)
    out = root.copy()
    for index in range(len(BAND_EDGES) + 1):
        rows = fitted & (band == index)
        if rows.sum() < CALIBRATION_ROWS or score[rows].min() == score[rows].max():
            continue
        a, b = logit_fit(logit[rows], score[rows])
        apply = unresolved & (band == index)
        out[apply] = np.tanh((a * logit[apply] + b) / 2)
    return out.astype(np.float32)


def trajectory_value_targets(
    store: EvidenceStore,
    td_lambda: float = 0.8,
    horizons: tuple[int, ...] = DEFAULT_FUTURE_HORIZONS,
    root: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Same-seat `TD_seat(td_lambda)` `[D]` and multi-horizon future searched win-share `[D, H]`
    targets in `[0, 1]` (float32, native C++). 2-4p symmetric. `root`: the roots the chain reads
    instead of the stored ones (`calibrated_roots`)."""
    return _trajectory_value_targets(
        np.ascontiguousarray(store.game, np.int64),
        np.ascontiguousarray(store.seat, np.uint8),
        np.ascontiguousarray(store.phase, np.uint8),
        np.ascontiguousarray(store.resolved, np.uint8),
        np.ascontiguousarray(store.score, np.float32),
        np.ascontiguousarray(store.root if root is None else root, np.float32),
        float(td_lambda),
        np.ascontiguousarray(horizons, np.uint32),
    )


def hybrid_policy(qpi, policy, t: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """`[M]` float16 `(1 - t) qpi + t policy`, `t` per decision, `counts` candidates per decision."""
    share = np.repeat(np.asarray(t, np.float32), counts)
    qpi_f = _stored_float16(qpi)
    pol_f = _stored_float16(policy)
    pol_f *= share
    np.subtract(np.float32(1.0), share, out=share)
    qpi_f *= share
    qpi_f += pol_f
    return qpi_f.astype(np.float16)


def hybrid_value(store: EvidenceStore, wdl, weights: np.ndarray, rows=slice(None),
                 td: np.ndarray | None = None, td_weight: np.ndarray | None = None,
                 root: np.ndarray | None = None) -> np.ndarray:
    """`[D, 3]` float32 `z outcome + a root + b wdl [+ d td_wdl]`; `weights` `[D, 3]` per row,
    `wdl` the teacher's mean on `rows`, optional `td` win-share `[D]` with weight `td_weight`;
    `root` `[D]` replaces the stored roots (`calibrated_roots`)."""
    score = np.asarray(store.score[rows])
    outcome = np.empty((len(score), 3), np.float32)
    outcome[:, 0] = score == 0
    outcome[:, 1] = score == 0.5
    outcome[:, 2] = score == 1
    root = np.asarray((store.root if root is None else root)[rows])
    if root.dtype == np.float32:
        finite = np.isfinite(root)
        searched = outcome.copy()
        searched[finite, 0] = (np.float32(1.0) - root[finite]) * np.float32(0.5)
        searched[finite, 1] = np.float32(0.0)
        searched[finite, 2] = (np.float32(1.0) + root[finite]) * np.float32(0.5)
    else:
        root_f = np.asarray(root, np.float64)
        searched = np.stack(((1 - root_f) / 2, np.zeros_like(root_f), (1 + root_f) / 2), axis=-1)
        searched = np.where(np.isfinite(root_f)[:, None], searched, outcome).astype(np.float32)
    w = np.asarray(weights, np.float32)
    out = w[:, 0:1] * outcome + w[:, 1:2] * searched + w[:, 2:3] * np.asarray(wdl, np.float32)
    if td is not None and td_weight is not None:
        share = np.clip(np.asarray(td, np.float32), np.float32(0.0), np.float32(1.0))
        tw = np.asarray(td_weight, np.float32)
        out[:, 0] += tw * (np.float32(1.0) - share)
        out[:, 2] += tw * share
    return out


def policy_surprise(offsets, target, prior) -> np.ndarray:
    """`[D]` float64 KL(target || prior) in nats via native C++."""
    return _policy_surprise(
        np.ascontiguousarray(offsets, np.int64),
        np.ascontiguousarray(target, np.float32),
        np.ascontiguousarray(prior, np.float32),
    )


def apply_surprise_weights(
    base_weight: np.ndarray, surprise: np.ndarray, alpha: float, cap: float,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Mean-preserving policy surprise reweighting over positive-weight rows in `mask`."""
    out = np.asarray(base_weight, np.float32).copy()
    if alpha <= 0.0:
        return out
    active = (out > 0.0) & np.isfinite(surprise)
    if mask is not None:
        active &= np.asarray(mask, bool)
    if not np.any(active):
        return out
    w = out[active].astype(np.float64)
    s = np.maximum(np.asarray(surprise[active], np.float64), 0.0)
    total_w = float(w.sum())
    mean_s = float(np.dot(w, s) / total_w)
    if mean_s <= 1e-12:
        return out
    factor = (1.0 - alpha) + alpha * np.minimum(s / mean_s, cap)
    norm = total_w / float(np.dot(w, factor))
    out[active] = (w * factor * norm).astype(np.float32)
    return out


__all__ = ["BAND_EDGES", "DEFAULT_FUTURE_HORIZONS", "Mix", "apply_surprise_weights", "calibrated_roots",
           "fast_rows", "hybrid_policy", "hybrid_value", "logit_fit", "policy_surprise",
           "regularised_targets", "row_mixes", "trajectory_value_targets", "value_targets"]
