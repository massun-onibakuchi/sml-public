"""Policy and value targets of evidence stores, made at fit time from the stored search evidence.

**Policy.** On rows whose stored target is the root's raw visit share (`visit_share`):

    qpi = 0.9 pi_bar(N, Q; P_A, v_A) + 0.1 N / sum N

with `N`, `Q` the root's stored visits and mean action values and `P_A`, `v_A = p_win - p_loss`
the anchor network's policy and value on the row. `pi_bar` is the regularised policy PUCT's
visits approximate (Grill et al., ICML 2020), `lam P / (alpha - Qt)` with
`lam = c_puct sqrt(N_tot) / (K + N_tot)` and `alpha` making it sum to one, over values `Qt`
completed and shrunk toward the search's `v_mix` (`Qt = (N Q + k v_mix) / (N + k)` when visited,
`v_mix` otherwise). Other rows (resolved and CLEANUP roots, proven-loss exclusions) keep their
stored target. Anchored at the row's generator it reproduces the stored `qpi`; anchored at the
newest network it re-reads the same search through the newest prior.

**Value.** `(1 - w) onehot(outcome) + w [(1 - r) / 2, 0, (1 + r) / 2]` with `r` the searched root
value (`w = 0.75` by default); a draw is its own outcome class.
"""
from __future__ import annotations

import numpy as np
import torch

from splendor_ai.preparation.evidence.store import EvidenceStore

C_PUCT, SHRINK, BISECTION_STEPS, RAW_SHARE = 0.75, 2.0, 60, 0.1
BLOCK_CANDIDATES = 8_000_000


def _segment_sum(values, owner, size):
    return torch.zeros(size, dtype=values.dtype, device=values.device).index_add_(0, owner, values)


def _segment_max(values, owner, size):
    out = torch.full((size,), -torch.inf, dtype=values.dtype, device=values.device)
    return out.scatter_reduce(0, owner, values, "amax")


def pi_bar(offsets, n, q, prior, value):
    """The regularised policy over one block of decisions (float64 tensors on one device,
    `offsets` from zero)."""
    size = len(offsets) - 1
    counts = offsets[1:] - offsets[:-1]
    owner = torch.repeat_interleave(torch.arange(size, device=n.device), counts)
    visited = n > 0
    q = torch.nan_to_num(q)
    total = _segment_sum(n, owner, size)
    weighted = _segment_sum(torch.where(visited, prior * q, 0.0), owner, size)
    mass = _segment_sum(torch.where(visited, prior, 0.0), owner, size)
    v_mix = (value + total * weighted / mass.clamp_min(1e-12)) / (1 + total)
    shrunk = torch.where(visited, (n * q + SHRINK * v_mix[owner]) / (n + SHRINK).clamp_min(1e-300),
                         v_mix[owner])
    lam = C_PUCT * torch.sqrt(total) / (counts + total)
    low = _segment_max(shrunk + lam[owner] * prior, owner, size)
    high = _segment_max(shrunk, owner, size) + lam
    weight = lam[owner] * prior
    for _ in range(BISECTION_STEPS):
        alpha = (low + high) / 2
        above = _segment_sum(weight / (alpha[owner] - shrunk).clamp_min(1e-12), owner, size) > 1
        low, high = torch.where(above, alpha, low), torch.where(above, high, alpha)
    target = weight / (high[owner] - shrunk).clamp_min(1e-12)
    return target / _segment_sum(target, owner, size).clamp_min(1e-300)[owner]


def regularised_targets(offsets, n, q, prior, value, rewrite, stored, device="cpu"):
    """`[M]` float32 targets: `0.9 pi_bar + 0.1 N / sum N` on the decisions `rewrite` marks,
    `stored` elsewhere, in blocks of about `BLOCK_CANDIDATES` candidates."""
    if torch.device(device).type == "mps":              # no float64 on MPS
        device = "cpu"
    offsets = np.asarray(offsets, np.int64)
    out = np.asarray(stored, np.float32).copy()
    low, decisions = 0, len(offsets) - 1
    while low < decisions:
        high = int(np.searchsorted(offsets, offsets[low] + BLOCK_CANDIDATES, side="right")) - 1
        high = min(max(high, low + 1), decisions)
        first, last = int(offsets[low]), int(offsets[high])
        if first == last:
            low = high
            continue

        def t(array):
            return torch.from_numpy(np.ascontiguousarray(array, np.float64)).to(device)
        block = torch.from_numpy(offsets[low: high + 1] - first).to(device)
        visits = t(n[first:last])
        bar = pi_bar(block, visits, t(q[first:last]), t(prior[first:last]), t(value[low:high]))
        owner = torch.repeat_interleave(torch.arange(high - low, device=visits.device),
                                        block[1:] - block[:-1])
        share = visits / _segment_sum(visits, owner, high - low).clamp_min(1)[owner]
        label = ((1 - RAW_SHARE) * bar + RAW_SHARE * share).float().cpu().numpy()
        rows = np.repeat(np.asarray(rewrite[low:high], bool), np.diff(offsets[low: high + 1]))
        out[first:last] = np.where(rows, label, out[first:last])
        low = high
    return out


def anchored_policy(store: EvidenceStore, prior: np.ndarray, value: np.ndarray,
                    device="cpu") -> np.ndarray:
    """`[M]` float32 policy targets of `store` anchored at a network whose per-candidate
    policy is `prior` and per-decision `p_win - p_loss` is `value`."""
    return regularised_targets(store.offsets, store.n, store.q, prior, value,
                               store.visit_share, store.qpi, device)


def value_targets(store: EvidenceStore, search_weight: float = 0.75, rows=slice(None)) -> np.ndarray:
    """`[D, 3]` float32 `[loss, draw, win]` targets (module docstring)."""
    score = np.asarray(store.score[rows], np.float64)
    outcome = np.stack((score == 0, score == 0.5, score == 1), axis=-1).astype(np.float64)
    searched_root = store.root[rows]
    root = np.nan_to_num(np.asarray(searched_root, np.float64))
    searched = np.stack(((1 - root) / 2, np.zeros_like(root), (1 + root) / 2), axis=-1)
    weight = np.where(np.isnan(searched_root), 0.0, search_weight)[:, None]
    return ((1 - weight) * outcome + weight * searched).astype(np.float32)


__all__ = ["anchored_policy", "pi_bar", "regularised_targets", "value_targets"]
