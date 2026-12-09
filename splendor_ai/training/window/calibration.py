"""World-leaf calibration of a fitted network (docs/specs/search.md#world-valued-leaves).

An own-world leaf backs up the network's WDL on the privileged view. The calibration is the affine
map `a x + b` of that view's win-share logit `x` that minimises the outcome log loss on a window's
hold-out decisions (unresolved MAIN, another seat concealing a reserve): states the network never
fitted. The report also carries, overall and per hold-out (all rows and leader prestige below 7), the
raw and calibrated loss and signed error of the world view, the calibrated ones fitted on the other
hold-outs when there are several.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from splendor_ai.preparation.evidence.labels import logit_fit
from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.preparation.evidence.trajectory import write_trajectory_targets
from splendor_ai.training.checkpoint import load_eat_model
from splendor_ai.training.window.data import Loader, Source, Window
from splendor_ai.training.window.generation import window_partitions
from splendor_ai.training.window.metrics import prestige
from splendor_ai.training.world import world_batch


@torch.inference_mode()
def _world_logits(model, store: EvidenceStore, concealed: np.ndarray, rows: np.ndarray, device,
                  batch: int = 2048, *, known_world: bool = False) -> np.ndarray:
    window = Window([Source(store)], device)
    state_only = model.value_pool_heads is None and model.action_context_heads is None
    out = np.empty(len(rows), np.float64)
    for low, host in zip(range(0, len(rows), batch), Loader(window, rows, batch), strict=True):
        feed = window.feed(host)
        high = low + len(feed["action_masks"])
        feed["aux_concealed"] = torch.from_numpy(np.ascontiguousarray(concealed[rows[low:high]])).to(window.device)
        inputs, index = world_batch(feed, keep_concealed=not known_world, include_candidates=not state_only)
        if len(index) != high - low:
            raise ValueError("a selected decision has no world view")
        raw_wdl = model.value_packed(**inputs) if state_only else model.forward_packed(**inputs)[1]
        wdl = raw_wdl.float().softmax(-1)
        share = (wdl[:, 2] + 0.5 * wdl[:, 1]).double().clamp(1e-6, 1 - 1e-6)
        out[low:high] = (share.log() - (-share).log1p()).cpu().numpy()
    return out


def _fit_2p(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic regression `sigmoid(a x + b)` on outcomes `y` (a draw is one half)."""
    return logit_fit(x, y)


def _fit_4p(x: np.ndarray, opp2: np.ndarray, prog: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    """4-parameter banded logistic calibration `sigmoid(scale * x + bias + two_plus_bias * opp2 + progress_bias * prog)`."""
    opp2_n = int(opp2.sum())
    use_opp2 = 20 <= opp2_n <= len(x) - 20
    use_prog = float(np.std(prog)) >= 1e-6 and len(x) >= 40
    if not use_opp2 and not use_prog:
        scale, bias = _fit_2p(x, y)
        return scale, bias, 0.0, 0.0
    cols = [x, np.ones_like(x)]
    idx_opp2 = idx_prog = None
    if use_opp2:
        idx_opp2 = len(cols)
        cols.append(opp2.astype(np.float64))
    if use_prog:
        idx_prog = len(cols)
        cols.append(prog.astype(np.float64))
    design = torch.from_numpy(np.column_stack(cols))
    yt = torch.from_numpy(y)
    init = [1.0] + [0.0] * (len(cols) - 1)
    w = torch.tensor(init, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([w], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(design @ w, yt)
        loss.backward()
        return loss

    optimizer.step(closure)
    coeffs = w.detach().tolist()
    return (
        float(coeffs[0]),
        float(coeffs[1]),
        float(coeffs[idx_opp2]) if idx_opp2 is not None else 0.0,
        float(coeffs[idx_prog]) if idx_prog is not None else 0.0,
    )


def _apply_4p(x: np.ndarray, opp2: np.ndarray, prog: np.ndarray,
              coeffs: tuple[float, float, float, float]) -> np.ndarray:
    scale, bias, two_plus, progress_bias = coeffs
    return scale * x + bias + two_plus * opp2 + progress_bias * prog


def _statistics(logit: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if not len(logit):
        return {"mnat": float("nan"), "signed_error": float("nan")}
    return {"mnat": float(1000 * (np.logaddexp(0, logit) - y * logit).mean()),
            "signed_error": float((2 / (1 + np.exp(-logit)) - 1 - (2 * y - 1)).mean())}


def calibration_holds(plan: Path, stores: Path, targets: Path) -> list[tuple[str, EvidenceStore, list[Path], Path]]:
    """The plan's hold-outs as `world_leaf_calibration` reads them: name, store, chunks and the directory
    of their concealed-card target under `targets`."""
    return [(part.name, EvidenceStore(part.store), part.chunks, targets / "concealed" / part.store.name)
            for part in window_partitions(plan, stores, held_out=True)]


def world_leaf_calibration(checkpoint: Path, holds: Sequence[tuple[str, EvidenceStore, Sequence[Path], Path]],
                           device: str = "cuda", workers: int = 4, *, known_world: bool = False,
                           model: torch.nn.Module | None = None) -> dict:
    """`holds`: `(name, store, its chunks, a directory for its concealed-card target)` per hold-out.
    `known_world=True` evaluates `WorldLeaves::OwnKnown` (`CONCEALED_COLUMN = 0` on revealed opponent
    reserves)."""
    model = load_eat_model(checkpoint).eval().to(device) if model is None else model.eval().to(device)
    logits, outcomes, early, opp2s, progs = [], [], [], [], []
    for _, store, chunks, target in holds:
        if not (target / "concealed.npy").is_file():
            write_trajectory_targets(store, list(chunks), target, workers=workers, columns={"concealed"})
        concealed = np.load(target / "concealed.npy", mmap_mode="r")
        opp_count = (np.asarray(concealed) >= 0).sum(axis=1)
        rows = np.flatnonzero(store.main() & (opp_count > 0))
        logits.append(_world_logits(model, store, concealed, rows, device, known_world=known_world))
        outcomes.append(np.asarray(store.score, np.float64)[rows])
        early.append(prestige(store)[rows] < 7)
        opp2s.append(opp_count[rows] >= 2)
        progs.append(np.asarray(store.progress, np.float64)[rows])
    x, y = np.concatenate(logits), np.concatenate(outcomes)
    opp2, prog = np.concatenate(opp2s), np.concatenate(progs)
    if not len(x):
        raise ValueError("no hold-out decision has a concealed reserve of another seat")
    scale_2p, bias_2p = _fit_2p(x, y)
    coeffs_4p = _fit_4p(x, opp2, prog, y)
    scale, bias, two_plus_bias, progress_bias = coeffs_4p
    held_4p, held_2p = [], []
    for k in range(len(holds)):
        if len(holds) == 1:
            a2, b2 = scale_2p, bias_2p
            c4 = coeffs_4p
        else:
            ox = np.concatenate(logits[:k] + logits[k + 1:])
            oy = np.concatenate(outcomes[:k] + outcomes[k + 1:])
            oo = np.concatenate(opp2s[:k] + opp2s[k + 1:])
            op = np.concatenate(progs[:k] + progs[k + 1:])
            a2, b2 = _fit_2p(ox, oy)
            c4 = _fit_4p(ox, oo, op, oy)
        held_2p.append(a2 * logits[k] + b2)
        held_4p.append(_apply_4p(logits[k], opp2s[k], progs[k], c4))
    cal_4p = np.concatenate(held_4p)
    cal_2p = np.concatenate(held_2p)
    report = {
        "scale": scale,
        "bias": bias,
        "two_plus_bias": two_plus_bias,
        "progress_bias": progress_bias,
        "known_world": known_world,
        "rows": int(len(x)),
        "opp2_rows": int(opp2.sum()),
        "raw": _statistics(x, y),
        "calibrated": _statistics(cal_4p, y),
        "affine_2p": {"scale": scale_2p, "bias": bias_2p, "calibrated": _statistics(cal_2p, y)},
        "holds": {},
    }
    if opp2.any():
        report["raw_opp2"] = _statistics(x[opp2], y[opp2])
        report["calibrated_opp2"] = _statistics(cal_4p[opp2], y[opp2])
    for (name, *_), raw, fitted, outcome, low, o2 in zip(holds, logits, held_4p, outcomes, early, opp2s, strict=True):
        entry = {"rows": int(len(raw)), "raw": _statistics(raw, outcome),
                 "calibrated": _statistics(fitted, outcome),
                 "raw_p_lt7": _statistics(raw[low], outcome[low]),
                 "calibrated_p_lt7": _statistics(fitted[low], outcome[low])}
        if o2.any():
            entry["opp2_rows"] = int(o2.sum())
            entry["raw_opp2"] = _statistics(raw[o2], outcome[o2])
            entry["calibrated_opp2"] = _statistics(fitted[o2], outcome[o2])
        report["holds"][name] = entry
    return report


__all__ = ["calibration_holds", "world_leaf_calibration"]
