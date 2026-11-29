"""Mean side-to-move value of a learner checkpoint over prepared training rows.

A fixed row set distinguishes value-head drift from changes in replay composition.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import torch

from splendor_ai.eat.layout import WDL_CLASS_ORDER
from splendor_ai.nnue.model import NnuePolicyValueModel
from splendor_ai.preparation.cache import PreparedCache
from splendor_ai.training.checkpoint import LearnerCheckpoint

_BATCH_ROWS = 1024
_ValueReader = Callable[[Mapping[str, torch.Tensor], int], torch.Tensor]


@torch.inference_mode()
def checkpoint_actor_values(checkpoint: LearnerCheckpoint, device: str) -> _ValueReader:
    """Freeze a reader for the diagnostic's entire bank and replay window."""
    model = checkpoint.model()
    if isinstance(model, NnuePolicyValueModel):
        value = model.value.to(device).eval()
        table = value.table()

        def nnue_values(batch, decisions):
            offsets = batch["value_offsets"]
            seats = len(offsets) // decisions
            scores = value.scores_from_table(table, batch["value_rows"], offsets, decisions, seats)
            return (seats * scores.float().softmax(-1)[:, 0] - 1) / (seats - 1)

        return nnue_values

    model.to(device).eval()
    win, loss = WDL_CLASS_ORDER.index("win"), WDL_CLASS_ORDER.index("loss")

    def eat_values(batch, decisions):
        wdl = model.value_packed(**batch).float().softmax(-1)
        return wdl[:, win] - wdl[:, loss]

    return eat_values


def main_decision_rows(cache: PreparedCache, source_index: int) -> np.ndarray:
    """Training rows of one source at MAIN decisions with more than one candidate."""
    rows = cache.rows("train")
    rows = rows[cache.row_values("source_index", rows) == source_index]
    return rows[cache.main_mask(rows) & (cache.candidate_counts(rows) > 1)]


@torch.inference_mode()
def mean_actor_value(
    values: _ValueReader, cache: PreparedCache, rows: np.ndarray, device: str | torch.device,
) -> float:
    """Mean expected utility of the acting seat. Reduce on-device before transferring."""
    if not len(rows):
        raise ValueError("mean value needs at least one row")
    total = torch.zeros((), device=device)
    for start in range(0, len(rows), _BATCH_ROWS):
        chunk = rows[start : start + _BATCH_ROWS]
        batch = {
            name: torch.from_numpy(np.ascontiguousarray(value)).to(device)
            for name, value in cache.value_batch(chunk).items()
        }
        total += values(batch, len(chunk)).sum()
    return float(total / len(rows))


__all__ = ["checkpoint_actor_values", "main_decision_rows", "mean_actor_value"]
