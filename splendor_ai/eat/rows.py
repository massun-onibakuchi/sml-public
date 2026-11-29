"""Packed row layout shared by the policy-value graphs.

Two axes of these graphs are ragged.  Legal candidate counts per decision are
wildly uneven, and a decision presents only some of its fixed-capacity entity
rows: empty market, reserve and noble slots.  A padded `[batch, width]` grid spends
the arithmetic of its widest member on every row.  Both entry points therefore run
packed: one row per legal candidate and per present entity, a decision's rows
contiguous, no padding.  Every trainer (the supervised fit and PPO) packs its rows on
the host with `pack_decision_rows`, so the packed positions arrive with the batch as
`candidate_pad_index` and `entity_pad_index`, never from a device-side `nonzero`,
which would synchronize the training hot path once per step; the dense inference
entry derives them from its masks.

Every translation and its gradient is a pure `index_select`: gathers are
deterministic, need no atomics, and avoid `index_copy`, which is three orders of
magnitude slower than a gather of the same shape on Metal.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
from torch import Tensor

from splendor_ai.bindings._cppsml import _ragged_candidate_indices

MASKED_LOGIT = -1.0e9


def pack_state_rows(columns: Mapping[str, Any], indices: np.ndarray) -> dict[str, np.ndarray]:
    """Packed state inputs shared by the value and joint policy-value paths."""
    # Present entities only, each at its own state slot, so `entity_reference_indices`
    # still address the encoded state directly.
    entity_count, entity_width = columns["entity_tokens"].shape[1:]
    rows, slots = np.nonzero(columns["entity_masks"][indices])
    return {
        "entity_tokens": columns["entity_tokens"].reshape(-1, entity_width)[
            indices[rows] * entity_count + slots
        ],
        "entity_pad_index": rows * entity_count + slots,
        "unknown_cards": np.asarray(columns["unknown_cards"][indices]),
        "pool_card_tokens": np.array(columns["pool_card_tokens"]),
        "decision_context": np.asarray(columns["decision_context"][indices]),
    }


def pack_decision_rows(
    columns: Mapping[str, Any], indices: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """The packed entry's inputs for decision rows `indices` of columnar storage.

    Per decision: `entity_tokens [R, E, W]`, `entity_masks [R, E]`, `unknown_cards [R, C]`
    and `decision_context [R, D]`; per candidate, flat behind `candidate_offsets [R + 1]`:
    `candidate_action_tokens`, `entity_reference_indices` and `eligible_nobles`; one
    `pool_card_tokens` table. A column is an array, or anything that gathers rows by an
    integer index array and reshapes like one (a cache's segmented columns). One ragged
    gather per column instead of a slice per row. Returns the inputs and `gather`, the
    flat positions of the batch's candidates in batch order, with which a caller gathers
    its own per-candidate columns.
    """
    offsets = columns["candidate_offsets"]
    begins = offsets[indices].astype(np.int64)
    counts = offsets[indices + 1].astype(np.int64) - begins
    width = int(counts.max())
    # Build both index spaces in one native pass, without candidate-sized temporaries.
    gather, candidate_pad_index = _ragged_candidate_indices(begins, counts, width)
    inputs = {
        **pack_state_rows(columns, indices),
        "candidate_action_tokens": columns["candidate_action_tokens"][gather],
        "entity_reference_indices": columns["entity_reference_indices"][gather],
        "candidate_pad_index": candidate_pad_index,
        "action_masks": np.arange(width, dtype=np.int64)[None, :] < counts[:, None],
        "eligible_nobles": columns["eligible_nobles"][gather],
    }
    return inputs, gather


def _gather_with_fill(rows: Tensor, gather_index: Tensor, fill: float) -> Tensor:
    """Read `gather_index` from `rows`, where the row past the end holds `fill`."""
    source = torch.cat((rows, rows.new_full((1, rows.shape[-1]), fill)), dim=0)
    return source.index_select(0, gather_index)


class _PadRows(torch.autograd.Function):
    """Packed rows to the padded grid; absent slots take `fill`."""

    @staticmethod
    def forward(
        ctx: Any,
        rows: Tensor,
        pad_index: Tensor,
        gather_index: Tensor,
        fill: float,
    ) -> Tensor:
        ctx.save_for_backward(pad_index)
        return _gather_with_fill(rows, gather_index, fill)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor):
        (pad_index,) = ctx.saved_tensors
        return gradient.index_select(0, pad_index), None, None, None


class _UnpadRows(torch.autograd.Function):
    """Padded grid to packed rows; the padding gradient is discarded."""

    @staticmethod
    def forward(
        ctx: Any, padded: Tensor, pad_index: Tensor, gather_index: Tensor
    ) -> Tensor:
        ctx.save_for_backward(gather_index)
        return padded.index_select(0, pad_index)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor):
        (gather_index,) = ctx.saved_tensors
        return _gather_with_fill(gradient, gather_index, 0.0), None, None


class _BroadcastRows(torch.autograd.Function):
    """Repeat a per-decision row for each of its candidates.

    ``index_select`` alone would leave a backward ``index_add_`` over colliding
    indices: CUDA atomics, so run-to-run nondeterministic.  Padding the incoming
    gradient and reducing the padded axis is deterministic instead.
    """

    @staticmethod
    def forward(
        ctx: Any,
        per_row: Tensor,
        row_index: Tensor,
        gather_index: Tensor,
        batch_size: int,
        width: int,
    ) -> Tensor:
        ctx.save_for_backward(gather_index)
        ctx.padded_shape = (batch_size, width, per_row.shape[-1])
        return per_row.index_select(0, row_index)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor):
        (gather_index,) = ctx.saved_tensors
        return (
            _gather_with_fill(gradient, gather_index, 0.0)
            .view(ctx.padded_shape)
            .sum(dim=1),
            None,
            None,
            None,
            None,
        )


class RowLayout:
    """Translation between packed rows and the padded `[batch, width]` grid."""

    __slots__ = ("batch_size", "width", "pad_index", "_gather_index", "_row_index")

    def __init__(self, batch_size: int, width: int, pad_index: Tensor) -> None:
        self.batch_size = batch_size
        self.width = width
        self.pad_index = pad_index
        self._gather_index: Tensor | None = None
        self._row_index: Tensor | None = None

    def _gather(self) -> Tensor:
        """Packed row feeding each padded slot; absent slots read past the end."""
        if self._gather_index is None:
            rows = self.pad_index.shape[0]
            gather = torch.full(
                (self.batch_size * self.width,),
                rows,
                dtype=torch.int64,
                device=self.pad_index.device,
            )
            gather[self.pad_index] = torch.arange(
                rows, dtype=torch.int64, device=self.pad_index.device
            )
            self._gather_index = gather
        return self._gather_index

    def _rows(self) -> Tensor:
        """Decision row of each packed row."""
        if self._row_index is None:
            self._row_index = torch.div(
                self.pad_index, self.width, rounding_mode="floor"
            )
        return self._row_index

    def occupancy(self) -> Tensor:
        """`[batch, width]` mask of the grid slots the packed rows occupy."""
        occupied = torch.zeros(
            (self.batch_size * self.width,),
            dtype=torch.bool,
            device=self.pad_index.device,
        )
        occupied[self.pad_index] = True
        return occupied.view(self.batch_size, self.width)

    def chunks(self, size: int) -> tuple[RowLayout, Tensor]:
        """Re-grid the packed rows as `size`-wide chunks, each of one decision.

        A decision's rows fill `ceil(count / size)` consecutive chunks, so a
        grid padded to `size` replaces one padded to the widest decision.
        Returns the chunk layout and each chunk's decision row.  The chunk count
        is the shape-only bound `batch + rows // size`, so no device value is
        read on the host; the chunks past the last decision's stay empty and
        are assigned to the last decision.
        """
        rows = self.pad_index.shape[0]
        count = self.batch_size + rows // size
        device = self.pad_index.device
        per_decision = self.occupancy().sum(dim=1)
        decisions = self._rows()
        first_row = torch.cumsum(per_decision, 0) - per_decision
        rank = torch.arange(rows, device=device) - first_row.index_select(0, decisions)
        chunk_count = torch.div(per_decision + size - 1, size, rounding_mode="floor")
        chunk_end = torch.cumsum(chunk_count, 0)
        chunk = (chunk_end - chunk_count).index_select(0, decisions) + torch.div(
            rank, size, rounding_mode="floor"
        )
        owners = torch.searchsorted(
            chunk_end, torch.arange(count, device=device), right=True
        ).clamp_max(self.batch_size - 1)
        return RowLayout(count, size, chunk * size + rank % size), owners

    def pad(self, rows: Tensor, fill: float = 0.0) -> Tensor:
        """Packed rows to the padded `[batch, width, columns]` grid."""
        return _PadRows.apply(rows, self.pad_index, self._gather(), fill).view(
            self.batch_size, self.width, rows.shape[-1]
        )

    def unpad(self, padded: Tensor) -> Tensor:
        """Padded `[batch, width, columns]` grid back to packed rows."""
        return _UnpadRows.apply(
            padded.reshape(self.batch_size * self.width, padded.shape[-1]),
            self.pad_index,
            self._gather(),
        )

    def broadcast(self, per_row: Tensor) -> Tensor:
        """Per-decision `[batch, columns]` to one value per packed row."""
        return _BroadcastRows.apply(
            per_row, self._rows(), self._gather(), self.batch_size, self.width
        )

    def broadcast_index(self, per_row: Tensor) -> Tensor:
        """Per-decision `[batch, 1]` integer column, shaped to add to packed rows."""
        return per_row.index_select(0, self._rows())

    def logits(self, scores: Tensor) -> Tensor:
        """Candidate scores to padded `[batch, width]` logits.

        Absent candidates carry `MASKED_LOGIT`, whose float32 softmax
        probability is zero.
        """
        return _PadRows.apply(
            scores.float().unsqueeze(-1),
            self.pad_index,
            self._gather(),
            MASKED_LOGIT,
        ).view(self.batch_size, self.width)


__all__ = ["MASKED_LOGIT", "RowLayout", "pack_decision_rows", "pack_state_rows"]
