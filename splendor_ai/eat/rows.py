"""Packed row layout shared by the policy-value graphs.

One row per legal candidate and present entity, each decision contiguous. Trainers pack
on the host (`pack_decision_rows`) so pad indices never need a hot-path device `nonzero`.
Gradients reduce per decision, so no write collides.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

MASKED_LOGIT = -1.0e9


def _gather_with_fill(rows: Tensor, gather_index: Tensor, fill: float) -> Tensor:
    source = torch.cat((rows, rows.new_full((1, rows.shape[-1]), fill)), dim=0)
    return source.index_select(0, gather_index)


class _PadRows(torch.autograd.Function):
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
    """Padding gradient discarded."""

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


class _SegmentSum(torch.autograd.Function):
    """Without saving features for backward."""

    @staticmethod
    def forward(ctx: Any, rows: Tensor, lengths: Tensor, owners: Tensor) -> Tensor:
        ctx.save_for_backward(owners)
        return torch.segment_reduce(rows, "sum", lengths=lengths, unsafe=True)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor):
        (owners,) = ctx.saved_tensors
        return gradient.index_select(0, owners), None, None


class _BroadcastRows(torch.autograd.Function):
    """Backward reduces per decision, avoiding `index_add_` atomics."""

    @staticmethod
    def forward(
        ctx: Any,
        per_row: Tensor,
        row_index: Tensor,
        reduction_index: Tensor,
        padded_shape: tuple[int, int, int] | None,
    ) -> Tensor:
        ctx.save_for_backward(reduction_index)
        ctx.padded_shape = padded_shape
        return per_row.index_select(0, row_index)

    @staticmethod
    def backward(ctx: Any, gradient: Tensor):
        (index,) = ctx.saved_tensors
        if ctx.padded_shape is None:
            summed = torch.segment_reduce(gradient, "sum", lengths=index, unsafe=True)
        else:
            summed = _gather_with_fill(gradient, index, 0.0).view(ctx.padded_shape).sum(dim=1)
        return summed, None, None, None


class RowLayout:
    """Packed rows <-> padded `[batch, width]` grid."""

    __slots__ = ("batch_size", "width", "pad_index", "_gather_index", "_row_index", "_lengths")

    def __init__(
        self, batch_size: int, width: int, pad_index: Tensor, *, lengths: Tensor | None = None
    ) -> None:
        self.batch_size = batch_size
        self.width = width
        self.pad_index = pad_index
        # Backends with native segmented reductions only.
        self._lengths = lengths
        self._gather_index: Tensor | None = None
        self._row_index: Tensor | None = None

    def _gather(self) -> Tensor:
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
        if self._row_index is None:
            self._row_index = torch.div(
                self.pad_index, self.width, rounding_mode="floor"
            )
        return self._row_index

    def occupancy(self) -> Tensor:
        occupied = torch.zeros(
            (self.batch_size * self.width,),
            dtype=torch.bool,
            device=self.pad_index.device,
        )
        occupied[self.pad_index] = True
        return occupied.view(self.batch_size, self.width)

    def chunks(self, size: int) -> tuple[RowLayout, Tensor]:
        """Re-grid as `size`-wide single-decision chunks; returns the layout and chunk
        owners. Count is the shape-only bound `batch + rows // size` (no host sync);
        surplus chunks are empty, owned by the last decision."""
        rows = self.pad_index.shape[0]
        count = self.batch_size + rows // size
        device = self.pad_index.device
        per_decision = self._lengths if self._lengths is not None else self.occupancy().sum(dim=1)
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
        return _PadRows.apply(rows, self.pad_index, self._gather(), fill).view(
            self.batch_size, self.width, rows.shape[-1]
        )

    def unpad(self, padded: Tensor) -> Tensor:
        return _UnpadRows.apply(
            padded.reshape(self.batch_size * self.width, padded.shape[-1]),
            self.pad_index,
            self._gather(),
        )

    def sum_rows(self, rows: Tensor) -> Tensor:
        """Packed CUDA never expands a width-sized grid."""
        if self._lengths is not None:
            return _SegmentSum.apply(rows, self._lengths, self._rows())
        return self.pad(rows).sum(dim=1)

    def broadcast(self, per_row: Tensor) -> Tensor:
        # Avoid half-precision accumulation of long runs.
        if self._lengths is not None and per_row.dtype == torch.float32:
            return _BroadcastRows.apply(per_row, self._rows(), self._lengths, None)
        shape = (self.batch_size, self.width, per_row.shape[-1])
        return _BroadcastRows.apply(per_row, self._rows(), self._gather(), shape)

    def broadcast_index(self, per_row: Tensor) -> Tensor:
        return per_row.index_select(0, self._rows())

    def logits(self, scores: Tensor) -> Tensor:
        """Absent candidates carry `MASKED_LOGIT` (zero float32 probability)."""
        return _PadRows.apply(
            scores.float().unsqueeze(-1),
            self.pad_index,
            self._gather(),
            MASKED_LOGIT,
        ).view(self.batch_size, self.width)


__all__ = ["MASKED_LOGIT", "RowLayout"]
