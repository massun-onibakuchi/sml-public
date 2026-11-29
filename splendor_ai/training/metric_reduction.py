"""Row-weighted evaluation totals, retained on the device until epoch completion."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor


class EvaluationTotals:
    """Overall, source and phase means with no batch-time host reads.

    Fixed-size index reductions avoid boolean indexing's dynamic output shape. PyTorch
    supplies deterministic CUDA index_add when the evaluation trainer enables it.
    In-place FP32 sums stay FP32 under autocast; counts remain exact int64 values.
    """

    def __init__(self, source_count: int) -> None:
        self._groups = ("", *(f"source_{i}/" for i in range(source_count)), "main/", "cleanup/")
        self._names: tuple[str, ...] = ()
        self._sums: Tensor | None = None
        self._counts: Tensor | None = None

    def update(
        self, rows: Mapping[str, Tensor], source: Tensor, cleanup: Tensor
    ) -> None:
        values = torch.stack([value.detach().float() for value in rows.values()], dim=1)
        if self._sums is None:
            self._names = tuple(rows)
            self._sums = values.new_zeros((len(self._groups), len(self._names)))
            self._counts = torch.zeros(len(self._groups), dtype=torch.int64, device=values.device)
        source = source.to(torch.int64) + 1
        phase = cleanup.to(torch.int64) + len(self._groups) - 2
        ones = torch.ones_like(source)
        self._sums[0].add_(values.sum(dim=0))
        self._counts[0].add_(values.shape[0])
        for group in (source, phase):
            self._sums.index_add_(0, group, values)
            self._counts.index_add_(0, group, ones)

    def means(self, split: str) -> dict[str, float]:
        if self._sums is None:
            return {}
        means = self._sums / self._counts.clamp_min(1).unsqueeze(1)
        # One device-to-host transfer for values and presence; absent groups emit no keys.
        packed = torch.cat((means, (self._counts > 0).unsqueeze(1)), dim=1).cpu().tolist()
        return {
            f"{split}/{group}{name}": value
            for group, row in zip(self._groups, packed, strict=True)
            if row[-1]
            for name, value in zip(self._names, row[:-1], strict=True)
        }


__all__ = ["EvaluationTotals"]
