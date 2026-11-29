"""Deterministic row order and cache collation for Lightning."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from splendor_ai.bindings._cppsml import _training_row_permutation
from splendor_ai.preparation.cache import PreparedCache, open_prepared_cache

# Evaluation has no backward/optimizer state, so it can use a wider batch than
# training without changing the resolved run.  Keep this local to the loader
# rather than adding an execution-only field to the training contract.
_EVALUATION_BATCH_MULTIPLIER = 4
_EVALUATION_BATCH_MAXIMUM = 2048


class _PreparedRows(Dataset[dict[str, np.ndarray]]):
    """A compact split view of the cache whose items are whole batches: each index is an
    array of positions into `rows` (`_RowBatches`), fetched with one cache lookup that
    preserves its order and keeps candidate payloads packed until after device transfer."""

    def __init__(
        self,
        rows: np.ndarray,
        cache: PreparedCache,
        *,
        split: str | None = None,
    ) -> None:
        self.rows = np.asarray(rows, dtype=np.int64)
        self.cache = cache
        self.split = split

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, positions: np.ndarray) -> dict[str, np.ndarray]:
        return self.cache.batch(self.rows[positions])

    def __getstate__(self) -> dict[str, Any]:
        """Pass only cache identity to spawned workers, not mapped arrays."""
        state: dict[str, Any] = {
            "cache_root": self.cache.root,
            "cache_key": self.cache.cache_key,
            "split": self.split,
        }
        if self.split is None:
            state["rows"] = self.rows
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.cache = open_prepared_cache(state["cache_root"], state["cache_key"])
        self.split = state["split"]
        self.rows = (
            self.cache.rows(self.split)
            if self.split is not None
            else np.asarray(state["rows"], dtype=np.int64)
        )


class _RowBatches(Sampler[np.ndarray]):
    """Positions `[0, row_count)` as consecutive `batch_size` slices, one index array per
    batch and never one Python integer per row: in order, or with a `sample_order_seed`
    in the epoch's native training row order (`set_epoch`). `set_batch_offset` makes the
    next iteration start at that batch, resuming an interrupted epoch."""

    def __init__(
        self, row_count: int, batch_size: int, sample_order_seed: int | None = None
    ) -> None:
        self.row_count = row_count
        self.batch_size = batch_size
        self.sample_order_seed = sample_order_seed
        self.epoch = 0
        self._batch_offset = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def set_batch_offset(self, batch_offset: int) -> None:
        self._batch_offset = batch_offset

    def __iter__(self) -> Iterator[np.ndarray]:
        first = self._batch_offset * self.batch_size
        self._batch_offset = 0
        order = (
            np.arange(self.row_count, dtype=np.int64)
            if self.sample_order_seed is None
            else _training_row_permutation(self.sample_order_seed, self.epoch, self.row_count)
        )
        for start in range(first, self.row_count, self.batch_size):
            yield order[start : start + self.batch_size]

    def __len__(self) -> int:
        # Full-epoch length: Lightning restores and advances absolute batch_idx.
        return -(-self.row_count // self.batch_size)


class _StatefulTrainingLoader(DataLoader):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._epoch_index = 0
        self._next_batch_index = 0
        self._resume_batch_index = 0

    def __iter__(self):
        resume = self._resume_batch_index
        self.sampler.set_batch_offset(resume)
        iterator = super().__iter__()
        self._epoch_index = self.sampler.epoch
        self._resume_batch_index = 0
        self._next_batch_index = resume
        for batch in iterator:
            self._next_batch_index += 1
            yield batch
        self._epoch_index = self.sampler.epoch + 1
        self._next_batch_index = 0

    def state_dict(self) -> dict[str, int]:
        epoch = self._epoch_index
        next_batch = self._next_batch_index
        if next_batch == len(self):
            epoch += 1
            next_batch = 0
        return {"epoch_index": epoch, "next_batch_index": next_batch}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if set(state_dict) != {"epoch_index", "next_batch_index"}:
            raise ValueError("training loader state is invalid")
        epoch = state_dict["epoch_index"]
        next_batch = state_dict["next_batch_index"]
        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or not 0 <= epoch < 1 << 32
            or isinstance(next_batch, bool)
            or not isinstance(next_batch, int)
            or not 0 <= next_batch < len(self)
        ):
            raise ValueError("training loader progress is invalid")
        self._epoch_index = epoch
        self._next_batch_index = next_batch
        self._resume_batch_index = next_batch
        self.sampler.set_epoch(epoch)


class _TensorBatchCollator:
    """Convert a cache batch to tensors; module-level for spawn pickling."""

    def __call__(self, batch: Mapping[str, np.ndarray]) -> dict[str, torch.Tensor]:
        if not isinstance(batch, Mapping):
            raise TypeError("prepared dataset must provide a batched cache mapping")
        return {name: torch.from_numpy(array) for name, array in batch.items()}


def _collator() -> _TensorBatchCollator:
    """Return a spawn-picklable collator for a batched prepared dataset."""
    return _TensorBatchCollator()


def training_loader(
    cache: PreparedCache,
    batch_size: int,
    sample_order_seed: int,
    data_workers: int,
    pin_memory: bool,
) -> DataLoader:
    rows = cache.rows("train")
    return _StatefulTrainingLoader(
        _PreparedRows(rows, cache, split="train"),
        batch_size=None,
        sampler=_RowBatches(len(rows), batch_size, sample_order_seed),
        collate_fn=_collator(),
        num_workers=data_workers,
        pin_memory=pin_memory,
        persistent_workers=data_workers > 0,
        generator=torch.Generator().manual_seed(sample_order_seed),
    )


def evaluation_loader(
    cache: PreparedCache,
    split: str,
    batch_size: int,
    data_workers: int,
    pin_memory: bool,
) -> DataLoader | None:
    rows = cache.rows(split)
    if not len(rows):
        return None
    batch_size = min(
        batch_size * _EVALUATION_BATCH_MULTIPLIER,
        _EVALUATION_BATCH_MAXIMUM,
    )
    return DataLoader(
        _PreparedRows(rows, cache, split=split),
        batch_size=None,
        sampler=_RowBatches(len(rows), batch_size),
        collate_fn=_collator(),
        num_workers=data_workers,
        pin_memory=pin_memory,
        persistent_workers=data_workers > 0,
        generator=torch.Generator().manual_seed(0),
    )


__all__ = ["evaluation_loader", "training_loader"]
