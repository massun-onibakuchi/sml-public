"""Row and span gathers over contiguous or segmented native columns."""
from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np

from splendor_ai.bindings._cppsml import _segmented_offsets, _segmented_spans, _segmented_take


class Segments:
    """Ragged nonempty segments `[offsets[i]:offsets[i + 1])`."""

    def __init__(self, offsets: np.ndarray) -> None:
        self.offsets = np.asarray(offsets, np.int64)
        self.counts = np.diff(self.offsets)

    @cached_property
    def owner(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.counts), dtype=np.int64), self.counts)

    def sum(self, values: np.ndarray) -> np.ndarray:
        return np.add.reduceat(values, self.offsets[:-1]) if len(values) else np.zeros(0)

    def max(self, values: np.ndarray) -> np.ndarray:
        return np.maximum.reduceat(values, self.offsets[:-1])

    def any(self, values: np.ndarray) -> np.ndarray:
        return np.logical_or.reduceat(values, self.offsets[:-1]) if len(values) else np.zeros(0, bool)

    def normalise(self, values: np.ndarray) -> np.ndarray:
        return values / np.maximum(self.sum(values)[self.owner], 1e-300)

    def first_max(self, values: np.ndarray) -> np.ndarray:
        peak = self.max(values)
        at = np.where(values >= peak[self.owner], np.arange(len(values)), len(values))
        return np.minimum.reduceat(at, self.offsets[:-1])

    def log_softmax(self, logits: np.ndarray) -> np.ndarray:
        shifted = logits - self.max(logits)[self.owner]
        return shifted - np.log(self.sum(np.exp(shifted)))[self.owner]


def span_indices(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Indices of each `start:start + length`, in order."""
    ends = np.cumsum(lengths)
    return np.repeat(starts - (ends - lengths), lengths) + np.arange(int(ends[-1]) if ends.size else 0)


def bag_offsets(lengths: np.ndarray) -> np.ndarray:
    """Embedding-bag offsets, without the terminal count."""
    return np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)


class SegmentedArray:
    """Segments as one row-indexed array, never concatenated; gathers natively; spans
    never cross segments."""

    def __init__(self, parts: Sequence[np.ndarray]) -> None:
        self._parts = tuple(np.ascontiguousarray(part) for part in parts)
        self._bases = np.cumsum([0, *(len(part) for part in self._parts)], dtype=np.int64)
        self._addresses = np.array([part.ctypes.data for part in self._parts], dtype=np.uint64)
        self.shape = (int(self._bases[-1]), *self._parts[0].shape[1:])
        self.dtype = self._parts[0].dtype
        if any(p.dtype != self.dtype or p.shape[1:] != self.shape[1:] or p.dtype.hasobject for p in self._parts):
            raise ValueError("segmented columns require identical fixed-width row layouts")
        self._row_bytes = self.dtype.itemsize * int(np.prod(self.shape[1:], dtype=np.int64))

    def reshape(self, *shape: int) -> SegmentedArray:
        return SegmentedArray([part.reshape(*shape) for part in self._parts])

    def __getitem__(self, positions: np.ndarray) -> np.ndarray:
        if len(self._parts) == 1:
            return self._parts[0][positions]
        positions = np.ascontiguousarray(positions, dtype=np.int64)
        output = np.empty((len(positions), *self.shape[1:]), dtype=self.dtype)
        _segmented_take(self._addresses, self._bases, self._row_bytes, positions, output)
        return output

    def spans(self, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
        """Concatenated items `starts[i]:starts[i] + lengths[i]`, one `memcpy` each."""
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        lengths = np.ascontiguousarray(lengths, dtype=np.int64)
        output = np.empty((int(lengths.sum()), *self.shape[1:]), dtype=self.dtype)
        _segmented_spans(self._addresses, self._bases, self._row_bytes, starts, lengths, output)
        return output


class SegmentedOffsets:
    """Segment offsets as one array over the concatenated items."""

    def __init__(self, parts: Sequence[np.ndarray]) -> None:
        self._parts = tuple(np.ascontiguousarray(part, dtype=np.uint64) for part in parts)
        self._addresses = np.array([part.ctypes.data for part in self._parts], dtype=np.uint64)
        self._row_bases = np.cumsum(
            [0, *(len(part) - 1 for part in self._parts)], dtype=np.int64
        )
        self._item_bases = np.cumsum(
            [0, *(int(part[-1]) for part in self._parts[:-1])], dtype=np.uint64
        )

    def __getitem__(self, positions: np.ndarray) -> np.ndarray:
        if len(self._parts) == 1:
            return self._parts[0][positions]
        return _segmented_offsets(
            self._addresses,
            self._row_bases,
            self._item_bases,
            np.ascontiguousarray(positions, dtype=np.int64),
        )
