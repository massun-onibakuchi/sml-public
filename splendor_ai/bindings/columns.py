"""Native row gathers over a window of contiguous arrays, without concatenating their storage."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from splendor_ai.bindings._cppsml import _segmented_offsets, _segmented_spans, _segmented_take


class SegmentedArray:
    """One segment array per source as a single row-indexed array, without concatenating.

    Indexing with an integer array gathers each position from its own segment, in the
    given order, in one native pass; `reshape` folds the trailing axes of every segment
    alike; `spans` copies whole spans of items, none crossing a segment.
    """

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
        """Items `starts[i]:starts[i] + lengths[i]`, span after span, one `memcpy` each."""
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        lengths = np.ascontiguousarray(lengths, dtype=np.int64)
        output = np.empty((int(lengths.sum()), *self.shape[1:]), dtype=self.dtype)
        _segmented_spans(self._addresses, self._bases, self._row_bytes, starts, lengths, output)
        return output


class SegmentedOffsets:
    """Every segment's offsets array as one offset array over the segments in order, as if
    the arrays they index were concatenated."""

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
