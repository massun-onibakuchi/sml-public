"""Bounded, lossless storage; per-token work is native."""
from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pyarrow as pa

from splendor_ai.bindings._cppsml import _gather_token_rows

PAGE_ROWS = 1 << 16


def _description(path: Path, dtype: np.dtype, shape: tuple[int, ...]) -> dict[str, Any]:
    return {"path": path.name, "dtype": np.dtype(dtype).name, "shape": list(shape)}


def mapped_arrays(
    directory: Path, layout: Mapping[str, tuple[np.dtype, tuple[int, ...]]]
) -> dict[str, np.memmap]:
    """Writable `<name>.npy` maps of known shape."""
    return {
        name: np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype, shape=shape)
        for name, (dtype, shape) in layout.items()
    }


def close_mapped(arrays: Mapping[str, np.memmap]) -> dict[str, dict[str, Any]]:
    """Flushes `mapped_arrays` and returns their manifest descriptions."""
    descriptions = {}
    for name, array in arrays.items():
        array.flush()
        descriptions[name] = _description(Path(array.filename), array.dtype, array.shape)
    return descriptions


class StreamedArray:
    """Row-major `.npy` appended by chunk; the reserved header is rewritten on close."""

    _HEADER_BYTES = 128

    def __init__(self, path: Path, dtype: np.dtype, trailing: tuple[int, ...] = ()) -> None:
        self.path = path
        self.trailing = trailing
        self.dtype = np.dtype(dtype)
        self.length = 0
        self._stream: BinaryIO = path.open("wb")
        self._stream.write(b"\0" * self._HEADER_BYTES)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        try:
            if exc_type is None:
                self.close()
        finally:
            self._stream.close()

    def append(self, values: np.ndarray) -> None:
        values = np.ascontiguousarray(values, dtype=self.dtype)
        if values.size:
            self._stream.write(memoryview(values).cast("B"))
        self.length += len(values)

    def close(self, *, sync: bool = False) -> dict[str, Any]:
        header = repr({
            "descr": np.lib.format.dtype_to_descr(self.dtype),
            "fortran_order": False,
            "shape": (self.length, *self.trailing),
        }).encode("latin1")
        padding = self._HEADER_BYTES - 10 - len(header) - 1
        if padding < 0:
            raise RuntimeError("streamed array header does not fit its reservation")
        self._stream.seek(0)
        self._stream.write(b"\x93NUMPY\x01\x00")
        self._stream.write((self._HEADER_BYTES - 10).to_bytes(2, "little"))
        self._stream.write(header + b" " * padding + b"\n")
        if sync:
            self._stream.flush()
            os.fsync(self._stream.fileno())
        self._stream.close()
        return _description(self.path, self.dtype, (self.length, *self.trailing))


def dictionary_pages(values: np.ndarray):
    """Page-local uint16 codes, row bytes and [rows, distinct] sizes."""
    values = np.ascontiguousarray(values)
    for start in range(0, len(values), PAGE_ROWS):
        page = values[start:start + PAGE_ROWS]
        binary = pa.Array.from_buffers(pa.binary(page.strides[0]), len(page),
                                       [None, pa.py_buffer(page)])
        encoded = binary.dictionary_encode()
        distinct = np.frombuffer(encoded.dictionary.buffers()[1], values.dtype)
        yield (encoded.indices.to_numpy().astype(np.uint16),
               distinct.reshape(-1, values.shape[1]),
               np.array([[len(page), len(encoded.dictionary)]], np.uint32))


class TokenRows:
    """Lazy gathers over page dictionaries; prefix views trim the directory, never copy."""

    def __init__(self, parts, trailing):
        self._flat = None
        self.parts = list(parts)  # keep mappings while native addresses are borrowed
        self.trailing = tuple(trailing)
        self.width = self.trailing[-1]
        self.dtype = self.parts[0][1].dtype
        self.rows_per_item = int(np.prod(self.trailing[:-1], dtype=np.int64))
        directories, lengths = [], []
        for codes, values, sizes, limit in self.parts:
            if (values.dtype != self.dtype or self.dtype not in (np.uint8, np.float32)
                    or values.shape[1:] != (self.width,) or not values.flags.c_contiguous
                    or codes.dtype != np.uint16 or codes.ndim != 1 or not codes.flags.c_contiguous
                    or sizes.dtype != np.uint32 or sizes.ndim != 2 or sizes.shape[1] != 2
                    or np.any(sizes == 0) or np.any(sizes[:, 0] > PAGE_ROWS)
                    or np.any(sizes[:, 1] > sizes[:, 0])
                    or int(sizes[:, 0].sum()) != len(codes)
                    or int(sizes[:, 1].sum()) != len(values)
                    or not 0 <= limit <= len(codes)):
                raise ValueError("invalid token page dictionary")
            offsets = np.cumsum(sizes, axis=0, dtype=np.uint64) - sizes
            used = offsets[:, 0] < limit
            directories.append(np.column_stack((
                codes.ctypes.data + offsets[used, 0] * codes.itemsize,
                values.ctypes.data + offsets[used, 1] * values.strides[0],
                sizes[used, 1],
            )))
            lengths.append(np.minimum(sizes[used, 0], limit - offsets[used, 0]))
        self.pages = np.concatenate(directories)
        self.starts = np.empty(len(self.pages) + 1, dtype=np.int64)
        self.starts[0] = 0
        np.cumsum(np.concatenate(lengths), dtype=np.int64, out=self.starts[1:])
        if self.starts[-1] % self.rows_per_item:
            raise ValueError("token rows do not fill their grouped shape")
        self.shape = (int(self.starts[-1]) // self.rows_per_item, *self.trailing)

    @classmethod
    def concatenate(cls, columns):
        if any(c.trailing != columns[0].trailing for c in columns):
            raise ValueError("token columns require identical row shapes")
        return cls([p for c in columns for p in c.parts], columns[0].trailing)

    def reshape(self, rows, width):
        if rows != -1 or width != self.width:
            raise ValueError("token columns flatten only their row axes")
        if len(self.trailing) == 1:
            return self
        if self._flat is None:
            self._flat = copy.copy(self)
            self._flat.trailing = (width,)
            self._flat.rows_per_item = 1
            self._flat.shape = (int(self.starts[-1]), width)
        return self._flat

    def __getitem__(self, positions):
        positions = np.ascontiguousarray(positions, dtype=np.int64)
        if positions.ndim != 1:
            raise IndexError("token gather requires a one-dimensional row index")
        if self.rows_per_item != 1:
            if positions.size and (positions.min() < 0 or positions.max() >= self.shape[0]):
                raise IndexError("token row outside cache")
            positions = (positions[:, None] * self.rows_per_item
                         + np.arange(self.rows_per_item)).ravel()
        out = np.empty((len(positions), self.width), dtype=self.dtype)
        _gather_token_rows(self.starts, self.pages, positions, out)
        return out.reshape(-1, *self.trailing)
