"""Reading the decision payload of a published PV source.

One training source's decision table is gigabytes of Arrow, so preparation reads
it in batches and reads only the columns a phase needs. `read_decisions` is for
analysis over a single generation, never for a training-scale source.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Raw rows per streamed batch. Parquet decodes column chunks eagerly, so this
# bounds live decoded bytes rather than the retained rows a caller keeps.
_STREAM_BATCH_ROWS = 16384


def read_decisions(parts: Sequence[Path]) -> pa.Table:
    """The whole decision table in memory."""
    return pa.concat_tables([pq.read_table(part) for part in parts])


def decision_row_count(parts: Sequence[Path]) -> int:
    return sum(pq.ParquetFile(part).metadata.num_rows for part in parts)


def iter_decision_batches(
    parts: Sequence[Path],
    *,
    columns: Sequence[str] | None = None,
    batch_rows: int = _STREAM_BATCH_ROWS,
) -> Iterator[pa.RecordBatch]:
    """Decision rows in payload order, in bounded batches."""
    for part in parts:
        yield from pq.ParquetFile(part).iter_batches(
            batch_size=batch_rows, columns=None if columns is None else list(columns)
        )


def iter_selected_batches(
    parts: Sequence[Path],
    retain: np.ndarray,
    *,
    columns: Sequence[str],
    batch_rows: int = _STREAM_BATCH_ROWS,
) -> Iterator[pa.RecordBatch]:
    """Rows `retain` selects, in payload order, decoding nothing else.

    `retain` addresses every decision row of the payload. A row group it selects
    nothing from is never decoded, so sparse retention costs only its metadata.
    """
    position = 0
    for part in parts:
        handle = pq.ParquetFile(part)
        for index in range(handle.metadata.num_row_groups):
            rows = handle.metadata.row_group(index).num_rows
            window = retain[position : position + rows]
            position += rows
            if not window.any():
                continue
            offset = 0
            for batch in handle.iter_batches(
                batch_size=batch_rows, row_groups=[index], columns=list(columns)
            ):
                mask = window[offset : offset + batch.num_rows]
                offset += batch.num_rows
                if not mask.any():
                    continue
                yield batch if mask.all() else batch.filter(pa.array(mask, type=pa.bool_()))
            if offset != rows:
                raise ValueError("decision row group row count changed while reading")
    if position != len(retain):
        raise ValueError("decision payload row count changed while reading")


def decision_columns(
    parts: Sequence[Path], columns: Mapping[str, np.dtype]
) -> dict[str, np.ndarray]:
    """Whole-source columns as NumPy arrays, one streamed pass, no Arrow table."""
    row_count = decision_row_count(parts)
    output = {
        name: np.empty(row_count, dtype=dtype) for name, dtype in columns.items()
    }
    position = 0
    for batch in iter_decision_batches(parts, columns=list(columns)):
        end = position + batch.num_rows
        for name, array in output.items():
            array[position:end] = batch.column(name).to_numpy(zero_copy_only=False)
        position = end
    if position != row_count:
        raise ValueError("decision payload row count changed while reading")
    return output


__all__ = [
    "decision_columns",
    "decision_row_count",
    "iter_decision_batches",
    "iter_selected_batches",
    "read_decisions",
]
