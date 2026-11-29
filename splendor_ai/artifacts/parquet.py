"""Streaming publication of artifact Parquet parts and their descriptors."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from splendor_ai.artifacts.identity import sha256_file

# Rows per Parquet row group, which bounds the decoded rows a sink holds: generators stream
# rows while they run, and readers stream the same number of rows per batch.
_ROW_GROUP_ROWS = 1 << 14


class _ParquetSink:
    """Collect arriving batches into fixed-size row groups of one Parquet part."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._schema: pa.Schema | None = None
        self._writer: pq.ParquetWriter | None = None
        self._pending: list[pa.RecordBatch] = []
        self._pending_rows = 0
        self.row_count = 0

    def write(self, batch: pa.RecordBatch) -> None:
        if self._writer is None:
            self._schema = batch.schema
            self._writer = pq.ParquetWriter(self._path, self._schema, compression="zstd")
        self._pending.append(batch)
        self._pending_rows += batch.num_rows
        self.row_count += batch.num_rows
        while self._pending_rows >= _ROW_GROUP_ROWS:
            table = pa.Table.from_batches(self._pending, schema=self._schema)
            self._flush(table.slice(0, _ROW_GROUP_ROWS))
            remainder = table.slice(_ROW_GROUP_ROWS)
            self._pending = remainder.to_batches()
            self._pending_rows = remainder.num_rows

    def _flush(self, rows: pa.Table) -> None:
        # Parquet pages follow the written table's chunking, so combining keeps a
        # part's bytes independent of how many windows contributed its rows.
        self._writer.write_table(rows.combine_chunks(), _ROW_GROUP_ROWS)

    def close(self) -> None:
        if self._writer is None:
            raise RuntimeError(f"generation produced no rows for {self._path.name}")
        if self._pending_rows:
            self._flush(pa.Table.from_batches(self._pending, schema=self._schema))
        self._pending = []
        self._pending_rows = 0
        self._writer.close()


def write_parquet_streaming(
    reader_windows: Iterable[tuple[pa.RecordBatchReader, ...]],
    paths: tuple[Path, ...],
) -> tuple[int, ...]:
    """Write one or more reader windows to fixed Parquet parts."""
    sinks = tuple(_ParquetSink(path) for path in paths)
    for readers in reader_windows:
        for sink, reader in zip(sinks, readers, strict=True):
            for batch in reader:
                sink.write(batch)
    for sink in sinks:
        sink.close()
    return tuple(sink.row_count for sink in sinks)


def part_descriptor(path: Path, root: Path, row_count: int) -> dict[str, str]:
    return {
        "path": path.relative_to(root).as_posix(),
        "row_count": str(row_count),
        "byte_count": str(path.stat().st_size),
        "sha256": sha256_file(path),
    }


__all__ = ["part_descriptor", "write_parquet_streaming"]
