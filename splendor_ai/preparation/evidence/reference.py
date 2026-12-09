"""Reference searches over an evidence store's decisions (docs/specs/eat-generations.md#evidence-store).

A reference store holds selected decisions of a self-play store, inputs and evidence unchanged, with a
fresh fixed-state search of each by a published actor: `reference_n`, `reference_q` (per candidate) and
`reference_root` (per decision). Offline metrics read them (`training.window.metrics`).

Rows are selected among unresolved MAIN decisions where no seat conceals a reserve, so the reference
needs no belief and no opponent-model layer and does not depend on how a hidden card was drawn.
"""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _search_states_arrow
from splendor_ai.bindings.columns import span_indices
from splendor_ai.bindings.onnx_runtime import runtime_library
from splendor_ai.eat.layout import CONCEALED_COLUMN, PLAYER_COUNT, RESERVE_ROW_BASE, RESERVE_SLOTS_PER_PLAYER
from splendor_ai.preparation.evidence.store import (CANDIDATE_COLUMNS, DECISION_COLUMNS, MANIFEST, EvidenceStore,
                                                    input_codes, write_store)
from splendor_ai.sources.forks import recorded_states

REFERENCE = {"reference_n": "candidate", "reference_q": "candidate", "reference_root": "decision"}
_BLOCK = 2048
_RESERVES = slice(RESERVE_ROW_BASE, RESERVE_ROW_BASE + RESERVE_SLOTS_PER_PLAYER * PLAYER_COUNT)


def open_rows(store: EvidenceStore, *, contested: float = 1.0, batch: int = 16384) -> np.ndarray:
    """Unresolved MAIN decisions with a choice, no concealed reserve on either side and an unsearched
    value within `contested` of zero."""
    keep = store.main() & (np.abs(np.asarray(store.evaluator)) < contested)
    for low in range(0, len(store), batch):
        rows = np.flatnonzero(keep[low:low + batch]) + low
        if len(rows):
            reserves = np.asarray(store.ent[rows])[:, _RESERVES, CONCEALED_COLUMN]
            keep[rows] = ~(reserves > 0).any(axis=1)
    return np.flatnonzero(keep)


def sample_rows(store: EvidenceStore, count: int, seed: int, *, contested: float = 1.0) -> np.ndarray:
    """`count` of `open_rows`, sorted."""
    rows = open_rows(store, contested=contested)
    if count >= len(rows):
        return rows
    return np.sort(np.random.default_rng(seed).choice(rows, count, replace=False))


def _manifest(chunk: Path) -> dict[str, Any]:
    return json.loads((Path(chunk) / "manifest.json").read_bytes())


def _row_states(store: EvidenceStore, chunks: Sequence[Path], rows: np.ndarray) -> pa.Table:
    """Recorded states of `rows` (sorted indices of `store`, built from `chunks` in order)."""
    first, tables = 0, []
    for chunk in chunks:
        count = int(_manifest(chunk)["decision_count"])
        marked = np.zeros(count, bool)
        marked[rows[(rows >= first) & (rows < first + count)] - first] = True
        first += count
        if marked.any():
            tables.append(recorded_states(Path(chunk), marked))
    if first != len(store):
        raise ValueError(f"the chunks hold {first} decisions, the store {len(store)}")
    return pa.concat_tables(tables)


def search_rows(store: EvidenceStore, chunks: Sequence[Path], rows: np.ndarray, evaluator: Any,
                search: Mapping[str, Any], *, execution_root: int, concurrent: int, sessions: int) -> pa.Table:
    """Fresh fixed-state searches of `rows` (sorted, distinct indices of `store`, built from `chunks` in
    order) by a native `evaluator` under the resolved `search`, in row order. Each root's draws follow its
    position in `rows`, never `concurrent` or `sessions` (evaluator sessions searching disjoint roots at
    once)."""
    rows = np.asarray(rows, np.int64)
    if rows.ndim != 1 or not len(rows) or np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= len(store):
        raise ValueError("searched rows must be sorted, distinct decisions of the store")
    states = _row_states(store, chunks, rows)
    coordinates = np.arange(len(rows), dtype=np.uint64)
    states = states.set_column(0, states.schema.field("start_coordinate"), pa.array(coordinates))
    library = str(runtime_library())
    max_game_plies = _manifest(chunks[0])["max_game_plies"]

    def run(part: np.ndarray) -> pa.Table:
        start, length = int(part[0]), len(part)
        return _search_states_arrow(states.slice(start, length).to_reader(),
                                    np.ascontiguousarray(coordinates[start:start + length]),
                                    str(STANDARD_CATALOG), max_game_plies, evaluator, library, dict(search),
                                    execution_root, concurrent, None).read_all()

    parts = [part for part in np.array_split(np.arange(len(rows)), max(1, sessions)) if len(part)]
    with ThreadPoolExecutor(len(parts)) as pool:
        found = pa.concat_tables(list(pool.map(run, parts)))
    offsets = np.asarray(store.offsets, np.int64)
    if not np.array_equal(found["candidate_count"].to_numpy(), offsets[rows + 1] - offsets[rows]):
        raise ValueError("searched candidates do not align with the store's")
    return found


def search_reference(store: EvidenceStore, chunks: Sequence[Path], rows: np.ndarray, evaluator: Any,
                     actor_ref: Mapping[str, Any], search: Mapping[str, Any], output: Path, *, execution_root: int,
                     concurrent: int = 256, sessions: int = 1) -> EvidenceStore:
    """Publishes the reference store of `rows` searched by a published actor's native `evaluator`
    (`search_rows`) and recorded as `actor_ref`."""
    output = Path(output)
    if (output / MANIFEST).exists():
        return EvidenceStore(output)
    rows = np.asarray(rows, np.int64)
    found = search_rows(store, chunks, rows, evaluator, search, execution_root=execution_root,
                        concurrent=concurrent, sessions=sessions)
    visits = found["visit_counts"].combine_chunks().flatten().to_numpy().astype(np.float32)
    values = found["mean_action_values"].combine_chunks().flatten().to_numpy(zero_copy_only=False).astype(np.float32)
    root = found["root_value"].to_numpy().astype(np.float32)
    return write_reference(store, rows, visits, values, root, output,
                           {"search": dict(search), "actor": dict(actor_ref), "execution_root": execution_root})


def write_reference(store: EvidenceStore, rows: np.ndarray, visits: np.ndarray, values: np.ndarray, root: np.ndarray,
                    output: Path, provenance: Mapping[str, Any]) -> EvidenceStore:
    """Publishes `rows` of `store` (sorted, distinct) with a reference search's per-candidate `visits` and
    `values` (concatenated in row order) and per-decision `root` value; `provenance` describes the search."""
    rows = np.asarray(rows, np.int64)
    offsets = np.asarray(store.offsets, np.int64)
    counts = offsets[rows + 1] - offsets[rows]
    local = np.concatenate([[0], np.cumsum(counts)])
    if len(visits) != local[-1] or len(values) != local[-1] or len(root) != len(rows):
        raise ValueError("reference columns do not align with the rows' candidates")

    def blocks():
        for low in range(0, len(rows), _BLOCK):
            picked = rows[low:low + _BLOCK]
            high = low + len(picked)
            candidates = span_indices(offsets[picked], counts[low:high])
            span = slice(int(local[low]), int(local[high]))
            decision, candidate = input_codes(store, picked, candidates)
            decision.update({k: np.asarray(getattr(store, k))[picked] for k in DECISION_COLUMNS if store.has(k)})
            decision["reference_root"] = np.asarray(root[low:high], np.float32)
            candidate.update({k: np.asarray(getattr(store, k))[candidates] for k in CANDIDATE_COLUMNS})
            candidate["reference_n"] = np.asarray(visits[span], np.float32)
            candidate["reference_q"] = np.asarray(values[span], np.float32)
            yield local[low:high + 1] - local[low], decision, candidate

    write_store(output, blocks(), {"store": str(store.directory), "rows": int(len(rows)), **provenance}, REFERENCE)
    return EvidenceStore(output)


__all__ = ["REFERENCE", "open_rows", "sample_rows", "search_reference", "search_rows", "write_reference"]
