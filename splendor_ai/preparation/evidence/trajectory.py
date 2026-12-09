"""Evidence-store trajectory targets for `training.auxiliary.HEADS`: native replay to `<name>.npy`,
`[D, ...]` in store order, plus `outcome` (WDL class, 255 unless ended by target score) and
store-row `opp_row`.
"""
from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from splendor_ai.artifacts.output import atomic_output
from splendor_ai.bindings import PLAYER_COUNT, STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _trajectory_targets
from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.sources.self_play import open_self_play_source

_COLUMNS = ["group_id", "orientation", "observation", "decision_phase", "selected_action_key", "candidate_keys"]
_NO_PLY = 255


def _chunk(chunk: Path, policy: np.ndarray) -> dict[str, np.ndarray]:
    source = open_self_play_source(chunk)
    episodes = source.episodes
    if source.manifest["start_source"]["kind"] != "initial_setup" or np.any(episodes["start_game_ply"].to_numpy() != 0):
        raise ValueError(f"{chunk}: trajectory targets require initial-setup games")
    games = episodes["group_id"].to_numpy().astype(np.int64) * PLAYER_COUNT + episodes["orientation"].to_numpy()
    reasons = np.full(int(games.max()) + 1, 255, np.uint8)
    reasons[games] = episodes["terminal_reason"].to_numpy()
    seeds = np.zeros(len(reasons), np.uint64)
    seeds[games] = episodes["episode_seed"].to_numpy()
    # No scanner prefetch: key strings dwarf the targets; chunks already run in parallel.
    schema = pq.read_schema(source.decision_parts[0])
    batches = (b for part in source.decision_parts for b in pq.ParquetFile(part).iter_batches(
        batch_size=1024, columns=_COLUMNS, use_threads=False))
    reader = pa.RecordBatchReader.from_batches(pa.schema([schema.field(k) for k in _COLUMNS]), batches)
    return _trajectory_targets(str(STANDARD_CATALOG), source.manifest["max_game_plies"], reader, reasons, seeds, policy)


def write_trajectory_targets(store: EvidenceStore, chunks: list[Path], output: Path,
                             policy: np.ndarray | None = None, workers: int = 4, *,
                             columns: set[str] | None = None,
                             extra: Mapping[str, np.ndarray] | None = None) -> int:
    """Returns the decision count."""
    chunks = sorted(chunks)
    counts = [int(json.loads((p / "manifest.json").read_bytes())["decision_count"]) for p in chunks]
    offsets = np.cumsum([0, *counts])
    n = int(offsets[-1])
    if n != len(store):
        raise ValueError(f"the chunks hold {n} decisions, the store {len(store)}")
    policy = store.qpi if policy is None else policy
    if policy.shape != (int(store.offsets[-1]),):
        raise ValueError("policy does not align with the store's candidates")
    with atomic_output(output, "trajectory targets") as stage:
        # At most one chunk per worker.
        lock = threading.Lock()
        maps: dict[str, np.ndarray] = {}

        def fill(i: int) -> None:
            first, last = (int(store.offsets[offsets[k]]) for k in (i, i + 1))
            part = _chunk(chunks[i], np.ascontiguousarray(policy[first:last], np.float32))
            if len(part["played"]) != counts[i]:
                raise ValueError(f"{chunks[i]}: decision count mismatch")
            if columns is None or "opp_row" in columns:
                part["opp_row"] = np.where(part["opp_row"] >= 0, part["opp_row"] + offsets[i], -1).astype(np.int32)
            if columns is None or "outcome" in columns:
                score = np.asarray(store.score[offsets[i]:offsets[i + 1]])
                part["outcome"] = np.where(part["plies_left"] == _NO_PLY, _NO_PLY, np.rint(2 * score)).astype(np.uint8)
            if columns is not None:
                part = {key: part[key] for key in columns}
            with lock:
                if not maps:
                    maps.update({k: np.lib.format.open_memmap(stage / f"{k}.npy", mode="w+", dtype=v.dtype,
                                                              shape=(n, *v.shape[1:])) for k, v in part.items()})
            for k, v in part.items():
                maps[k][offsets[i]:offsets[i + 1]] = v

        if columns is None or columns:
            with ThreadPoolExecutor(min(workers, len(chunks))) as pool:
                list(pool.map(fill, range(len(chunks))))
            maps.clear()
        if extra:
            for k, v in extra.items():
                if len(v) != n:
                    raise ValueError(f"extra trajectory column {k} length {len(v)} != {n}")
                np.save(stage / f"{k}.npy", np.ascontiguousarray(v))
    return n


__all__ = ["write_trajectory_targets"]
