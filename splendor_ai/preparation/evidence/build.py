"""Evidence stores of self-play sources: one source per worker, extracted natively and encoded
in bounded decision batches, then concatenated in source order with no float intermediate.

Each `sml-self-play-pv-data-v9` source (a generation chunk) contributes its decisions in table
order. Game ids are `(ordinal << 32) + 2 group + orientation` and group ids
`(ordinal << 32) + group`, with `ordinal` the source's position in the build, so ids never
collide across the sources of one store.
"""
from __future__ import annotations

import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from splendor_ai.bindings import STANDARD_CATALOG, TARGET_PRESTIGE
from splendor_ai.eat.features import extract_feature_columns
from splendor_ai.preparation.evidence.labels import regularised_targets
from splendor_ai.preparation.evidence.store import MANIFEST, EvidenceStore, concat, visit_share_rows, write_store

MAX_GAME_PLIES = 160
BLOCK_ROWS = 2048
COLUMNS = ("observation", "decision_phase", "candidate_keys", "group_id", "orientation",
           "root_value", "root_evaluator_value", "root_resolved", "policy_target",
           "visit_counts", "noise_visit_counts", "root_priors")


def _games(table) -> np.ndarray:
    return np.asarray(table["group_id"], np.int64) * 2 + np.asarray(table["orientation"], np.int64)


def _winners(source: Path) -> np.ndarray:
    episodes = pq.read_table(source / "episodes", columns=["group_id", "orientation", "winner_seat"])
    games = _games(episodes)
    winner = np.full(games.max() + 1, np.nan)
    winner[games] = episodes["winner_seat"].to_numpy(zero_copy_only=False).astype(np.float64)
    return winner


def _flat(table, name) -> np.ndarray:
    return table[name].combine_chunks().flatten().to_numpy(zero_copy_only=False).astype(np.float64)


def _block(table: pa.Table, winner: np.ndarray, ordinal: int):
    """Offsets, decision and candidate columns of one batch of decisions."""
    rows, keys = extract_feature_columns(table.select(["observation", "decision_phase"]),
                                         STANDARD_CATALOG, MAX_GAME_PLIES)
    if not table["candidate_keys"].equals(keys):
        raise ValueError("stored candidates do not align with the extracted ones")
    offsets = rows["candidate_offsets"].astype(np.int64)
    game = _games(table)
    observation = table["observation"].combine_chunks()
    seat = observation.field("current_player").to_numpy().astype(np.uint8)
    players = observation.field("players")
    prestige = pc.list_flatten(players).field("prestige").to_numpy().astype(np.int64)
    first = np.concatenate([[0], np.cumsum(pc.list_value_length(players).to_numpy())])[:-1]
    progress = np.minimum(np.maximum.reduceat(prestige, first) / TARGET_PRESTIGE, 1.0)
    base = np.int64(ordinal) << 32
    n, nz, stored = _flat(table, "visit_counts"), _flat(table, "noise_visit_counts"), _flat(table, "policy_target")
    has_q = "mean_action_values" in table.column_names
    q = _flat(table, "mean_action_values") if has_q else np.full(len(n), np.nan)
    prior = _flat(table, "root_priors")
    evaluator = np.asarray(table["root_evaluator_value"], np.float64)
    share = visit_share_rows(offsets, n, stored)
    # The generator-anchored target; without recorded action values it is the stored one.
    qpi = (regularised_targets(offsets, n, q, prior, evaluator, share, stored) if has_q
           else stored.astype(np.float32))
    decision = {
        "entity_tokens": rows["entity_tokens"], "entity_masks": rows["entity_masks"],
        "unknown_cards": rows["unknown_cards"], "decision_context": rows["decision_context"],
        "score": np.where(np.isnan(winner[game]), 0.5, winner[game] == seat),
        "root": np.asarray(table["root_value"]), "evaluator": evaluator,
        "progress": progress, "resolved": np.asarray(table["root_resolved"]),
        "phase": np.asarray(table["decision_phase"]),
        "ply": observation.field("game_ply").to_numpy(), "seat": seat,
        "game": base + game, "group": base + game // 2, "visit_share": share & has_q,
    }
    candidate = {
        "candidate_action_tokens": rows["candidate_action_tokens"],
        "entity_reference_indices": rows["entity_reference_indices"],
        "eligible_nobles": rows["eligible_nobles"], "n": n, "nz": nz, "q": q, "qpi": qpi,
        "prior": prior,
    }
    return offsets, decision, candidate


def _single_threaded() -> None:
    """One core per worker: the build runs one source per process, and per-process thread pools
    (torch for the targets, Arrow for the reads) would oversubscribe the host many times over."""
    import torch

    torch.set_num_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _part(job) -> Path:
    source, ordinal, part = job
    if (part / MANIFEST).exists():
        return part
    data = ds.dataset(source / "decisions", format="parquet")
    columns = list(COLUMNS) + (["mean_action_values"] if "mean_action_values" in data.schema.names else [])
    counts = data.to_table(columns=["candidate_count"])["candidate_count"]
    winner = _winners(source)

    def blocks():
        for batch in data.to_batches(columns=columns, batch_size=BLOCK_ROWS,
                                     batch_readahead=1, fragment_readahead=1):
            yield _block(pa.Table.from_batches([batch]), winner, ordinal)

    write_store(part, len(counts), int(counts.to_numpy().sum()), blocks(), str(source))
    return part


def build_store(sources: list[Path], output: Path, workers: int = 8) -> EvidenceStore:
    """The evidence store of self-play `sources` (in the given order) at `output`; reuses a
    finished store and finished parts of an interrupted build."""
    output = Path(output)
    if (output / MANIFEST).exists():
        return EvidenceStore(output)
    scratch = output.parent / f".{output.name}-parts"
    scratch.mkdir(parents=True, exist_ok=True)
    jobs = [(Path(s), index, scratch / f"part-{index:03d}") for index, s in enumerate(sources)]
    with ProcessPoolExecutor(min(workers, len(jobs)), initializer=_single_threaded) as pool:
        parts = list(pool.map(_part, jobs))
    if len(parts) == 1:
        shutil.move(str(parts[0]), str(output))
    else:
        concat(parts, output)
    shutil.rmtree(scratch)
    return EvidenceStore(output)


__all__ = ["build_store"]
