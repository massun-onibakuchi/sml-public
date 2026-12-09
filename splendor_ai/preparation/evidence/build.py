"""Self-play evidence stores: one process per source, bounded batches, source order, no float
intermediate. The source's build position in the id high bits keeps game and group ids unique.
"""
from __future__ import annotations

import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from splendor_ai.bindings import PLAYER_COUNT, STANDARD_CATALOG, TARGET_PRESTIGE
from splendor_ai.bindings.columns import Segments
from splendor_ai.eat.features import extract_feature_columns
from splendor_ai.preparation.evidence.labels import regularised_targets
from splendor_ai.preparation.evidence.store import MANIFEST, EvidenceStore, concat, visit_share_rows, write_store

BLOCK_ROWS = 2048
COLUMNS = ("observation", "decision_phase", "group_id", "orientation",
           "root_value", "root_evaluator_value", "root_resolved", "policy_target",
           "visit_counts", "noise_visit_counts", "root_priors")


def _games(table) -> np.ndarray:
    return np.asarray(table["group_id"], np.int64) * PLAYER_COUNT + np.asarray(table["orientation"], np.int64)


def _winners(source: Path) -> np.ndarray:
    episodes = pq.read_table(source / "episodes", columns=["group_id", "orientation", "winner_seat"])
    games = _games(episodes)
    winner = np.full(games.max() + 1, np.nan)
    winner[games] = episodes["winner_seat"].to_numpy(zero_copy_only=False).astype(np.float64)
    return winner


def _flat(table, name) -> np.ndarray:
    """The list column's values in their source dtype: the target solver reads them unconverted."""
    return table[name].combine_chunks().flatten().to_numpy(zero_copy_only=False)


def _block(table: pa.Table, winner: np.ndarray, ordinal: int, max_game_plies: int):
    rows, _ = extract_feature_columns(table.select(["observation", "decision_phase"]),
                                      STANDARD_CATALOG, max_game_plies)
    offsets = rows["candidate_offsets"].astype(np.int64)
    game = _games(table)
    observation = table["observation"].combine_chunks()
    seat = observation.field("current_player").to_numpy().astype(np.uint8)
    players = observation.field("players")
    player_offsets = np.asarray(players.offsets, np.int64)
    if player_offsets[0]:
        player_offsets = player_offsets - player_offsets[0]
    prestige = players.flatten().field("prestige").to_numpy().astype(np.int64)
    progress = np.minimum(Segments(player_offsets).max(prestige) / TARGET_PRESTIGE, 1.0)
    base = np.int64(ordinal) << 32
    n, nz, stored = _flat(table, "visit_counts"), _flat(table, "noise_visit_counts"), _flat(table, "policy_target")
    has_q = "mean_action_values" in table.column_names
    q = _flat(table, "mean_action_values") if has_q else np.full(len(n), np.nan)
    prior = _flat(table, "root_priors")
    evaluator = np.asarray(table["root_evaluator_value"])
    share = visit_share_rows(offsets, n, stored)
    # Without recorded action values it is the stored target.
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
        "game": base + game, "group": base + game // PLAYER_COUNT, "visit_share": share & has_q,
    }
    if "full_search" in table.column_names:
        decision["full"] = np.asarray(table["full_search"])
    candidate = {
        "candidate_action_tokens": rows["candidate_action_tokens"],
        "entity_reference_indices": rows["entity_reference_indices"],
        "eligible_nobles": rows["eligible_nobles"], "n": n, "nz": nz, "q": q, "qpi": qpi,
        "prior": prior,
    }
    return offsets, decision, candidate


def _single_threaded() -> None:
    """One source per process; avoid Arrow pool oversubscription."""
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _part(job) -> Path:
    source, ordinal, part = job
    if (part / MANIFEST).exists():
        return part
    data = ds.dataset(source / "decisions", format="parquet")
    columns = list(COLUMNS) + [name for name in ("mean_action_values", "full_search")
                               if name in data.schema.names]
    winner = _winners(source)
    max_game_plies = json.loads((source / "manifest.json").read_bytes())["max_game_plies"]

    def blocks():
        for batch in data.to_batches(columns=columns, batch_size=BLOCK_ROWS,
                                     batch_readahead=1, fragment_readahead=1):
            yield _block(pa.Table.from_batches([batch]), winner, ordinal, max_game_plies)

    write_store(part, blocks(), str(source))
    return part


def build_store(sources: list[Path], output: Path, workers: int = 8) -> EvidenceStore:
    """Reuses a finished store and an interrupted build's finished parts."""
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
