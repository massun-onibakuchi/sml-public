"""Disposable TensorBoard projections of a loop's durable generation and monitor records.

A projection never decides progress: writing it, or its Elo ladder, only warns on failure.
"""

from __future__ import annotations

import logging
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from torch.utils.tensorboard import SummaryWriter

from splendor_ai.preparation.composition import (
    PVSource,
    admitted_rows,
    source_split_row_count,
)
from splendor_ai.loop.elo import generation_elo_scalars, monitor_elo_scalars
from splendor_ai.loop.records import GenerationRecord, MonitorRecord
from splendor_ai.preparation.policy_targets import clean_support_fallback
from splendor_ai.sources.payload import decision_columns, iter_decision_batches
from splendor_ai.sources.self_play import SelfPlaySource

_LOGGER = logging.getLogger(__name__)
_PHASES = (("main", 0), ("cleanup", 1))
# Blind-reservation keys start here; token fields follow, ending in `|z=deck|t=<tier>`.
_BLIND_RESERVATION_KEY_PREFIX = "main|reserve_blind|"


def project(
    log_dir: Path, emit: Callable[[SummaryWriter], None], *, rebuild: bool = False
) -> None:
    """Write one projection into `log_dir`, replacing it first when `rebuild`."""
    try:
        if rebuild:
            shutil.rmtree(log_dir, ignore_errors=True)
        with SummaryWriter(str(log_dir)) as writer:
            emit(writer)
    except Exception as error:
        _LOGGER.warning("TensorBoard projection %s was not written: %s", log_dir, error)


def _elo(
    ladder: Callable[[str, Any], dict[int, dict[str, float]]], root: str, records: Any
) -> dict[int, dict[str, float]]:
    try:
        return ladder(root, records)
    except ValueError as error:
        _LOGGER.warning("Loop Elo ladder was not projected: %s", error)
        return {}


def generation_elo(
    root: str, records: Sequence[GenerationRecord]
) -> dict[int, dict[str, float]]:
    """Gated generations' Elo scalars; a ladder failure warns and projects none."""
    return _elo(generation_elo_scalars, root, records)


def _arena_scalars(prefix: str, role: str, arena: Mapping[str, Any]) -> dict[str, float]:
    """Cap rate and the evaluated `role`'s score by its seat."""
    scalars = {
        f"{prefix}/max_ply_rate": int(arena["termination_counts"]["max_game_plies"])
        / int(arena["aggregate"]["games"])
    }
    for seat in arena["by_challenger_seat"]:
        scalars[f"{prefix}/{role}_seat{seat['seat']}_score"] = (
            int(seat["wins"]) + 0.5 * int(seat["draws"])
        ) / int(seat["games"])
    return scalars


def _policy_distributions(targets: pa.ListArray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's normalized target entropy and top-1 mass."""
    offsets = np.asarray(targets.offsets)
    offsets = offsets - offsets[0]
    # `flatten` honors a sliced list's first offset; `values` would not.
    probabilities = np.asarray(
        targets.flatten().to_numpy(zero_copy_only=False), dtype=np.float64
    )
    entropy_terms = np.zeros_like(probabilities)
    positive = probabilities > 0
    entropy_terms[positive] = -probabilities[positive] * np.log(
        probabilities[positive]
    )
    entropies = np.add.reduceat(entropy_terms, offsets[:-1])
    top1_mass = np.maximum.reduceat(probabilities, offsets[:-1])
    candidate_counts = np.diff(offsets)
    normalized = np.zeros_like(entropies)
    multiple = candidate_counts > 1
    normalized[multiple] = entropies[multiple] / np.log(candidate_counts[multiple])
    return normalized, top1_mass


def _column(table: pa.Table, name: str, dtype: str) -> np.ndarray:
    return np.asarray(
        table[name].combine_chunks().to_numpy(zero_copy_only=False), dtype=dtype
    )


def _batch_column(batch: pa.RecordBatch, name: str, dtype: str) -> np.ndarray:
    return np.asarray(batch.column(name).to_numpy(zero_copy_only=False), dtype=dtype)


def _mean(values: np.ndarray) -> float:
    return float(values.mean()) if len(values) else math.nan


def _p95(values: np.ndarray) -> float:
    return float(np.percentile(values, 95)) if len(values) else math.nan


# Per-row scalars of every decision, of eligible rows, and of eligible MAIN rows; the
# observation and visit lists are never decoded.
_ALL_ROW_COLUMNS = ("decision_phase", "completed_simulations")
_ELIGIBLE_ROW_COLUMNS = (
    "candidate_count",
    "policy_target",
    "root_visit_total",
    "noise_visit_total",
)
_MAIN_ROW_COLUMNS = (
    "selected_action_key",
    "candidate_keys",
    "root_priors",
    "model_simulations",
)


def _blind_reserve_rows(mains: pa.RecordBatch) -> dict[str, np.ndarray]:
    """Blind-reservation facts of eligible MAIN rows, one value per row."""
    selected = mains.column("selected_action_key")
    keys = mains.column("candidate_keys")
    offsets = np.asarray(keys.offsets)
    offsets = offsets - offsets[0]
    flat_keys = keys.flatten()
    priors = mains.column("root_priors")
    flat_priors = np.asarray(
        priors.flatten().to_numpy(zero_copy_only=False), dtype=np.float64
    )
    blind = pc.starts_with(flat_keys, _BLIND_RESERVATION_KEY_PREFIX).to_numpy(
        zero_copy_only=False
    )
    selected_blind = pc.starts_with(
        selected, _BLIND_RESERVATION_KEY_PREFIX
    ).to_numpy(zero_copy_only=False)
    rows = {
        "selected_blind": selected_blind,
        "blind_mass": np.add.reduceat(np.where(blind, flat_priors, 0.0), offsets[:-1]),
        "legal": np.logical_or.reduceat(blind, offsets[:-1]),
        "model_simulations": _batch_column(mains, "model_simulations", "uint32"),
    }
    for tier in (1, 2, 3):
        in_tier = pc.ends_with(selected, f"|t={tier}").to_numpy(zero_copy_only=False)
        rows[f"tier{tier}"] = selected_blind & in_tier
    return rows


def _decision_rows(
    source: SelfPlaySource,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Diagnostic per-row scalars of every decision, of the eligible rows, and of the
    eligible MAIN rows, aggregated over streamed batches of the columns they read."""
    # Targets describe the rows a fit trains on: a playout cap's full searches only.
    group_id = decision_columns(source.decision_parts, {"group_id": np.dtype("int64")})
    eligible = admitted_rows(source, group_id["group_id"])
    all_columns = (*_ALL_ROW_COLUMNS, *(("full_search",) if source.playout_capped else ()))
    parts: tuple[dict[str, list[np.ndarray]], ...] = ({}, {}, {})
    position = 0
    for batch in iter_decision_batches(
        source.decision_parts,
        columns=(*all_columns, *_ELIGIBLE_ROW_COLUMNS, *_MAIN_ROW_COLUMNS),
    ):
        mask = eligible[position : position + batch.num_rows]
        position += batch.num_rows
        every = {
            "decision_phase": _batch_column(batch, "decision_phase", "uint8"),
            "completed_simulations": _batch_column(batch, "completed_simulations", "uint32"),
        }
        if source.playout_capped:
            every["full_search"] = _batch_column(batch, "full_search", "float64")
        kept = batch.filter(pa.array(mask, type=pa.bool_())) if not mask.all() else batch
        targets: dict[str, np.ndarray] = {}
        mains: dict[str, np.ndarray] = {}
        if kept.num_rows:
            entropy, top1_mass = _policy_distributions(kept.column("policy_target"))
            phase = _batch_column(kept, "decision_phase", "uint8")
            targets = {
                "decision_phase": phase,
                "candidate_count": _batch_column(kept, "candidate_count", "uint16"),
                "entropy": entropy,
                "top1_mass": top1_mass,
                "root_visit_total": _batch_column(kept, "root_visit_total", "uint64"),
                "noise_visit_total": _batch_column(kept, "noise_visit_total", "uint64"),
                "completed_simulations": _batch_column(
                    kept, "completed_simulations", "uint32"
                ),
            }
            main = phase == 0
            if main.any():
                mains = _blind_reserve_rows(
                    kept.filter(pa.array(main, type=pa.bool_())) if not main.all() else kept
                )
        for collected, values in zip(parts, (every, targets, mains), strict=True):
            for name, array in values.items():
                collected.setdefault(name, []).append(array)
    if position != len(eligible):
        raise ValueError("decision payload row count changed while reading")
    every, targets, mains = (
        {name: np.concatenate(arrays) for name, arrays in collected.items()}
        for collected in parts
    )
    return every, targets, mains


def _target_values(rows: Mapping[str, np.ndarray], prefix: str) -> dict[str, float]:
    """Target-distribution and search diagnostics over one set of eligible rows."""
    candidate_counts = rows.get("candidate_count", np.array([], dtype=np.uint16))
    entropy = rows.get("entropy", np.array([], dtype=np.float64))
    top1_mass = rows.get("top1_mass", np.array([], dtype=np.float64))
    root_visits = rows.get("root_visit_total", np.array([], dtype=np.uint64))
    noise_visits = rows.get("noise_visit_total", np.array([], dtype=np.uint64))
    simulations = rows.get("completed_simulations", np.array([], dtype=np.uint32))
    fallback = clean_support_fallback(root_visits, noise_visits)
    return {
        f"{prefix}decision_rows": float(len(candidate_counts)),
        f"{prefix}candidate_count_mean": _mean(candidate_counts),
        f"{prefix}candidate_count_p95": _p95(candidate_counts),
        f"{prefix}policy_target_entropy_norm": _mean(entropy),
        f"{prefix}policy_target_top1_mass": _mean(top1_mass),
        f"{prefix}root_visit_total": float(root_visits.sum()),
        f"{prefix}noise_visit_total": float(noise_visits.sum()),
        f"{prefix}clean_support_fallback_rate": _mean(fallback.astype(np.float64)),
        # Root visits a decision inherited through tree reuse rather than searched.
        f"{prefix}inherited_visit_fraction": _mean(
            (root_visits.astype(np.float64) - simulations) / root_visits
        ),
    }


def _blind_reserve_values(mains: Mapping[str, np.ndarray]) -> dict[str, float]:
    """Blind-reservation play over the eligible MAIN rows.

    `selected_share` is the share of MAIN decisions that reserved blind, overall
    and per tier; `prior_mass` is the evaluator's root prior mass on blind
    reservations before noise, where at least one was legal; `model_simulations`
    counts the model simulations a search ran while its actor concealed a card, the
    search cost of concealment.
    """
    if not mains:
        return {}
    scalars = {
        "self_play/blind_reserve/selected_share": float(mains["selected_blind"].mean()),
        "self_play/blind_reserve/legal_share": float(mains["legal"].mean()),
        "self_play/blind_reserve/prior_mass": _mean(mains["blind_mass"][mains["legal"]]),
        "self_play/blind_reserve/model_simulations_mean": _mean(
            mains["model_simulations"].astype(np.float64)
        ),
    }
    for tier in (1, 2, 3):
        scalars[f"self_play/blind_reserve/selected_share_tier{tier}"] = float(
            mains[f"tier{tier}"].mean()
        )
    return scalars


def _self_play_values(source: SelfPlaySource) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    episodes = source.episodes
    every, targets, mains = _decision_rows(source)
    termination_reasons = _column(episodes, "terminal_reason", "uint8")
    ordinary = termination_reasons == 0
    is_draw = pc.is_null(episodes["winner_seat"]).to_numpy(zero_copy_only=False)
    ordinary_count = int(ordinary.sum())
    draw_count = int(np.count_nonzero(ordinary & is_draw))
    episode_turns = _column(episodes, "turn_count", "uint32")
    episode_rows = _column(episodes, "decision_count", "uint32")
    # Work and occupancy count every episode, capped and row-free ones included.
    total_turns = float(episode_turns.sum())
    all_phases = every.get("decision_phase", np.array([], dtype=np.uint8))
    scalars = {
        **_target_values(targets, "self_play/"),
        "self_play/max_ply_rate": float((~ordinary).mean()),
        "self_play/draw_rate": (
            draw_count / ordinary_count if ordinary_count else math.nan
        ),
        "self_play/episode_turns_mean": float(episode_turns.mean()),
        "self_play/episode_decision_rows_mean": float(episode_rows.mean()),
        # Every searched decision of an uncapped source is a full search.
        "self_play/full_search_share": _mean(
            every.get("full_search", np.array([], dtype=np.float64))
        )
        if source.playout_capped
        else 1.0,
        "self_play/searched_cleanup_per_turn": float(np.count_nonzero(all_phases))
        / total_turns,
        "self_play/searched_main_per_turn": float(np.count_nonzero(all_phases == 0))
        / total_turns,
        "self_play/simulations_per_turn": float(
            every.get("completed_simulations", np.array([], dtype=np.uint32)).sum()
        )
        / total_turns,
    }
    for phase, code in _PHASES:
        in_phase = targets.get("decision_phase", np.array([], dtype=np.uint8)) == code
        scalars.update(
            _target_values(
                {name: values[in_phase] for name, values in targets.items()},
                f"self_play/{phase}/",
            )
        )
    scalars.update(_blind_reserve_values(mains))
    histograms = {
        "self_play/episode_turns": episode_turns,
    }
    if targets:
        histograms["self_play/candidate_count"] = targets["candidate_count"]
        histograms["self_play/policy_target_entropy_norm_distribution"] = targets["entropy"]
    return scalars, histograms


def _arena_values(record: Mapping[str, Any]) -> dict[str, float]:
    arena = record["arena"]
    gate = record["gate"]
    if arena is None:
        # Monitored generations advance without play; `logs/monitor/` projects arenas.
        return {}
    return {
        "arena/pair_score_mean": float(gate["sample_mean"]),
        "arena/pair_score_sd": float(gate["sample_sd"]),
        "arena/standard_error": float(gate["standard_error"]),
        "arena/lower_bound": float(gate["lower_bound"]),
        "arena/promotion_threshold": 0.5,
        **_arena_scalars("arena", "challenger", arena),
        "loop/promoted": float(record["decision"] == "promote"),
    }


def write_generation_diagnostics(
    writer: SummaryWriter,
    record: Mapping[str, Any],
    self_play: SelfPlaySource,
    sources: Sequence[PVSource],
    split: Mapping[str, Any],
    *,
    elo: Mapping[str, float],
    value_means: Mapping[str, float],
    train_row_cache: dict[str, int] | None = None,
) -> None:
    """Project verified generation evidence, its value means and Elo step into one stream."""
    generation = int(record["loop"]["generation_index"])
    row_cache = {} if train_row_cache is None else train_row_cache
    train_rows = []
    for source in sources:
        digest = source.manifest["payload_sha256"]
        if digest not in row_cache:
            row_cache[digest] = source_split_row_count(source, split, 0)
        train_rows.append(row_cache[digest])
    has_anchor = record["self_play"]["supervised_anchor"] is not None
    anchor_rows = train_rows[0] if has_anchor else 0
    replay_rows = sum(train_rows[1:] if has_anchor else train_rows)
    data_rows = anchor_rows + replay_rows
    root_value_rows = sum(
        count
        for source, count in zip(sources, train_rows, strict=True)
        if isinstance(source, SelfPlaySource)
    )
    scalars, histograms = _self_play_values(self_play)
    scalars.update(_arena_values(record))
    scalars.update(elo)
    scalars.update(value_means)
    scalars.update(
        {
            "data/replay_rows": float(replay_rows),
            "data/supervised_anchor_rows": float(anchor_rows),
            "data/supervised_anchor_fraction": (
                anchor_rows / data_rows if data_rows else 0.0
            ),
            "data/root_value_fraction": (
                root_value_rows / data_rows if data_rows else 0.0
            ),
        }
    )
    for tag, value in scalars.items():
        writer.add_scalar(tag, value, global_step=generation)
    for tag, values in histograms.items():
        writer.add_histogram(tag, values, global_step=generation)
    writer.flush()


def write_monitor_projection(
    log_dir: Path, root: str, records: Sequence[MonitorRecord]
) -> None:
    """Rebuild the monitor projection of every published evaluation."""
    elo = _elo(monitor_elo_scalars, root, records)

    def emit(writer: SummaryWriter) -> None:
        for record in records:
            manifest = record.manifest
            statistics = manifest["statistics"]
            reference = manifest["reference_generation"]
            scalars = {
                "monitor/pair_score_mean": statistics["sample_mean"],
                "monitor/standard_error": statistics["standard_error"],
                "monitor/lower_bound": statistics["lower_bound"],
                "monitor/upper_bound": statistics["upper_bound"],
                "monitor/reference_generation": -1.0 if reference is None else reference,
                "monitor/improved": float(manifest["verdict"] == "improved"),
                "monitor/regressed": float(manifest["verdict"] == "regressed"),
                **_arena_scalars("monitor", "actor", manifest["arena"]),
                **elo.get(record.generation, {}),
            }
            for tag, value in scalars.items():
                writer.add_scalar(tag, float(value), global_step=record.generation)

    project(log_dir, emit, rebuild=True)


__all__ = [
    "generation_elo",
    "project",
    "write_generation_diagnostics",
    "write_monitor_projection",
]
