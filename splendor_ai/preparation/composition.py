"""Training-cache row selection from episode tables and identity columns, before feature extraction.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc

from splendor_ai.artifacts.envelope import open_manifest
from splendor_ai.artifacts.identity import canonical_json_bytes
from splendor_ai.bindings import PLAYER_COUNT
from splendor_ai.sources.payload import decision_columns
from splendor_ai.preparation.sampling import select_retained_rows
from splendor_ai.sources.self_play import (
    SELF_PLAY_ARTIFACT_CONTRACT,
    SelfPlaySource,
    open_self_play_source,
)
from splendor_ai.preparation.split import SPLIT_NAMES, assign_groups
from splendor_ai.sources.supervised import (
    SUPERVISED_ARTIFACT_CONTRACT,
    SupervisedSource,
    open_supervised_source,
)

PVSource = SupervisedSource | SelfPlaySource

EPISODE_ELIGIBILITY = "target_score_equal_turns"
# A group: one start's seat-rotated orientations, one per seat.
ORIENTATIONS_PER_GROUP = PLAYER_COUNT

_PLANNING_DTYPES = {
    "group_id": np.dtype("int64"),
    "orientation": np.dtype("uint8"),
    "decision_ordinal": np.dtype("uint32"),
    "candidate_count": np.dtype("int32"),
}


def open_pv_source(path: str | Path) -> PVSource:
    root, manifest = open_manifest(path, "preparation source")
    contract = (
        manifest.get("artifact_contract") if isinstance(manifest, Mapping) else None
    )
    if contract == SUPERVISED_ARTIFACT_CONTRACT:
        return open_supervised_source(root)
    if contract == SELF_PLAY_ARTIFACT_CONTRACT:
        return open_self_play_source(root)
    raise ValueError("preparation source has an unsupported artifact contract")


def validate_composition(sources: Sequence[PVSource]) -> None:
    if not sources:
        raise ValueError("preparation requires at least one source")
    references = [source.artifact_ref for source in sources]
    if len({(ref["kind"], ref["payload_sha256"]) for ref in references}) != len(
        references
    ):
        raise ValueError("preparation sources must be duplicate-free")
    first = sources[0].manifest
    fields = (
        "game_contract",
        "max_game_plies",
        "catalog",
        "candidate_contract",
        "policy_target_contract",
        "value_target_contract",
    )
    for source in sources[1:]:
        if any(source.manifest[field] != first[field] for field in fields):
            raise ValueError("preparation sources are incompatible")


def _episode_grid(
    source: PVSource, field: str, dtype: np.dtype, *, null_sentinel: int | None = None
) -> np.ndarray:
    """One `field` per (group, orientation); `null_sentinel` stands for null."""
    table = source.episodes.select(["group_id", "orientation", field]).combine_chunks()
    group_id = np.asarray(table["group_id"].to_numpy(zero_copy_only=False))
    orientation = np.asarray(table["orientation"].to_numpy(zero_copy_only=False))
    column = table[field]
    if null_sentinel is None:
        values = np.asarray(column.to_numpy(zero_copy_only=False)).astype(dtype)
    else:
        is_null = pc.is_null(column).to_numpy(zero_copy_only=False)
        raw = np.asarray(column.fill_null(0).to_numpy(zero_copy_only=False), dtype=dtype)
        values = np.where(is_null, null_sentinel, raw)
    shape = (int(source.manifest["group_count"]), ORIENTATIONS_PER_GROUP)
    dense = np.zeros(shape, dtype=dtype)
    populated = np.zeros(shape, dtype=np.bool_)
    dense[group_id, orientation] = values
    populated[group_id, orientation] = True
    if not populated.all():
        raise ValueError("episode table is missing a (group_id, orientation) row")
    return dense


def eligible_group_mask(source: PVSource) -> np.ndarray:
    """Every orientation ends by target score, none by the cap."""
    reasons = _episode_grid(source, "terminal_reason", np.dtype("uint8"))
    return np.all(reasons == 0, axis=1)


def _planning_columns(source: PVSource) -> dict[str, np.ndarray]:
    return decision_columns(source.decision_parts, _PLANNING_DTYPES)


def _admitted_rows(source: PVSource, group_id: np.ndarray) -> np.ndarray:
    """Admissible groups' full-search rows; a capped source's fast searches teach nothing."""
    admitted = eligible_group_mask(source)[group_id]
    if isinstance(source, SelfPlaySource) and source.playout_capped:
        full = decision_columns(source.decision_parts, {"full_search": np.dtype("bool")})
        admitted &= full["full_search"]
    return admitted


def _assign(source: PVSource, split: Mapping[str, Any]) -> _SourceSplit:
    starts = _episode_grid(source, "start_coordinate", np.dtype("uint64"))
    codes = assign_groups(
        split, source.manifest["payload_sha256"], source.manifest["start_source"], starts[:, 0]
    )
    return _SourceSplit(codes, starts)


@dataclass(frozen=True)
class _SourceSplit:

    group_codes: np.ndarray
    start_coordinates: np.ndarray


def _validate_split_provenance(
    sources: Sequence[PVSource], splits: Sequence[_SourceSplit]
) -> None:
    """Fail when one start address reaches two splits: payload routes ignore coordinates. Compared
    per start source.
    """
    by_start_source: dict[bytes, list[_SourceSplit]] = {}
    for source, assignment in zip(sources, splits, strict=True):
        address = canonical_json_bytes(source.manifest["start_source"])
        by_start_source.setdefault(address, []).append(assignment)
    for assignments in by_start_source.values():
        # Assignment is a function of the address.
        if len(assignments) < 2:
            continue
        coordinates = np.concatenate([item.start_coordinates[:, 0] for item in assignments])
        codes = np.concatenate([item.group_codes for item in assignments])
        order = np.lexsort((codes, coordinates))
        coordinates, codes = coordinates[order], codes[order]
        repeated = coordinates[1:] == coordinates[:-1]
        if np.any(repeated & (codes[1:] != codes[:-1])):
            raise ValueError("start provenance appears in more than one split")


def split_sources(
    sources: Sequence[PVSource], split: Mapping[str, Any]
) -> list[_SourceSplit]:
    splits = [_assign(source, split) for source in sources]
    _validate_split_provenance(sources, splits)
    return splits


def source_split_row_count(
    source: PVSource, split: Mapping[str, Any], split_code: int
) -> int:
    columns = _planning_columns(source)
    eligible = _admitted_rows(source, columns["group_id"])
    codes = _assign(source, split).group_codes[columns["group_id"]]
    return int(np.count_nonzero(eligible & (codes == split_code)))


def enabled_splits(split: Mapping[str, Any]) -> list[bool]:
    """Enabled by positive weight or a source routed to it."""
    weights = (split["train_weight"], split["validation_weight"], split["test_weight"])
    routed = {route["split"] for route in split.get("routes", [])}
    return [weight > 0 or name in routed for weight, name in zip(weights, SPLIT_NAMES)]


@dataclass(frozen=True)
class SourcePlan:
    """`admitted`/`retain` span all decision rows in payload order; `group_id`/`orientation` are per
    retained row; winner seat `-1`: no winner.
    """

    admitted: np.ndarray
    admitted_candidate_count: int
    retain: np.ndarray
    group_id: np.ndarray
    orientation: np.ndarray
    row_count: int
    split: _SourceSplit
    winner_seats: np.ndarray


def _validate_sampling_postconditions(
    sources: Sequence[PVSource],
    plans: Sequence[SourcePlan],
    sampling: Mapping[str, Any] | None,
) -> None:
    """Fail if a train row_budget kept over 60% of a game's rows; other postconditions hold by
    construction.
    """
    if sampling is None:
        return
    entry = sampling["train"]
    if entry is None or entry["row_budget"] is None:
        return
    train_code = SPLIT_NAMES.index("train")
    for source, plan in zip(sources, plans, strict=True):
        mask = plan.split.group_codes[plan.group_id] == train_code
        if not np.any(mask):
            continue
        decision_counts = _episode_grid(
            source, "decision_count", np.dtype("uint32")
        ).reshape(-1)
        game_index = plan.group_id[mask].astype(np.int64) * ORIENTATIONS_PER_GROUP + (
            plan.orientation[mask].astype(np.int64)
        )
        unique_games, row_counts = np.unique(game_index, return_counts=True)
        # Integer form of rows_g <= ceil(0.60 * decision_count_g).
        maximum = (3 * decision_counts[unique_games].astype(np.int64) + 4) // 5
        if np.any(row_counts > maximum):
            raise ValueError("train split retained more than 60% of a game's rows")


def plan_sources(
    sources: Sequence[PVSource],
    splits: Sequence[_SourceSplit],
    sampling: Mapping[str, Any] | None,
) -> list[SourcePlan]:
    """Admission and retention from four identity columns; sampling pools each split across sources
    in canonical order.
    """
    columns = [_planning_columns(source) for source in sources]
    eligible = [
        _admitted_rows(source, column["group_id"])
        for source, column in zip(sources, columns, strict=True)
    ]
    retain = [mask.copy() for mask in eligible]
    if sampling is not None:
        split_codes = [
            assignment.group_codes[column["group_id"]]
            for assignment, column in zip(splits, columns, strict=True)
        ]
        for code, split_name in enumerate(SPLIT_NAMES):
            if sampling[split_name] is None:
                continue
            segments = [
                np.flatnonzero(admissible & (codes == code))
                for admissible, codes in zip(eligible, split_codes, strict=True)
            ]
            pooled_mask = select_retained_rows(
                sampling,
                split_name,
                np.concatenate(
                    [
                        assignment.start_coordinates[
                            column["group_id"][segment], column["orientation"][segment]
                        ]
                        for column, assignment, segment in zip(
                            columns, splits, segments, strict=True
                        )
                    ]
                ).astype(np.uint64),
                np.concatenate(
                    [
                        column["orientation"][segment]
                        for column, segment in zip(columns, segments, strict=True)
                    ]
                ),
                np.concatenate(
                    [
                        column["decision_ordinal"][segment]
                        for column, segment in zip(columns, segments, strict=True)
                    ]
                ),
            )
            offset = 0
            for mask, segment in zip(retain, segments, strict=True):
                mask[segment] = pooled_mask[offset : offset + len(segment)]
                offset += len(segment)
    plans = [
        SourcePlan(
            admitted=admissible,
            admitted_candidate_count=int(
                column["candidate_count"][admissible].sum(dtype=np.int64)
            ),
            retain=mask,
            group_id=column["group_id"][mask],
            orientation=column["orientation"][mask],
            row_count=int(np.count_nonzero(mask)),
            split=assignment,
            winner_seats=_episode_grid(
                source, "winner_seat", np.dtype("int16"), null_sentinel=-1
            ),
        )
        for source, column, admissible, mask, assignment in zip(
            sources, columns, eligible, retain, splits, strict=True
        )
    ]
    if not any(plan.row_count for plan in plans):
        raise ValueError("preparation has no ordinary-terminal rows")
    _validate_sampling_postconditions(sources, plans, sampling)
    return plans


__all__ = [
    "EPISODE_ELIGIBILITY",
    "ORIENTATIONS_PER_GROUP",
    "PVSource",
    "SourcePlan",
    "eligible_group_mask",
    "enabled_splits",
    "open_pv_source",
    "plan_sources",
    "source_split_row_count",
    "split_sources",
    "validate_composition",
]
