"""Which decision rows a training cache holds, decided before feature extraction.

Composition admits paired groups, assigns them to splits, guards holdouts against
start-address leakage, and applies `sml-cache-sampling-v1`, all from episode tables and
identity columns. The cache materializes the plan it returns.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc

from splendor_ai.artifacts.identity import canonical_json_bytes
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
# A group is the seat-swapped orientations of one start (PV source data). The pairing is
# the source contract, not the seat count.
ORIENTATIONS_PER_GROUP = 2

_PLANNING_DTYPES = {
    "group_id": np.dtype("int64"),
    "orientation": np.dtype("uint8"),
    "decision_ordinal": np.dtype("uint32"),
    "candidate_count": np.dtype("int32"),
}


def open_pv_source(path: str | Path) -> PVSource:
    root = Path(path).absolute()
    manifest = json.loads((root / "manifest.json").read_bytes())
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
    """Dense `(group_count, ORIENTATIONS_PER_GROUP)` `field` values.

    Every (group_id, orientation) pair must have exactly one episode row.
    `null_sentinel`, when given, stands for a null field value.
    """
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
    """Admissible groups: every orientation ends by target score, none by the cap.

    Group-level, so sampling and training never see a group whose seat-swapped twin
    was capped.
    """
    reasons = _episode_grid(source, "terminal_reason", np.dtype("uint8"))
    return np.all(reasons == 0, axis=1)


def _planning_columns(source: PVSource) -> dict[str, np.ndarray]:
    """The identity columns admission, splitting and sampling decide from."""
    return decision_columns(source.decision_parts, _PLANNING_DTYPES)


def admitted_rows(source: PVSource, group_id: np.ndarray) -> np.ndarray:
    """Rows a fit may train on: those of admissible groups that carry a full target.

    A playout-capped self-play source records its fast searches for trajectory facts;
    only full-search rows teach a policy or value. Every row of an uncapped source is one.
    """
    admitted = eligible_group_mask(source)[group_id]
    if isinstance(source, SelfPlaySource) and source.playout_capped:
        full = decision_columns(source.decision_parts, {"full_search": np.dtype("bool")})
        admitted &= full["full_search"]
    return admitted


def _assign(source: PVSource, split: Mapping[str, Any]) -> SourceSplit:
    """Each group's split code, from its orientation-0 start coordinate."""
    starts = _episode_grid(source, "start_coordinate", np.dtype("uint64"))
    codes = assign_groups(
        split, source.manifest["payload_sha256"], source.manifest["start_source"], starts[:, 0]
    )
    return SourceSplit(codes, starts)


@dataclass(frozen=True)
class SourceSplit:
    """One source's split assignment: a code per group, and every (group,
    orientation)'s start coordinate."""

    group_codes: np.ndarray
    start_coordinates: np.ndarray


def _validate_split_provenance(
    sources: Sequence[PVSource], splits: Sequence[SourceSplit]
) -> None:
    """Hard-fail when one start address reaches two splits.

    An explicit payload route assigns a split without reading a coordinate, so two
    differently routed sources over the same start states would otherwise train on
    holdout games. A coordinate names a game only within its own start source, so
    addresses are compared per start source.
    """
    by_start_source: dict[bytes, list[SourceSplit]] = {}
    for source, assignment in zip(sources, splits, strict=True):
        address = canonical_json_bytes(source.manifest["start_source"])
        by_start_source.setdefault(address, []).append(assignment)
    for assignments in by_start_source.values():
        # Assignment is a function of the address, so one source cannot route
        # one coordinate to two splits by itself.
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
) -> list[SourceSplit]:
    """Assign every group to a split, refusing a start address in two splits."""
    splits = [_assign(source, split) for source in sources]
    _validate_split_provenance(sources, splits)
    return splits


def source_split_row_count(
    source: PVSource, split: Mapping[str, Any], split_code: int
) -> int:
    columns = _planning_columns(source)
    eligible = admitted_rows(source, columns["group_id"])
    codes = _assign(source, split).group_codes[columns["group_id"]]
    return int(np.count_nonzero(eligible & (codes == split_code)))


def enabled_splits(split: Mapping[str, Any]) -> list[bool]:
    """A split is enabled by positive weight, or by some source being routed to it."""
    weights = (split["train_weight"], split["validation_weight"], split["test_weight"])
    routed = {route["split"] for route in split.get("routes", [])}
    return [weight > 0 or name in routed for weight, name in zip(weights, SPLIT_NAMES)]


@dataclass(frozen=True)
class SourcePlan:
    """The decision rows of one source a cache holds, with what labels them.

    `admitted` and `retain` address every decision row of the source in payload
    order, so extraction can mask each streamed batch by its own slice of them.
    `admitted` marks the rows a fit may train on, which the source's feature segment
    holds; `retain` marks the subset sampling keeps for one preparation, with
    `group_id` and `orientation` per retained row. Winner seats are `-1` for a game
    without a winner.
    """

    admitted: np.ndarray
    admitted_candidate_count: int
    retain: np.ndarray
    group_id: np.ndarray
    orientation: np.ndarray
    row_count: int
    split: SourceSplit
    winner_seats: np.ndarray


def _validate_sampling_postconditions(
    sources: Sequence[PVSource],
    plans: Sequence[SourcePlan],
    sampling: Mapping[str, Any] | None,
) -> None:
    """Hard-fail if a train row_budget retained more than 60% of any game's rows.

    `select_retained_rows`'s construction already guarantees every other
    sml-cache-sampling-v1 postcondition (group_quota realised exactly, row_budget
    realised exactly, at least one row retained per admitted game); this per-game
    cap is the one postcondition independent of that construction.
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
    splits: Sequence[SourceSplit],
    sampling: Mapping[str, Any] | None,
) -> list[SourcePlan]:
    """Decide admission and sml-cache-sampling-v1 retention from identity columns.

    Planning reads four decision columns; the payload columns feature extraction
    needs are streamed afterwards, so no whole decision table is ever live.
    Sampling pools each split's admissible rows across sources in canonical
    source order, which is the order `select_retained_rows` is defined over.
    """
    columns = [_planning_columns(source) for source in sources]
    eligible = [
        admitted_rows(source, column["group_id"])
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
    "SourceSplit",
    "admitted_rows",
    "eligible_group_mask",
    "enabled_splits",
    "open_pv_source",
    "plan_sources",
    "source_split_row_count",
    "split_sources",
    "validate_composition",
]
