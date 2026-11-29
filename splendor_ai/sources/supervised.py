"""Generate, publish, and open supervised policy-value source artifacts."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from splendor_ai.bindings import TEACHER_POLICY_CONTRACT
from splendor_ai.bindings._cppsml import _generate_supervised_arrow, _start_coordinates
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.artifacts.scalars import closed, json_uint, uint
from splendor_ai.artifacts.identity import PublishedArtifact, canonical_json_bytes, sha256_bytes
from splendor_ai.artifacts.parquet import write_parquet_streaming
from splendor_ai.starts.states import resolve_start_source
from splendor_ai.sources.envelope import (
    publish_pv_source_manifest,
    verify_pv_envelope,
)
from splendor_ai.policies.rule import resolve_teacher
from splendor_ai.starts.states import StartStateSet, resolve_supplied_states

SUPERVISED_REQUEST_CONTRACT = "sml-supervised-generation-v1"
SUPERVISED_ARTIFACT_CONTRACT = "sml-supervised-pv-data-v3"
SUPERVISED_EPISODE_SCHEMA_ID = "sml-supervised-pv-episodes-v1"
SUPERVISED_DECISION_SCHEMA_ID = "sml-pv-decisions-v3"

# Bound the live observations and ragged policy targets before Parquet groups are flushed.
_GENERATION_WINDOW_GROUPS = 64
# A random selection can touch most Parquet row groups. Fetch many starts per read;
# only the small start table, not the episodes they generate, lives across windows.
_START_READ_GROUPS = 4096

_REQUEST_FIELDS = {
    "contract",
    "max_game_plies",
    "start_source",
    "execution_root",
    "matchups",
}


@dataclass(frozen=True)
class SupervisedSource:
    root: Path
    manifest: Mapping[str, Any]
    episodes: pa.Table
    decision_parts: tuple[Path, ...]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": SUPERVISED_ARTIFACT_CONTRACT,
            "payload_sha256": self.manifest["payload_sha256"],
        }


def _resolve_request(request: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    closed(request, _REQUEST_FIELDS, "supervised generation request")
    if request["contract"] != SUPERVISED_REQUEST_CONTRACT:
        raise ValueError("unsupported supervised generation contract")
    start_source = resolve_start_source(request["start_source"])
    max_game_plies = uint(
        request["max_game_plies"], 32, "max_game_plies", positive=True
    )
    execution_root = json_uint(request["execution_root"], 64, "execution_root")
    raw_matchups = request["matchups"]
    if not isinstance(raw_matchups, list) or not raw_matchups:
        raise ValueError("matchups must be a nonempty array")

    teacher_configs: list[dict[str, Any]] = []
    teacher_indices: dict[tuple[str, str], int] = {}
    native_matchups: list[dict[str, Any]] = []
    for raw_matchup in raw_matchups:
        closed(raw_matchup, {"teacher_a", "teacher_b", "group_count"}, "matchup")
        teachers = [
            resolve_teacher(raw_matchup["teacher_a"]),
            resolve_teacher(raw_matchup["teacher_b"]),
        ]
        indices: list[int] = []
        for teacher in teachers:
            config_sha256 = sha256_bytes(canonical_json_bytes(teacher))
            key = (TEACHER_POLICY_CONTRACT, config_sha256)
            if key not in teacher_indices:
                index = len(teacher_configs)
                if index >= 1 << 16:
                    raise ValueError("teacher configuration count exceeds uint16")
                teacher_indices[key] = index
                teacher_configs.append(
                    {
                        "teacher_index": index,
                        "policy_contract": TEACHER_POLICY_CONTRACT,
                        "resolved_config": teacher,
                        "config_sha256": config_sha256,
                    }
                )
            indices.append(teacher_indices[key])
        native_matchups.append(
            {
                "teachers": [
                    {"config": teacher, "index": index}
                    for teacher, index in zip(teachers, indices, strict=True)
                ],
                "group_count": json_uint(
                    raw_matchup["group_count"], 64, "group_count", positive=True
                ),
            }
        )
    resolved = {
        "max_game_plies": max_game_plies,
        "start_source": start_source,
        "execution_root": execution_root,
    }
    return resolved, native_matchups, teacher_configs


def _start_windows(
    groups: int, root: int, supplied: StartStateSet | None
) -> Iterator[tuple[range, pa.RecordBatchReader | None]]:
    for first in range(0, groups, _START_READ_GROUPS):
        block = range(first, min(first + _START_READ_GROUPS, groups))
        starts = supplied.selected_reader(root, block).read_all() if supplied else None
        for begin in range(first, block.stop, _GENERATION_WINDOW_GROUPS):
            window = range(begin, min(begin + _GENERATION_WINDOW_GROUPS, block.stop))
            selected = starts
            if starts is not None and window != block:
                coordinates = _start_coordinates(
                    root, "group-start", begin, len(window), supplied.state_count
                )
                selected = starts.filter(pc.field("start_coordinate").isin(pa.array(coordinates)))
            yield window, None if selected is None else selected.to_reader()


def generate_supervised_source(
    request: Mapping[str, Any],
    output_path: str | Path,
    *,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> PublishedArtifact:
    """Generate and atomically publish one immutable supervised source artifact."""
    resolved, native_matchups, teacher_configs = _resolve_request(request)
    supplied = resolve_supplied_states(
        resolved["start_source"],
        start_states,
        expected={"max_game_plies": resolved["max_game_plies"]},
    )
    destination = Path(output_path).absolute()
    with atomic_output(destination, "artifact") as temporary:
        group_count = sum(matchup["group_count"] for matchup in native_matchups)
        episode_path = temporary / "episodes/part-00000.parquet"
        decision_path = temporary / "decisions/part-00000.parquet"
        episode_path.parent.mkdir()
        decision_path.parent.mkdir()

        def reader_windows() -> Iterator[
            tuple[pa.RecordBatchReader, pa.RecordBatchReader]
        ]:
            state_count = supplied.state_count if supplied else 0
            for window, selected in _start_windows(group_count, resolved["execution_root"], supplied):
                yield _generate_supervised_arrow(
                    str(Path(catalog_path)),
                    resolved["max_game_plies"],
                    resolved["execution_root"],
                    native_matchups,
                    window.start,
                    len(window),
                    selected,
                    state_count,
                )

        episode_rows, decision_rows = write_parquet_streaming(
            reader_windows(),
            (episode_path, decision_path),
        )

        manifest = publish_pv_source_manifest(
            temporary,
            artifact_contract=SUPERVISED_ARTIFACT_CONTRACT,
            max_game_plies=resolved["max_game_plies"],
            start_source=resolved["start_source"],
            execution_root=resolved["execution_root"],
            group_count=group_count,
            episode_schema_id=SUPERVISED_EPISODE_SCHEMA_ID,
            episode_path=episode_path,
            episode_rows=episode_rows,
            decision_schema_id=SUPERVISED_DECISION_SCHEMA_ID,
            decision_path=decision_path,
            decision_rows=decision_rows,
            source={"kind": "teacher_play", "teacher_configs": teacher_configs},
        )
    return PublishedArtifact(
        destination,
        manifest,
        {
            "episodes": (destination / "episodes/part-00000.parquet",),
            "decisions": (destination / "decisions/part-00000.parquet",),
        },
    )


def open_supervised_source(path: str | Path) -> SupervisedSource:
    """Verify the durable envelope and open a published supervised source."""
    root, manifest, paths = _verified(path)
    episodes = pa.concat_tables([pq.read_table(part) for part in paths["episodes"]])
    return SupervisedSource(root, manifest, episodes, tuple(paths["decisions"]))


def _verify_teacher_source(source: Any) -> None:
    """Validate a supervised manifest's `teacher_play` provenance block."""
    closed(source, {"kind", "teacher_configs"}, "supervised source")
    if source["kind"] != "teacher_play" or not isinstance(source["teacher_configs"], list):
        raise ValueError("manifest teacher source is invalid")
    if not source["teacher_configs"]:
        raise ValueError("manifest teacher source is empty")
    for expected_index, teacher in enumerate(source["teacher_configs"]):
        closed(
            teacher,
            {"teacher_index", "policy_contract", "resolved_config", "config_sha256"},
            "teacher source entry",
        )
        if (
            teacher["teacher_index"] != expected_index
            or teacher["policy_contract"] != TEACHER_POLICY_CONTRACT
        ):
            raise ValueError("teacher source indices or contracts are invalid")
        resolved_teacher = resolve_teacher(teacher["resolved_config"])
        digest = sha256_bytes(canonical_json_bytes(resolved_teacher))
        if teacher["config_sha256"] != digest:
            raise ValueError("teacher configuration digest is invalid")


def _verified(
    path: str | Path,
) -> tuple[Path, Mapping[str, Any], dict[str, list[Path]]]:
    return verify_pv_envelope(
        path,
        kind="supervised",
        artifact_contract=SUPERVISED_ARTIFACT_CONTRACT,
        episode_schema_id=SUPERVISED_EPISODE_SCHEMA_ID,
        decision_schema_id=SUPERVISED_DECISION_SCHEMA_ID,
        verify_source=_verify_teacher_source,
    )


__all__ = [
    "SUPERVISED_ARTIFACT_CONTRACT",
    "SUPERVISED_DECISION_SCHEMA_ID",
    "SUPERVISED_EPISODE_SCHEMA_ID",
    "SUPERVISED_REQUEST_CONTRACT",
    "SupervisedSource",
    "generate_supervised_source",
    "open_supervised_source",
]
