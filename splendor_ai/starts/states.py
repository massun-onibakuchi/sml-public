"""Start sources and natively validated supplied public decision states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from splendor_ai.bindings import STANDARD_CATALOG, game_identity
from splendor_ai.bindings._cppsml import (
    _import_start_states_arrow,
    _start_coordinates,
)
from splendor_ai.artifacts.envelope import open_manifest, seal_manifest, verify_inventory, verify_payload
from splendor_ai.artifacts.kinds import START_STATE_SET_KIND
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.artifacts.scalars import artifact_ref, closed, decimal_uint, uint
from splendor_ai.artifacts.identity import ManifestArtifact, manifest_payload_sha256
from splendor_ai.artifacts.parquet import part_descriptor

_STATE_SCHEMA_ID = "sml-start-states-v3"

_MANIFEST_FIELDS = {
    "artifact_contract",
    "game_contract",
    "max_game_plies",
    "catalog",
    "candidate_contract",
    "state_schema",
    "state_count",
    "files",
    "payload_sha256",
}


@dataclass(frozen=True)
class StartStateSet(ManifestArtifact):
    @property
    def state_count(self) -> int:
        return int(self.manifest["state_count"])

    def selected_reader(
        self,
        execution_root: int,
        groups: range,
        *,
        domain: str = "group-start",
    ) -> pa.RecordBatchReader:
        uint(execution_root, 64, "execution_root")
        if not isinstance(groups, range) or groups.step != 1 or not groups:
            raise ValueError("groups must be a non-empty contiguous ascending range")
        if not (0 <= groups.start and groups.stop <= 1 << 64):
            raise ValueError("group ids must be uint64")
        if domain not in {"group-start", "arena-start", "fork-start"}:
            raise ValueError("unsupported start selection domain")
        coordinates = np.unique(
            _start_coordinates(
                execution_root, domain, groups.start, len(groups), self.state_count
            )
        )
        tables: list[pa.Table] = []
        first_coordinate = 0
        first_selected = 0
        for descriptor in self.manifest["files"]:
            row_count = int(descriptor["row_count"])
            last_coordinate = first_coordinate + row_count
            last_selected = int(np.searchsorted(coordinates, last_coordinate))
            part_coordinates = coordinates[first_selected:last_selected]
            if part_coordinates.size:
                tables.append(
                    pq.read_table(
                        self.root / descriptor["path"],
                        filters=pc.field("start_coordinate").isin(pa.array(part_coordinates)),
                    )
                )
            first_coordinate = last_coordinate
            first_selected = last_selected
        if not tables:
            raise RuntimeError("selected start-state rows are missing")
        # The native decoder checks membership and restores plan order.
        return pa.concat_tables(tables).to_reader()


def _write_start_states(
    temporary: Path, canonical: pa.Table, max_game_plies: int
) -> dict[str, Any]:
    if canonical.num_rows <= 0:
        raise RuntimeError("native start-state import returned no rows")
    state_path = temporary / "states/part-00000.parquet"
    state_path.parent.mkdir()
    pq.write_table(canonical, state_path, compression="zstd")
    manifest: dict[str, Any] = {
        "artifact_contract": START_STATE_SET_KIND,
        **game_identity(),
        "max_game_plies": max_game_plies,
        "state_schema": _STATE_SCHEMA_ID,
        "state_count": str(canonical.num_rows),
        "files": [part_descriptor(state_path, temporary, canonical.num_rows)],
    }
    (temporary / "manifest.json").write_bytes(seal_manifest(manifest))
    return manifest


def import_start_state_set(
    states: pa.Table | pa.RecordBatchReader,
    max_game_plies: int,
    output_path: str | Path,
    *,
    catalog_path: str | Path = STANDARD_CATALOG,
    validated: bool = False,
) -> StartStateSet:
    """Rows: `start_coordinate`, `state`, nullable `first_choice` (forks; column optional).
    `validated=True` publishes an already-native-encoded `sml-start-states-v3` table or stream
    without decoding and re-validating every state."""
    max_game_plies = uint(
        max_game_plies, 32, "max_game_plies", positive=True
    )
    if validated:
        if not isinstance(states, (pa.Table, pa.RecordBatchReader)):
            raise TypeError("states must be an Arrow Table or RecordBatchReader")
        destination = Path(output_path).absolute()
        with atomic_output(destination, "artifact") as temporary:
            canonical = states if isinstance(states, pa.Table) else states.read_all()
            manifest = _write_start_states(temporary, canonical, max_game_plies)
        return StartStateSet(destination, manifest)
    if isinstance(states, pa.Table) and "first_choice" not in states.column_names:
        states = states.append_column(
            pa.field("first_choice", pa.string(), nullable=True),
            pa.nulls(states.num_rows, pa.string()),
        )
    reader = states.to_reader() if isinstance(states, pa.Table) else states
    if not isinstance(reader, pa.RecordBatchReader):
        raise TypeError("states must be an Arrow Table or RecordBatchReader")
    destination = Path(output_path).absolute()
    with atomic_output(destination, "artifact") as temporary:
        canonical = _import_start_states_arrow(
            str(Path(catalog_path)), max_game_plies, reader
        ).read_all()
        manifest = _write_start_states(temporary, canonical, max_game_plies)
    return StartStateSet(destination, manifest)


def open_start_state_set(path: str | Path) -> StartStateSet:
    """Verifies the envelope, not the states."""
    root, manifest = open_manifest(path, "start-state artifact")
    closed(manifest, _MANIFEST_FIELDS, "start-state manifest")
    if (
        manifest["artifact_contract"] != START_STATE_SET_KIND
        or manifest["state_schema"] != _STATE_SCHEMA_ID
        or any(manifest[field] != value for field, value in game_identity().items())
    ):
        raise ValueError("start-state manifest contracts are incompatible")
    uint(manifest["max_game_plies"], 32, "max_game_plies", positive=True)
    state_count = decimal_uint(manifest["state_count"], 64, "state_count", positive=True)
    if manifest_payload_sha256(manifest) != manifest["payload_sha256"]:
        raise ValueError("start-state payload identity is invalid")
    if not isinstance(manifest["files"], list) or not manifest["files"]:
        raise ValueError("start-state files must be a nonempty array")
    expected_rows = 0
    named_files = {"manifest.json"}
    for ordinal, descriptor in enumerate(manifest["files"]):
        closed(descriptor, {"path", "row_count", "byte_count", "sha256"}, "state file")
        expected_path = f"states/part-{ordinal:05d}.parquet"
        if descriptor["path"] != expected_path:
            raise ValueError("start-state part ordinals are not contiguous")
        rows = decimal_uint(descriptor["row_count"], 64, "state row_count", positive=True)
        size = decimal_uint(descriptor["byte_count"], 64, "state byte_count", positive=True)
        verify_payload(root, expected_path, size, descriptor["sha256"], "start-state file")
        expected_rows += rows
        named_files.add(expected_path)
    if expected_rows != state_count:
        raise ValueError("start-state file rows do not match state_count")
    verify_inventory(root, named_files, "start-state artifact")
    return StartStateSet(root, manifest)


def resolve_start_source(raw: Mapping[str, Any], *, forks: bool = False) -> dict[str, Any]:
    """Initial setup, supplied states, or (`forks`, search self-play only) forks: group g
    plays fork g once, its counterfactual MAIN first choice before any search."""
    if raw == {"kind": "initial_setup"}:
        return {"kind": "initial_setup"}
    closed(raw, {"kind", "artifact"}, "start_source")
    if raw["kind"] not in ({"supplied_states", "forks"} if forks else {"supplied_states"}):
        raise ValueError("supplied start source is invalid")
    return {
        "kind": raw["kind"],
        "artifact": artifact_ref(raw["artifact"], START_STATE_SET_KIND, "start state artifact"),
    }


def resolve_supplied_states(
    start_source: Mapping[str, Any],
    locator: str | Path | StartStateSet | None,
    *,
    expected: Mapping[str, Any],
) -> StartStateSet | None:
    """None for initial setup; `expected` names the manifest fields the consumer pins."""
    if start_source["kind"] == "initial_setup":
        if locator is not None:
            raise ValueError("initial_setup does not accept a start-state locator")
        return None
    if locator is None:
        raise ValueError("supplied_states requires its start-state artifact locator")
    states = (
        open_start_state_set(locator) if isinstance(locator, (str, Path)) else locator
    )
    if (
        not isinstance(states, StartStateSet)
        or states.artifact_ref != start_source["artifact"]
    ):
        raise ValueError("start-state locator does not match its resolved artifact reference")
    if any(states.manifest[field] != value for field, value in expected.items()):
        raise ValueError("start-state artifact is incompatible with its resolved contracts")
    return states


def selected_start_arguments(
    states: StartStateSet | None,
    execution_root: int,
    count: int,
    *,
    domain: str = "group-start",
) -> tuple[pa.RecordBatchReader | None, int]:
    if states is None:
        return None, 0
    if domain == "fork-start" and count != states.state_count:
        raise ValueError("a fork run plays every start of its fork set once")
    return (
        states.selected_reader(execution_root, range(count), domain=domain),
        states.state_count,
    )


__all__ = [
    "StartStateSet",
    "import_start_state_set",
    "open_start_state_set",
    "resolve_start_source",
    "resolve_supplied_states",
    "selected_start_arguments",
]