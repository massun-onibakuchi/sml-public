"""Start sources and the native-validated durable supplied public decision states."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from splendor_ai.bindings import (
    STAGED_ACTION_CONTRACT,
    CATALOG_CONTRACT,
    CATALOG_SHA256,
    GAME_CONTRACT,
)
from splendor_ai.bindings._cppsml import (
    _import_start_states_arrow,
    _start_coordinates,
)
from splendor_ai.artifacts.envelope import open_manifest, verify_inventory, verify_payload
from splendor_ai.artifacts.kinds import START_STATE_SET_KIND
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.artifacts.scalars import artifact_ref, closed, decimal_uint, uint
from splendor_ai.artifacts.identity import canonical_json_bytes, manifest_payload_sha256
from splendor_ai.artifacts.parquet import part_descriptor

_STATE_SCHEMA_ID = "sml-start-states-v2"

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
class StartStateSet:
    root: Path
    manifest: Mapping[str, Any]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": START_STATE_SET_KIND,
            "payload_sha256": self.manifest["payload_sha256"],
        }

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
        """Read only parts containing coordinates selected for `groups`."""
        if isinstance(execution_root, bool) or not isinstance(execution_root, int) or not 0 <= execution_root < 1 << 64:
            raise ValueError("execution_root must be a uint64")
        if not isinstance(groups, range) or groups.step != 1 or not groups:
            raise ValueError("groups must be a non-empty contiguous ascending range")
        if not (0 <= groups.start and groups.stop <= 1 << 64):
            raise ValueError("group ids must be uint64")
        if domain not in {"group-start", "arena-start"}:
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
        # The native decoder checks exact membership and restores plan order, including
        # repeated starts; the reader need not sort or revalidate that same selection.
        return pa.concat_tables(tables).to_reader()


def import_start_state_set(
    states: pa.Table | pa.RecordBatchReader,
    max_game_plies: int,
    output_path: str | Path,
    *,
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> StartStateSet:
    """Validate every authored row natively and publish one immutable state set."""
    max_game_plies = uint(
        max_game_plies, 32, "max_game_plies", positive=True
    )
    reader = states.to_reader() if isinstance(states, pa.Table) else states
    if not isinstance(reader, pa.RecordBatchReader):
        raise TypeError("states must be an Arrow Table or RecordBatchReader")
    destination = Path(output_path).absolute()
    with atomic_output(destination, "artifact") as temporary:
        canonical = _import_start_states_arrow(
            str(Path(catalog_path)), max_game_plies, reader
        ).read_all()
        if canonical.num_rows <= 0:
            raise RuntimeError("native start-state import returned no rows")
        state_path = temporary / "states/part-00000.parquet"
        state_path.parent.mkdir()
        pq.write_table(canonical, state_path, compression="zstd")
        manifest: dict[str, Any] = {
            "artifact_contract": START_STATE_SET_KIND,
            "game_contract": GAME_CONTRACT,
            "max_game_plies": max_game_plies,
            "catalog": {"contract": CATALOG_CONTRACT, "payload_sha256": CATALOG_SHA256},
            "candidate_contract": STAGED_ACTION_CONTRACT,
            "state_schema": _STATE_SCHEMA_ID,
            "state_count": str(canonical.num_rows),
            "files": [part_descriptor(state_path, temporary, canonical.num_rows)],
        }
        manifest["payload_sha256"] = manifest_payload_sha256(manifest)
        (temporary / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    return StartStateSet(destination, manifest)


def open_start_state_set(path: str | Path) -> StartStateSet:
    """Verify a supplied-state durable envelope without revalidating its states."""
    root, manifest = open_manifest(path, "start-state artifact")
    closed(manifest, _MANIFEST_FIELDS, "start-state manifest")
    if (
        manifest["artifact_contract"] != START_STATE_SET_KIND
        or manifest["game_contract"] != GAME_CONTRACT
        or manifest["candidate_contract"] != STAGED_ACTION_CONTRACT
        or manifest["state_schema"] != _STATE_SCHEMA_ID
    ):
        raise ValueError("start-state manifest contracts are incompatible")
    if manifest["catalog"] != {"contract": CATALOG_CONTRACT, "payload_sha256": CATALOG_SHA256}:
        raise ValueError("start-state catalog is incompatible")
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


def resolve_start_source(raw: Mapping[str, Any]) -> dict[str, Any]:
    """One closed start source: the native initial setup, or a supplied-state artifact."""
    if raw == {"kind": "initial_setup"}:
        return {"kind": "initial_setup"}
    closed(raw, {"kind", "artifact"}, "start_source")
    if raw["kind"] != "supplied_states":
        raise ValueError("supplied start source is invalid")
    return {
        "kind": "supplied_states",
        "artifact": artifact_ref(raw["artifact"], START_STATE_SET_KIND, "start state artifact"),
    }


def resolve_supplied_states(
    start_source: Mapping[str, Any],
    locator: str | Path | StartStateSet | None,
    *,
    expected: Mapping[str, Any],
) -> StartStateSet | None:
    """Open the supplied-state artifact a resolved start source names, or None.

    `expected` names the manifest fields the consumer pins, so a loop can require the
    full game envelope while a single generation run pins only its resolved config.
    """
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
    """Return the native selected-state reader and state count for one schedule."""
    if states is None:
        return None, 0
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