"""Publication and verification of durable PV source envelopes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Mapping

import pyarrow.parquet as pq

from splendor_ai.bindings import (
    STAGED_ACTION_CONTRACT,
    CATALOG_CONTRACT,
    CATALOG_SHA256,
    GAME_CONTRACT,
    PLAYER_COUNT,
    SEED_CONTRACT,
)
from splendor_ai.artifacts.scalars import (
    closed,
    decimal_uint,
    sha256_digest,
    uint,
)
from splendor_ai.artifacts.envelope import open_manifest, verify_inventory, verify_payload
from splendor_ai.artifacts.identity import canonical_json_bytes, manifest_payload_sha256
from splendor_ai.artifacts.parquet import part_descriptor
from splendor_ai.starts.states import resolve_start_source

# The row-target contracts every PV source declares: the candidate-aligned policy target
# and the terminal WDL.
POLICY_TARGET_CONTRACT = "sml-candidate-policy-target-v1"
VALUE_TARGET_CONTRACT = "sml-terminal-wdl-v1"

_MANIFEST_FIELDS = {
    "artifact_contract",
    "game_contract",
    "max_game_plies",
    "catalog",
    "candidate_contract",
    "policy_target_contract",
    "value_target_contract",
    "seed_contract",
    "start_source",
    "execution_root",
    "group_count",
    "decision_count",
    "tables",
    "payload_sha256",
    "source",
}
_PART_PATTERN = re.compile(r"(episodes|decisions)/part-[0-9]{5}\.parquet\Z")


def _verify_part(root: Path, entry: Mapping[str, Any], table: str) -> Path:
    relative = entry["path"]
    if not isinstance(relative, str) or not _PART_PATTERN.fullmatch(relative):
        raise ValueError("invalid Parquet part path")
    if not relative.startswith(f"{table}/"):
        raise ValueError("Parquet part path belongs to the wrong table")
    path = verify_payload(root, relative, int(entry["byte_count"]), entry["sha256"], "artifact")
    if pq.ParquetFile(path).metadata.num_rows != int(entry["row_count"]):
        raise ValueError(f"{table} row count is invalid")
    return path


def publish_pv_source_manifest(
    root: Path,
    *,
    artifact_contract: str,
    max_game_plies: int,
    start_source: Mapping[str, Any],
    execution_root: int,
    group_count: int,
    episode_schema_id: str,
    episode_path: Path,
    episode_rows: int,
    decision_schema_id: str,
    decision_path: Path,
    decision_rows: int,
    source: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish one PV source manifest after its Parquet payloads are closed."""
    manifest: dict[str, Any] = {
        "artifact_contract": artifact_contract,
        "game_contract": GAME_CONTRACT,
        "max_game_plies": max_game_plies,
        "catalog": {"contract": CATALOG_CONTRACT, "payload_sha256": CATALOG_SHA256},
        "candidate_contract": STAGED_ACTION_CONTRACT,
        "policy_target_contract": POLICY_TARGET_CONTRACT,
        "value_target_contract": VALUE_TARGET_CONTRACT,
        "seed_contract": SEED_CONTRACT,
        "start_source": start_source,
        "execution_root": str(execution_root),
        "group_count": str(group_count),
        "decision_count": str(decision_rows),
        "tables": {
            "episodes": {
                "schema_id": episode_schema_id,
                "files": [part_descriptor(episode_path, root, episode_rows)],
            },
            "decisions": {
                "schema_id": decision_schema_id,
                "files": [part_descriptor(decision_path, root, decision_rows)],
            },
        },
        "source": source,
    }
    manifest["payload_sha256"] = manifest_payload_sha256(manifest)
    (root / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    return manifest


def _verify_manifest(
    manifest: Any,
    *,
    kind: str,
    artifact_contract: str,
    episode_schema_id: str,
    decision_schema_id: str,
    verify_source: Callable[[Any], None],
) -> dict[str, list[Mapping[str, Any]]]:
    """Decide everything a durable PV manifest decides without its payload bytes.

    Returns each table's declared file descriptors.
    """
    closed(manifest, _MANIFEST_FIELDS, f"{kind} manifest")
    if manifest["artifact_contract"] != artifact_contract:
        raise ValueError(f"unsupported {kind} artifact contract")
    if manifest_payload_sha256(manifest) != manifest["payload_sha256"]:
        raise ValueError("manifest payload identity is invalid")
    for field, expected in {
        "game_contract": GAME_CONTRACT,
        "candidate_contract": STAGED_ACTION_CONTRACT,
        "policy_target_contract": POLICY_TARGET_CONTRACT,
        "value_target_contract": VALUE_TARGET_CONTRACT,
        "seed_contract": SEED_CONTRACT,
    }.items():
        if manifest[field] != expected:
            raise ValueError(f"manifest {field} is incompatible")
    if resolve_start_source(manifest["start_source"]) != manifest["start_source"]:
        raise ValueError("manifest start_source is not resolved")
    if manifest["catalog"] != {
        "contract": CATALOG_CONTRACT,
        "payload_sha256": CATALOG_SHA256,
    }:
        raise ValueError("manifest catalog is incompatible")
    uint(manifest["max_game_plies"], 32, "max_game_plies", positive=True)
    decimal_uint(manifest["execution_root"], 64, "execution_root")
    group_count = decimal_uint(manifest["group_count"], 64, "group_count", positive=True)
    decision_count = decimal_uint(
        manifest["decision_count"], 64, "decision_count", positive=True
    )
    verify_source(manifest["source"])

    tables = manifest["tables"]
    closed(tables, {"episodes", "decisions"}, "tables")
    declared: dict[str, list[Mapping[str, Any]]] = {}
    for table, schema_id, expected_rows in (
        # One episode per orientation, one orientation per seat.
        ("episodes", episode_schema_id, group_count * PLAYER_COUNT),
        ("decisions", decision_schema_id, decision_count),
    ):
        description = tables[table]
        closed(description, {"schema_id", "files"}, f"tables.{table}")
        if (
            description["schema_id"] != schema_id
            or not isinstance(description["files"], list)
            or not description["files"]
        ):
            raise ValueError(f"invalid {table} table description")
        declared_rows = 0
        for ordinal, entry in enumerate(description["files"]):
            closed(entry, {"path", "row_count", "byte_count", "sha256"}, "file descriptor")
            if entry["path"] != f"{table}/part-{ordinal:05d}.parquet":
                raise ValueError(f"{table} part ordinals are not contiguous")
            declared_rows += decimal_uint(
                entry["row_count"], 64, "file row_count", positive=True
            )
            decimal_uint(entry["byte_count"], 64, "file byte_count", positive=True)
            sha256_digest(entry["sha256"], "artifact payload sha256")
        if declared_rows != expected_rows:
            raise ValueError(f"{table} count does not match manifest")
        declared[table] = list(description["files"])
    return declared


def verify_pv_envelope(
    path: str | Path,
    *,
    kind: str,
    artifact_contract: str,
    episode_schema_id: str,
    decision_schema_id: str,
    verify_source: Callable[[Any], None],
) -> tuple[Path, Mapping[str, Any], dict[str, list[Path]]]:
    """Verify one PV source manifest, its provenance, and its payload parts."""
    root, manifest = open_manifest(path, "artifact")
    declared = _verify_manifest(
        manifest,
        kind=kind,
        artifact_contract=artifact_contract,
        episode_schema_id=episode_schema_id,
        decision_schema_id=decision_schema_id,
        verify_source=verify_source,
    )
    paths = {
        table: [_verify_part(root, entry, table) for entry in entries]
        for table, entries in declared.items()
    }
    verify_inventory(
        root,
        {"manifest.json", *(entry["path"] for entries in declared.values() for entry in entries)},
        "artifact",
    )
    return root, manifest, paths


__all__ = [
    "POLICY_TARGET_CONTRACT",
    "VALUE_TARGET_CONTRACT",
    "publish_pv_source_manifest",
    "verify_pv_envelope",
]
