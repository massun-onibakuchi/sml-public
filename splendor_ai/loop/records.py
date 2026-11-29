"""Durable loop generation and monitor records, and the run-root layout holding them.

The loop host and the monitor host may see each other's publications through a file
sync that copies each file atomically but a directory file by file. A transferred
artifact therefore counts as published once every file it requires is present; a
partially transferred directory is pending, while a complete but invalid one is an
error.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from splendor_ai.artifacts.envelope import open_manifest, verify_inventory
from splendor_ai.artifacts.kinds import (
    ACTOR_KINDS,
    PV_LEARNER_CHECKPOINT_KIND,
)
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.artifacts.scalars import (
    artifact_ref,
    closed,
    sha256_digest,
    uint,
)
from splendor_ai.artifacts.identity import canonical_json_bytes, manifest_payload_sha256
from splendor_ai.sources.self_play import SELF_PLAY_ARTIFACT_CONTRACT
from splendor_ai.sources.supervised import SUPERVISED_ARTIFACT_CONTRACT
from splendor_ai.training.contracts import MODEL_CHECKPOINT_KINDS

GENERATION_RECORD_CONTRACT = "sml-loop-generation-v5"
MONITOR_RECORD_CONTRACT = "sml-loop-monitor-v2"
_SUMMARY = {"games", "wins", "draws", "losses"}
_ARENA_RECORD_FIELDS = (
    "start_source",
    "search",
    "pair_count",
    "schedule_sha256",
    "pairs",
    "by_challenger_seat",
    "aggregate",
    "termination_counts",
)
# Canonical generation directory names: at least five digits, no other leading zeros.
_GENERATION = re.compile(r"generation-([0-9]{5}|[1-9][0-9]{5,})\Z")
_GATE_FIELDS = {
    "config",
    "sample_mean",
    "sample_sd",
    "standard_error",
    "t_critical",
    "lower_bound",
}
_FIELDS = {
    "artifact_contract",
    "loop",
    "incumbent",
    "self_play",
    "challenger",
    "arena",
    "gate",
    "decision",
    "resulting_incumbent",
    "next_challenger_parent",
    "payload_sha256",
}
_MONITOR_FIELDS = {
    "artifact_contract",
    "loop",
    "actor",
    "reference",
    "reference_generation",
    "arena",
    "statistics",
    "verdict",
    "payload_sha256",
}


@dataclass(frozen=True)
class GenerationRecord:
    root: Path
    manifest: Mapping[str, Any]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": GENERATION_RECORD_CONTRACT,
            "payload_sha256": self.manifest["payload_sha256"],
        }


@dataclass(frozen=True)
class MonitorRecord:
    root: Path
    manifest: Mapping[str, Any]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": MONITOR_RECORD_CONTRACT,
            "payload_sha256": self.manifest["payload_sha256"],
        }

    @property
    def generation(self) -> int:
        return int(self.manifest["loop"]["generation_index"])


def _actor(value: Mapping[str, Any], name: str) -> None:
    """An actor and its parameters: a learner checkpoint, or the weights file of a PPO actor
    the lineage started from."""
    closed(value, {"actor", "checkpoint"}, name)
    artifact_ref(value["actor"], ACTOR_KINDS, f"{name}.actor")
    artifact_ref(value["checkpoint"], MODEL_CHECKPOINT_KINDS, f"{name}.checkpoint")


def _arena(arena: Mapping[str, Any]) -> None:
    closed(arena, set(_ARENA_RECORD_FIELDS), "record arena")
    closed(arena["aggregate"], _SUMMARY, "arena aggregate")
    closed(
        arena["termination_counts"],
        {"target_score_equal_turns", "max_game_plies"},
        "arena termination counts",
    )
    if (
        not isinstance(arena["by_challenger_seat"], list)
        or len(arena["by_challenger_seat"]) != 2
    ):
        raise ValueError("record arena seat summaries are invalid")
    for summary in arena["by_challenger_seat"]:
        closed(summary, _SUMMARY | {"seat"}, "arena seat summary")


def _envelope(
    manifest: Mapping[str, Any], fields: set[str], contract: str, name: str
) -> None:
    closed(manifest, fields, name)
    if manifest["artifact_contract"] != contract:
        raise ValueError(f"unsupported {name}")
    sha256_digest(manifest["payload_sha256"], "payload_sha256")
    closed(
        manifest["loop"],
        {"identity", "generation_index", "generation_root"},
        "record loop",
    )


def _shape(manifest: Mapping[str, Any]) -> None:
    """Gate structural compatibility; the composing controller establishes every value."""
    _envelope(manifest, _FIELDS, GENERATION_RECORD_CONTRACT, "loop generation record")
    _actor(manifest["incumbent"], "incumbent")
    _actor(manifest["resulting_incumbent"], "resulting incumbent")

    self_play = manifest["self_play"]
    closed(
        self_play,
        {
            "start_source",
            "artifact",
            "termination_counts",
            "replay_window",
            "supervised_anchor",
            "prepared_cache_key",
        },
        "record self-play",
    )
    artifact_ref(self_play["artifact"], SELF_PLAY_ARTIFACT_CONTRACT, "self-play artifact")
    for reference in self_play["replay_window"]:
        artifact_ref(reference, SELF_PLAY_ARTIFACT_CONTRACT, "replay source")
    if self_play["supervised_anchor"] is not None:
        artifact_ref(
            self_play["supervised_anchor"],
            SUPERVISED_ARTIFACT_CONTRACT,
            "supervised anchor",
        )

    challenger = manifest["challenger"]
    closed(
        challenger,
        {"parent_checkpoint", "training_identity", "checkpoint", "actor"},
        "record challenger",
    )
    artifact_ref(
        challenger["parent_checkpoint"],
        MODEL_CHECKPOINT_KINDS,
        "challenger parent checkpoint",
    )
    artifact_ref(
        challenger["checkpoint"], PV_LEARNER_CHECKPOINT_KIND, "challenger checkpoint"
    )
    artifact_ref(challenger["actor"], ACTOR_KINDS, "challenger actor")

    arena = manifest["arena"]
    gate = manifest["gate"]
    decision = manifest["decision"]
    if decision not in {"promote", "reject", "advance"} or not (
        (arena is None) == (gate is None) == (decision == "advance")
    ):
        raise ValueError("record arena, gate, and decision disagree")
    if arena is not None:
        _arena(arena)
        closed(gate, _GATE_FIELDS, "record gate")
        closed(gate["config"], {"contract", "alpha"}, "record gate config")
    artifact_ref(
        manifest["next_challenger_parent"],
        MODEL_CHECKPOINT_KINDS,
        "next challenger parent",
    )


def _monitor_shape(manifest: Mapping[str, Any]) -> None:
    _envelope(manifest, _MONITOR_FIELDS, MONITOR_RECORD_CONTRACT, "loop monitor record")
    _actor(manifest["actor"], "monitored actor")
    _actor(manifest["reference"], "monitor reference")
    if manifest["reference_generation"] is not None:
        uint(manifest["reference_generation"], 32, "reference_generation")
    _arena(manifest["arena"])
    statistics = manifest["statistics"]
    closed(statistics, _GATE_FIELDS | {"upper_bound"}, "monitor statistics")
    closed(statistics["config"], {"contract", "alpha"}, "monitor statistics config")
    if manifest["verdict"] not in {"improved", "regressed", "inconclusive"}:
        raise ValueError("monitor verdict is invalid")


def _reject_nonstandard(literal: str) -> Any:
    raise ValueError(f"loop record is not canonical JSON: {literal}")


def _publish(
    value: Mapping[str, Any], destination: str | Path, shape: Callable[..., None]
) -> tuple[Path, dict[str, Any]]:
    target = Path(destination).absolute()
    manifest = dict(value)
    manifest["payload_sha256"] = manifest_payload_sha256(manifest)
    shape(manifest)
    with atomic_output(target, "loop record") as temporary:
        (temporary / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    return target, manifest


def _open(path: str | Path, shape: Callable[..., None]) -> tuple[Path, Any]:
    root, manifest = open_manifest(
        path, "loop record", parse_constant=_reject_nonstandard
    )
    shape(manifest)
    if manifest_payload_sha256(manifest) != manifest["payload_sha256"]:
        raise ValueError("loop record payload identity is invalid")
    verify_inventory(root, {"manifest.json"}, "loop record")
    return root, manifest


def publish_generation_record(
    value: Mapping[str, Any], destination: str | Path
) -> GenerationRecord:
    """Persist one composed generation record."""
    return GenerationRecord(*_publish(value, destination, _shape))


def open_generation_record(path: str | Path) -> GenerationRecord:
    return GenerationRecord(*_open(path, _shape))


def publish_monitor_record(
    value: Mapping[str, Any], destination: str | Path
) -> MonitorRecord:
    """Persist one composed asynchronous monitor evaluation."""
    return MonitorRecord(*_publish(value, destination, _monitor_shape))


def open_monitor_record(path: str | Path) -> MonitorRecord:
    return MonitorRecord(*_open(path, _monitor_shape))


def generation_directory(base: Path, generation: int) -> Path:
    return base / f"generation-{generation:05d}"


def monitor_directory(base: Path, generation: int) -> Path:
    return base / "monitor" / f"generation-{generation:05d}"


def _indexed(root: Path) -> list[tuple[int, Path]]:
    children = []
    for child in root.iterdir() if root.exists() else ():
        match = _GENERATION.fullmatch(child.name)
        if match:
            children.append((int(match.group(1)), child))
    return sorted(children)


def _transferred(root: Path, files: tuple[str, ...]) -> bool:
    return all((root / name).exists() for name in files)


def recorded_generations(base: Path) -> list[int]:
    """Return the dense prefix of published generation records under `base`."""
    directories = _indexed(base)
    if any(not path.is_dir() for _, path in directories):
        raise ValueError("loop generation path is not a directory")
    if [index for index, _ in directories] != list(range(len(directories))):
        raise ValueError("loop generation directories are not a dense prefix")
    recorded = [i for i, path in directories if (path / "record").exists()]
    if recorded != list(range(len(recorded))):
        incomplete = next(
            i for i, path in directories if not (path / "record").exists()
        )
        raise ValueError(
            f"loop generation records continue after incomplete generation {incomplete}"
        )
    if len(directories) - len(recorded) > 1:
        raise ValueError("loop has multiple incomplete generation directories")
    return recorded


def monitor_records(base: Path, identity: str) -> list[MonitorRecord]:
    """Open every transferred monitor record of one loop, in generation order."""
    records: list[MonitorRecord] = []
    for generation, child in _indexed(base / "monitor"):
        if not _transferred(child, ("manifest.json",)):
            continue
        record = open_monitor_record(child)
        if (
            record.manifest["loop"]["identity"] != identity
            or record.generation != generation
        ):
            raise ValueError(f"monitor record {child} belongs to another generation")
        records.append(record)
    return records


def transferred_actor_generations(base: Path, actor_files: tuple[str, ...]) -> list[int]:
    """Generations whose record and challenger payload have all arrived.

    Unlike `recorded_generations`, this tolerates gaps and in-flight generations: a
    monitor host may receive a newer generation before an older one.
    """
    return [
        generation
        for generation, child in _indexed(base)
        if _transferred(child / "record", ("manifest.json",))
        and _transferred(child / "training/actor", actor_files)
    ]


__all__ = [
    "GENERATION_RECORD_CONTRACT",
    "MONITOR_RECORD_CONTRACT",
    "GenerationRecord",
    "MonitorRecord",
    "generation_directory",
    "monitor_directory",
    "monitor_records",
    "open_generation_record",
    "open_monitor_record",
    "publish_generation_record",
    "publish_monitor_record",
    "recorded_generations",
    "transferred_actor_generations",
]
