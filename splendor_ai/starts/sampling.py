"""Sample cheap reachable start states from model-free rollouts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _sample_states_arrow, _validate_sampling
from splendor_ai.policies.rule import resolve_rule_policy
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.artifacts.scalars import closed, finite, json_uint, uint
from splendor_ai.artifacts.identity import canonical_json_bytes
from splendor_ai.starts.states import (
    StartStateSet,
    import_start_state_set,
    resolve_start_source,
    resolve_supplied_states,
    selected_start_arguments,
)

START_STATE_SAMPLING_CONTRACT = "sml-start-state-sampling-v1"

_REQUEST_FIELDS = {
    "contract",
    "max_game_plies",
    "start_source",
    "sampling_root",
    "trajectory_count",
    "behaviors",
    "max_uniform_mix",
    "min_rollout_plies",
    "max_start_ply",
    "strata",
}


@dataclass(frozen=True)
class SampledStartStates:
    states: StartStateSet
    provenance: Path
    stratum_attempts: tuple[int, ...]
    stratum_emitted: tuple[int, ...]


def _bounds(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{name} must be an inclusive [min, max] pair")
    return [uint(bound, 16, name) for bound in value]


def _array(value: Any, name: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    return value


def resolve_start_state_sampling(request: Mapping[str, Any]) -> dict[str, Any]:
    """Return one exact resolved sampling request: its JSON shape here, its semantics
    (start-ply limit, mixture bound, rule behaviors, nonempty weighted strata and their
    bounds) by the native sampler's validator."""
    closed(request, _REQUEST_FIELDS, "start-state sampling request")
    if request["contract"] != START_STATE_SAMPLING_CONTRACT:
        raise ValueError("unsupported start-state sampling contract")
    behaviors = []
    for raw in _array(request["behaviors"], "behaviors"):
        closed(raw, {"policy", "weight"}, "sampling behavior")
        behaviors.append(
            {
                "policy": resolve_rule_policy(raw["policy"]),
                "weight": uint(raw["weight"], 32, "weight"),
            }
        )
    strata = []
    for raw in _array(request["strata"], "strata"):
        closed(
            raw, {"leader_prestige", "candidate_count", "weight"}, "sampling stratum"
        )
        strata.append(
            {
                "leader_prestige": _bounds(raw["leader_prestige"], "leader_prestige"),
                "candidate_count": _bounds(raw["candidate_count"], "candidate_count"),
                "weight": uint(raw["weight"], 32, "weight"),
            }
        )
    resolved = {
        "contract": START_STATE_SAMPLING_CONTRACT,
        "max_game_plies": uint(
            request["max_game_plies"], 32, "max_game_plies", positive=True
        ),
        "start_source": resolve_start_source(request["start_source"]),
        "sampling_root": json_uint(request["sampling_root"], 64, "sampling_root"),
        "trajectory_count": json_uint(
            request["trajectory_count"], 64, "trajectory_count", positive=True
        ),
        "behaviors": behaviors,
        "max_uniform_mix": finite(request["max_uniform_mix"], "max_uniform_mix"),
        "min_rollout_plies": uint(
            request["min_rollout_plies"], 32, "min_rollout_plies"
        ),
        "max_start_ply": uint(request["max_start_ply"], 32, "max_start_ply"),
        "strata": strata,
    }
    _validate_sampling(resolved)
    return resolved


def sample_start_states(
    request: Mapping[str, Any],
    output_path: str | Path,
    *,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = STANDARD_CATALOG,
    parallel_workers: int,
) -> SampledStartStates:
    """Publish `states/` as a start-state set and `provenance.parquet` beside it."""
    resolved = resolve_start_state_sampling(request)
    uint(parallel_workers, 16, "parallel_workers", positive=True)
    supplied = resolve_supplied_states(
        resolved["start_source"],
        start_states,
        expected={"max_game_plies": resolved["max_game_plies"]},
    )
    selected, state_count = selected_start_arguments(
        supplied, resolved["sampling_root"], resolved["trajectory_count"]
    )
    destination = Path(output_path).absolute()
    with atomic_output(destination, "start-state sample") as temporary:
        reader, provenance, attempts = _sample_states_arrow(
            str(Path(catalog_path)),
            resolved["max_game_plies"],
            resolved["sampling_root"],
            resolved["trajectory_count"],
            resolved["behaviors"],
            resolved["strata"],
            resolved["max_uniform_mix"],
            resolved["min_rollout_plies"],
            resolved["max_start_ply"],
            selected,
            state_count,
            parallel_workers,
        )
        states = import_start_state_set(
            reader,
            resolved["max_game_plies"],
            temporary / "states",
            catalog_path=catalog_path,
        )
        provenance = provenance.read_all()
        emitted = np.bincount(
            provenance["stratum"].to_numpy(), minlength=len(attempts)
        )
        # uint64 scalars persist as decimal strings: RFC 8785 JSON numbers stop at 2^53.
        binding = {
            "request": {
                **resolved,
                "sampling_root": str(resolved["sampling_root"]),
                "trajectory_count": str(resolved["trajectory_count"]),
            },
            "start_state_set": states.artifact_ref,
            "stratum_attempts": [str(value) for value in attempts],
        }
        table = provenance.replace_schema_metadata(
            {"sml-start-state-sampling": canonical_json_bytes(binding)}
        )
        pq.write_table(table, temporary / "provenance.parquet", compression="zstd")
    return SampledStartStates(
        StartStateSet(destination / "states", states.manifest),
        destination / "provenance.parquet",
        tuple(attempts),
        tuple(int(value) for value in emitted),
    )


__all__ = [
    "START_STATE_SAMPLING_CONTRACT",
    "SampledStartStates",
    "resolve_start_state_sampling",
    "sample_start_states",
]
