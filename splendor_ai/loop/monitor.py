"""Asynchronous arena monitor for a self-play loop resolved in `monitor` arena mode.

The loop publishes generations without playing an arena. This monitor, normally on a
CPU host that sees the loop's run root, evaluates the newest unevaluated published
actor against a ratcheting reference and publishes one immutable monitor record per
evaluation. A published regression halts the loop at its next generation boundary.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Mapping

from splendor_ai.actors.published import PublishedActor, located_actor
from splendor_ai.arena.play import run_arena
from splendor_ai.arena.results import record_arena
from splendor_ai.arena.statistics import MONITOR_MINIMUM_PAIRS, paired_t_interval
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.loop.contracts import (
    ResolvedLoop,
    arena_request,
    generation_seeds,
    resolve_loop,
)
from splendor_ai.loop.diagnostics import write_monitor_projection
from splendor_ai.loop.records import (
    MONITOR_RECORD_CONTRACT,
    GenerationRecord,
    MonitorRecord,
    generation_directory,
    monitor_directory,
    monitor_records,
    open_generation_record,
    publish_monitor_record,
    transferred_actor_generations,
)

_LOGGER = logging.getLogger(__name__)


def _verdict(interval: Mapping[str, float]) -> str:
    if interval["lower_bound"] > 0.5:
        return "improved"
    if interval["upper_bound"] < 0.5:
        return "regressed"
    return "inconclusive"


def _reference(
    resolved: ResolvedLoop, evaluated: list[MonitorRecord]
) -> tuple[dict[str, Any], int | None]:
    """Replay the ratchet: the reference advances only to certified improvements."""
    reference: dict[str, Any] = dict(resolved.definition["initial_incumbent"])
    generation: int | None = None
    for record in evaluated:
        manifest = record.manifest
        if (
            manifest["reference"] != reference
            or manifest["reference_generation"] != generation
        ):
            raise ValueError(
                f"monitor record {record.generation} does not follow the reference ratchet"
            )
        if manifest["verdict"] == "improved":
            reference = dict(manifest["actor"])
            generation = record.generation
    return reference, generation


def _published_actor(
    base: Path, resolved: ResolvedLoop, generation: int
) -> tuple[GenerationRecord, PublishedActor]:
    path = generation_directory(base, generation)
    record = open_generation_record(path / "record")
    manifest = record.manifest
    if (
        manifest["loop"]["identity"] != resolved.identity
        or manifest["loop"]["generation_index"] != generation
        or manifest["decision"] != "advance"
    ):
        raise ValueError(f"generation {generation} is not a monitored loop generation")
    actor = manifest["resulting_incumbent"]
    return record, located_actor(actor["actor"], path / "training/actor", "monitored actor")


def _project(base: Path, resolved: ResolvedLoop, records: list[MonitorRecord]) -> None:
    if records:
        write_monitor_projection(
            base / "logs/monitor",
            resolved.initial_actor.artifact_ref["payload_sha256"],
            records,
        )


def _evaluate(
    resolved: ResolvedLoop,
    base: Path,
    generation: int,
    evaluated: list[MonitorRecord],
    locations: Mapping[str, Path],
    *,
    catalog_path: str | Path,
    concurrent_games: int | None,
    parallel_workers: int | None,
) -> MonitorRecord:
    loop = resolved.definition
    record, actor_model = _published_actor(base, resolved, generation)
    reference, reference_generation = _reference(resolved, evaluated)
    reference_path = (
        locations[reference["actor"]["payload_sha256"]]
        if reference_generation is None
        else generation_directory(base, reference_generation) / "training/actor"
    )
    reference_model = located_actor(reference["actor"], reference_path, "monitor reference")
    request = arena_request(resolved, generation)
    games = run_arena(
        actor_model,
        reference_model,
        request,
        start_states=resolved.arena_starts,
        catalog_path=catalog_path,
        concurrent_games=concurrent_games,
        parallel_workers=parallel_workers,
    )
    arena = record_arena(games, request)
    interval = paired_t_interval(
        games.pair_scores(),
        alpha=loop["arena"]["gate"]["alpha"],
        minimum_pairs=MONITOR_MINIMUM_PAIRS,
    )
    statistics = {
        "config": dict(loop["arena"]["gate"]),
        **{field: value for field, value in interval.items() if field != "alpha"},
    }
    return publish_monitor_record(
        {
            "artifact_contract": MONITOR_RECORD_CONTRACT,
            "loop": {
                "identity": resolved.identity,
                "generation_index": generation,
                "generation_root": str(generation_seeds(loop["loop_seed"], generation)[0]),
            },
            "actor": record.manifest["resulting_incumbent"],
            "reference": reference,
            "reference_generation": reference_generation,
            "arena": arena,
            "statistics": statistics,
            "verdict": _verdict(interval),
        },
        monitor_directory(base, generation),
    )


def run_loop_monitor(
    loop: Mapping[str, Any],
    run_root: str | Path,
    artifact_locations: Mapping[str, str | Path],
    *,
    catalog_path: str | Path = STANDARD_CATALOG,
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    poll_seconds: float | None = None,
) -> list[MonitorRecord]:
    """Evaluate the newest unevaluated generation; with polling, follow the loop.

    Only generations below the requested bound — the preflighted horizon — are
    evaluated. Without `poll_seconds` at most one evaluation runs. With it, the monitor
    keeps evaluating the newest transferred generation, skipping intermediates it fell
    behind on, until it publishes a regression or reaches the final generation.
    """
    locations = {
        digest: Path(path).absolute() for digest, path in artifact_locations.items()
    }
    resolved = resolve_loop(loop, locations)
    if resolved.definition["arena"]["mode"] != "monitor":
        raise ValueError("loop monitor requires a loop resolved in monitor arena mode")
    base = Path(run_root).absolute() / resolved.identity
    final = resolved.generation_bound - 1
    evaluated = monitor_records(base, resolved.identity)
    # The projection is rebuildable from published records, even when none remain to run.
    _project(base, resolved, evaluated)
    while not any(record.manifest["verdict"] == "regressed" for record in evaluated):
        last = evaluated[-1].generation if evaluated else -1
        if last >= final:
            break
        ready = [
            generation
            for generation in transferred_actor_generations(base, resolved.initial_actor.files)
            if last < generation <= final
        ]
        if ready:
            record = _evaluate(
                resolved,
                base,
                ready[-1],
                evaluated,
                locations,
                catalog_path=catalog_path,
                concurrent_games=concurrent_games,
                parallel_workers=parallel_workers,
            )
            evaluated.append(record)
            _project(base, resolved, evaluated)
            _LOGGER.warning(
                "monitor generation %d: %s (mean %.4f, bounds [%.4f, %.4f])",
                record.generation,
                record.manifest["verdict"],
                record.manifest["statistics"]["sample_mean"],
                record.manifest["statistics"]["lower_bound"],
                record.manifest["statistics"]["upper_bound"],
            )
            if poll_seconds is None:
                break
        elif poll_seconds is None:
            break
        else:
            time.sleep(poll_seconds)
    return evaluated


__all__ = ["run_loop_monitor"]
