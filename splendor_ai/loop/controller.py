"""Self-play, challenger training, and gated or monitored generation controller."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, TypeVar

from splendor_ai.actors.published import PublishedActor, open_actor
from splendor_ai.arena.play import run_arena
from splendor_ai.arena.results import record_arena
from splendor_ai.arena.statistics import promotion_gate
from splendor_ai.artifacts.output import replace_file
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.preparation.cache import PreparedCache, prepare_training_cache
from splendor_ai.preparation.composition import PVSource
from splendor_ai.artifacts.scalars import closed, json_uint
from splendor_ai.artifacts.identity import canonical_json_bytes
from splendor_ai.loop.contracts import (
    ResolvedLoop,
    arena_request,
    challenger_training_settings,
    generation_seeds,
    resolve_loop,
    self_play_request,
)
from splendor_ai.loop.diagnostics import (
    generation_elo,
    project,
    write_generation_diagnostics,
)
from splendor_ai.loop.records import (
    GENERATION_RECORD_CONTRACT,
    GenerationRecord,
    generation_directory,
    monitor_records,
    open_generation_record,
    publish_generation_record,
    recorded_generations,
)
from splendor_ai.sources.self_play import (
    SelfPlaySource,
    generate_self_play_source,
    open_self_play_source,
)
from splendor_ai.training.checkpoint import (
    LearnerCheckpoint,
    WeightsCheckpoint,
    export_checkpoint_actor,
    open_learner_checkpoint,
    open_model_checkpoint,
)
from splendor_ai.training.contracts import (
    TRAINING_RUN_CONTRACT,
    resolve_training_run,
    training_identity,
    training_steps,
)
from splendor_ai.training.reference_entropy import ReferenceEntropy, policy_target_reference
from splendor_ai.training.fit import resume_training, train_warm_start
from splendor_ai.training.value_means import checkpoint_actor_values, main_decision_rows, mean_actor_value


_PublishedArtifactT = TypeVar("_PublishedArtifactT")


@dataclass(frozen=True)
class _Lineage:
    incumbent_actor: Mapping[str, str]
    incumbent_checkpoint: Mapping[str, str]
    challenger_parent: Mapping[str, str]


@dataclass(frozen=True)
class _ExecutionSettings:
    base: Path
    catalog_path: str | Path
    device_type: str
    data_workers: int
    concurrent_games: int
    parallel_workers: int | None
    checkpoint_interval: int
    # A softened policy target's frozen reference, evaluated where its rows are prepared.
    reference_entropy: ReferenceEntropy | None


def _push_replay(
    history: list[SelfPlaySource], source: SelfPlaySource, resolved: ResolvedLoop
) -> None:
    """Append one generation's self-play and keep exactly the replay window."""
    history.append(source)
    del history[: -resolved.definition["replay_window_generations"]]


def _training_sources(
    resolved: ResolvedLoop, history: list[SelfPlaySource]
) -> list[PVSource]:
    """The fixed supervised anchor, when present, then the replay window in order."""
    anchor = [resolved.supervised_anchor] if resolved.supervised_anchor else []
    return [*anchor, *history]


def _quarantine(path: Path) -> None:
    holding = Path(
        tempfile.mkdtemp(prefix=f".mismatched-{path.name}.", dir=path.parent)
    )
    os.rename(path, holding / path.name)


def _reopen_published(
    path: Path,
    reopen: Callable[[Path], _PublishedArtifactT],
    belongs: Callable[[_PublishedArtifactT], bool],
) -> _PublishedArtifactT | None:
    """Reuse a stage artifact bound to exact inputs; set any other aside."""
    if not path.exists():
        return None
    try:
        artifact = reopen(path)
    except (OSError, ValueError):
        _quarantine(path)
        return None
    if belongs(artifact):
        return artifact
    _quarantine(path)
    return None


def _complete_training(
    generation_path: Path,
    resolved_run: Mapping[str, Any],
    parent: LearnerCheckpoint | WeightsCheckpoint,
    cache: PreparedCache,
    checkpoint_interval: int,
    *,
    device_type: str,
    data_workers: int,
    catalog_path: str | Path,
) -> LearnerCheckpoint:
    training_root = generation_path / "training"
    interval_root = training_root / "checkpoints"
    latest_path = training_root / "latest-checkpoint"
    selected_path = training_root / "selected-checkpoint"
    identity = training_identity(resolved_run)
    terminal_step = training_steps(resolved_run, len(cache.rows("train")))[2]

    def same_run(item: LearnerCheckpoint) -> bool:
        return item.manifest["training_identity"] == identity

    def step(item: LearnerCheckpoint) -> int:
        return int(item.manifest["progress"]["optimizer_step"])

    latest = _reopen_published(
        latest_path,
        open_learner_checkpoint,
        lambda item: same_run(item) and step(item) == terminal_step,
    )
    selected = _reopen_published(
        selected_path,
        open_learner_checkpoint,
        lambda item: same_run(item) and 0 < step(item) <= terminal_step,
    )
    if latest is not None and selected is not None:
        return selected
    if selected is not None:
        _quarantine(selected_path)
    compatible = [latest] if latest is not None else []
    for path in list(interval_root.glob("checkpoint-*")):
        checkpoint = _reopen_published(path, open_learner_checkpoint, same_run)
        if checkpoint is not None:
            compatible.append(checkpoint)
    compatible.sort(key=step)
    arguments = {
        "cache": cache,
        "checkpoint_root": interval_root,
        "log_root": training_root / "logs",
        "checkpoint_interval": checkpoint_interval,
        "device_type": device_type,
        "data_workers": data_workers,
        "catalog_path": catalog_path,
        "latest_checkpoint_path": latest_path,
        "selected_checkpoint_path": selected_path,
    }
    if compatible:
        return resume_training(resolved_run, compatible[-1], **arguments)
    return train_warm_start(resolved_run, parent, **arguments)


def _self_play_belongs(source: SelfPlaySource, request: Mapping[str, Any]) -> bool:
    manifest = source.manifest
    return (
        manifest["max_game_plies"] == request["max_game_plies"]
        and manifest["start_source"] == request["start_source"]
        and manifest["execution_root"] == str(request["execution_root"])
        and manifest["group_count"] == str(request["group_count"])
        and manifest["source"]
        == {
            "kind": "search_self_play",
            "generator": request["generator"],
            "search": request["search"],
            "playout_cap": request["playout_cap"],
            "loop": request["loop"],
        }
    )


def _resume_generation(
    base: Path,
    resolved: ResolvedLoop,
    locations: dict[str, Path],
    history: list[SelfPlaySource],
    lineage: _Lineage,
    generation: int,
) -> tuple[GenerationRecord, _Lineage]:
    generation_path = generation_directory(base, generation)
    record = open_generation_record(generation_path / "record")
    manifest = record.manifest
    generation_root = generation_seeds(resolved.definition["loop_seed"], generation)[0]
    if (
        manifest["loop"]["identity"] != resolved.identity
        or manifest["loop"]["generation_index"] != generation
        or manifest["loop"]["generation_root"] != str(generation_root)
        or manifest["incumbent"]
        != {
            "actor": lineage.incumbent_actor,
            "checkpoint": lineage.incumbent_checkpoint,
        }
        or manifest["challenger"]["parent_checkpoint"] != lineage.challenger_parent
    ):
        raise ValueError("loop generation record breaks its lineage")
    challenger = manifest["challenger"]
    locations[challenger["checkpoint"]["payload_sha256"]] = (
        generation_path / "training/selected-checkpoint"
    )
    locations[challenger["actor"]["payload_sha256"]] = generation_path / "training/actor"
    self_play = open_self_play_source(generation_path / "self-play")
    if not _self_play_belongs(
        self_play, self_play_request(resolved, generation, lineage.incumbent_actor)
    ):
        raise ValueError("existing generation self-play artifact is incompatible")
    if self_play.artifact_ref != manifest["self_play"]["artifact"]:
        raise ValueError("record self-play artifact is unavailable or incompatible")
    _push_replay(history, self_play, resolved)
    resulting = manifest["resulting_incumbent"]
    return record, _Lineage(
        resulting["actor"], resulting["checkpoint"], manifest["next_challenger_parent"]
    )


def _resume_prefix(
    base: Path,
    resolved: ResolvedLoop,
    locations: dict[str, Path],
) -> tuple[list[GenerationRecord], _Lineage, list[SelfPlaySource]]:
    records: list[GenerationRecord] = []
    history: list[SelfPlaySource] = []
    lineage = _Lineage(
        resolved.initial_actor.artifact_ref,
        resolved.initial_checkpoint.artifact_ref,
        resolved.initial_checkpoint.artifact_ref,
    )
    for generation in recorded_generations(base):
        record, lineage = _resume_generation(
            base, resolved, locations, history, lineage, generation
        )
        records.append(record)
    actor = open_actor(locations[lineage.incumbent_actor["payload_sha256"]])
    checkpoint = open_model_checkpoint(
        locations[lineage.incumbent_checkpoint["payload_sha256"]]
    )
    parent = open_model_checkpoint(locations[lineage.challenger_parent["payload_sha256"]])
    if (
        actor.artifact_ref != lineage.incumbent_actor
        or checkpoint.artifact_ref != lineage.incumbent_checkpoint
        or parent.artifact_ref != lineage.challenger_parent
    ):
        raise ValueError(
            "current loop lineage artifacts are unavailable or incompatible"
        )
    return records, lineage, history


def _project_generation(
    writer: Any,
    resolved: ResolvedLoop,
    record: GenerationRecord,
    history: list[SelfPlaySource],
    train_row_cache: dict[str, int],
    elo: Mapping[int, Mapping[str, float]],
) -> None:
    generation = record.manifest["loop"]["generation_index"]
    write_generation_diagnostics(
        writer,
        record.manifest,
        history[-1],
        _training_sources(resolved, history),
        resolved.definition["challenger_training"]["preparation"]["split"],
        train_row_cache=train_row_cache,
        elo=elo.get(generation, {}),
        value_means=_value_mean_scalars(record.root.parent),
    )


def _rebuild_projection(
    resolved: ResolvedLoop,
    records: list[GenerationRecord],
    settings: _ExecutionSettings,
    train_row_cache: dict[str, int],
) -> None:
    if not records:
        return
    elo = generation_elo(_root_digest(resolved), records)

    def emit(writer: Any) -> None:
        history: list[SelfPlaySource] = []
        for record in records:
            generation = record.manifest["loop"]["generation_index"]
            source = open_self_play_source(
                generation_directory(settings.base, generation) / "self-play"
            )
            _push_replay(history, source, resolved)
            _project_generation(writer, resolved, record, history, train_row_cache, elo)

    project(settings.base / "logs/loop", emit, rebuild=True)


def _root_digest(resolved: ResolvedLoop) -> str:
    return resolved.initial_actor.artifact_ref["payload_sha256"]


def _prepare_generation_data(
    generation_path: Path,
    resolved: ResolvedLoop,
    generation: int,
    lineage: _Lineage,
    settings: _ExecutionSettings,
    locations: dict[str, Path],
    history: list[SelfPlaySource],
) -> tuple[PreparedCache, PublishedActor, LearnerCheckpoint | WeightsCheckpoint]:
    """Publish or reuse the incumbent's self-play and prepare the training window."""
    incumbent = open_actor(locations[lineage.incumbent_actor["payload_sha256"]])
    parent = open_model_checkpoint(locations[lineage.challenger_parent["payload_sha256"]])
    request = self_play_request(resolved, generation, lineage.incumbent_actor)
    path = generation_path / "self-play"
    source = _reopen_published(
        path, open_self_play_source, lambda item: _self_play_belongs(item, request)
    )
    if source is None:
        source = generate_self_play_source(
            request,
            incumbent,
            path,
            start_states=resolved.self_play_starts,
            catalog_path=settings.catalog_path,
            concurrent_games=settings.concurrent_games,
            parallel_workers=settings.parallel_workers,
        )
    cap_halt_share = resolved.definition["self_play"].get("cap_halt_share")
    if cap_halt_share is not None:
        counts = source.termination_counts
        capped = int(counts["max_game_plies"])
        games = capped + int(counts["target_score_equal_turns"])
        if capped / games > cap_halt_share:
            halt = {
                "generation": generation,
                "reason": "cap rate",
                "cap_halt_share": cap_halt_share,
                "termination_counts": counts,
                "self_play": source.artifact_ref,
            }
            replace_file(settings.base / "halt.json", canonical_json_bytes(halt))
            raise ValueError(f"self-play loop halted at generation {generation}: cap rate")
    _push_replay(history, source, resolved)
    cache = _prepare_window(resolved, history, settings)
    return cache, incumbent, parent


def _prepare_window(
    resolved: ResolvedLoop, history: list[SelfPlaySource], settings: _ExecutionSettings
) -> PreparedCache:
    preparation = resolved.definition["challenger_training"]["preparation"]
    return prepare_training_cache(
        [source.root for source in _training_sources(resolved, history)],
        preparation["split"],
        settings.base / "cache",
        feature_contract=preparation["feature_contract"],
        policy_target_contract=preparation["policy_target_contract"],
        reference_entropy=settings.reference_entropy,
        catalog_path=settings.catalog_path,
    )


def _train_challenger(
    generation_path: Path,
    resolved: ResolvedLoop,
    generation: int,
    history: list[SelfPlaySource],
    lineage: _Lineage,
    parent: LearnerCheckpoint | WeightsCheckpoint,
    cache: PreparedCache,
    settings: _ExecutionSettings,
) -> tuple[Mapping[str, Any], LearnerCheckpoint, PublishedActor]:
    run = resolve_training_run(
        {
            "contract": TRAINING_RUN_CONTRACT,
            "sources": [
                source.artifact_ref for source in _training_sources(resolved, history)
            ],
            **challenger_training_settings(resolved, generation),
            "initialization": {
                "kind": "warm_start",
                "checkpoint": lineage.challenger_parent,
            },
        }
    )
    checkpoint = _complete_training(
        generation_path,
        run,
        parent,
        cache,
        settings.checkpoint_interval,
        device_type=settings.device_type,
        data_workers=settings.data_workers,
        catalog_path=settings.catalog_path,
    )
    path = generation_path / "training/actor"
    model = _reopen_published(
        path,
        open_actor,
        lambda item: item.manifest["source_checkpoint"] == checkpoint.artifact_ref,
    )
    if model is None:
        model = export_checkpoint_actor(
            checkpoint, path, check_source=history[-1], catalog_path=settings.catalog_path)
    return run, checkpoint, model


_VALUE_MEANS = "value-means.json"


def _record_value_means(
    generation_path: Path,
    resolved: ResolvedLoop,
    history: list[SelfPlaySource],
    challenger: LearnerCheckpoint,
    cache: PreparedCache,
    settings: _ExecutionSettings,
) -> None:
    """Record the challenger's mean side-to-move value on the bank and the newest source.

    The bank is generation 0's self-play, fixed for the whole loop, so its series tracks
    the value head's drift across generations; the newest source is the one this
    generation's incumbent generated. Both use the eligible MAIN training rows.
    The bank's rows come from generation 0's own training cache, whose composition is
    known to prepare and which that generation already built.
    """
    path = generation_path / "training" / _VALUE_MEANS
    try:
        if json.loads(path.read_bytes())["checkpoint"] == challenger.artifact_ref:
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass  # Missing or partial evidence is recomputed.
    device = settings.device_type
    values = checkpoint_actor_values(challenger, device)

    def measure(source: SelfPlaySource, rows_of: PreparedCache, index: int) -> dict:
        rows = main_decision_rows(rows_of, index)
        value = mean_actor_value(values, rows_of, rows, device) if len(rows) else None
        return {"source": source.artifact_ref, "rows": int(len(rows)), "mean_value": value}

    newest = history[-1]
    newest_mean = measure(newest, cache, len(_training_sources(resolved, history)) - 1)
    bank_path = generation_directory(settings.base, 0) / "self-play"
    bank_mean = newest_mean
    if newest.root != bank_path:
        bank = open_self_play_source(bank_path)
        bank_mean = measure(bank, _prepare_window(resolved, [bank], settings),
                            len(_training_sources(resolved, [bank])) - 1)
    evidence = {
        "checkpoint": challenger.artifact_ref,
        "bank": bank_mean,
        "newest": newest_mean,
    }
    replace_file(path, canonical_json_bytes(evidence))


def _value_mean_scalars(generation_path: Path) -> dict[str, float]:
    """Projected value means; a generation recorded without them projects none."""
    try:
        evidence = json.loads((generation_path / "training" / _VALUE_MEANS).read_bytes())
    except FileNotFoundError:
        return {}
    return {
        f"challenger/mean_value_{name}": float(evidence[name]["mean_value"])
        for name in ("bank", "newest")
        if evidence[name]["mean_value"] is not None
    }


def _run_generation(
    resolved: ResolvedLoop,
    generation: int,
    lineage: _Lineage,
    settings: _ExecutionSettings,
    locations: dict[str, Path],
    history: list[SelfPlaySource],
    train_row_cache: dict[str, int],
    published: list[GenerationRecord],
) -> tuple[GenerationRecord, _Lineage]:
    loop = resolved.definition
    generation_path = generation_directory(settings.base, generation)
    generation_path.mkdir(parents=True, exist_ok=True)
    cache, incumbent_actor, parent = _prepare_generation_data(
        generation_path, resolved, generation, lineage, settings, locations, history
    )
    self_play = history[-1]
    run, checkpoint, challenger_actor = _train_challenger(
        generation_path, resolved, generation, history, lineage, parent, cache, settings
    )
    _record_value_means(generation_path, resolved, history, checkpoint, cache, settings)
    locations[checkpoint.artifact_ref["payload_sha256"]] = checkpoint.root
    locations[challenger_actor.artifact_ref["payload_sha256"]] = challenger_actor.root
    incumbent = {
        "actor": lineage.incumbent_actor,
        "checkpoint": lineage.incumbent_checkpoint,
    }
    trained = {
        "actor": challenger_actor.artifact_ref,
        "checkpoint": checkpoint.artifact_ref,
    }
    if loop["arena"]["mode"] == "monitor":
        arena, gate, decision = None, None, "advance"
        resulting, next_parent = trained, checkpoint.artifact_ref
    else:
        request = arena_request(resolved, generation)
        games = run_arena(
            challenger_actor,
            incumbent_actor,
            request,
            start_states=resolved.arena_starts,
            catalog_path=settings.catalog_path,
        )
        arena = record_arena(games, request)
        gate, decision = promotion_gate(
            games.pair_scores(),
            alpha=loop["arena"]["gate"]["alpha"],
        )
        resulting = trained if decision == "promote" else incumbent
        # A rejected challenger at or above parity keeps its sub-threshold gains.
        next_parent = (
            checkpoint.artifact_ref
            if decision == "promote" or gate["sample_mean"] >= 0.5
            else lineage.incumbent_checkpoint
        )
    record = publish_generation_record(
        {
            "artifact_contract": GENERATION_RECORD_CONTRACT,
            "loop": {
                "identity": resolved.identity,
                "generation_index": generation,
                "generation_root": str(generation_seeds(loop["loop_seed"], generation)[0]),
            },
            "incumbent": incumbent,
            "self_play": {
                "start_source": loop["self_play"]["start_source"],
                "artifact": self_play.artifact_ref,
                "termination_counts": self_play.termination_counts,
                "replay_window": [source.artifact_ref for source in history],
                "supervised_anchor": loop["supervised_anchor"],
                "prepared_cache_key": cache.cache_key,
            },
            "challenger": {
                "parent_checkpoint": lineage.challenger_parent,
                "training_identity": training_identity(run),
                "checkpoint": checkpoint.artifact_ref,
                "actor": challenger_actor.artifact_ref,
            },
            "arena": arena,
            "gate": gate,
            "decision": decision,
            "resulting_incumbent": resulting,
            "next_challenger_parent": next_parent,
        },
        generation_path / "record",
    )
    elo = generation_elo(_root_digest(resolved), [*published, record])
    project(
        settings.base / "logs/loop",
        lambda writer: _project_generation(
            writer, resolved, record, history, train_row_cache, elo
        ),
    )
    return record, _Lineage(resulting["actor"], resulting["checkpoint"], next_parent)


def _halt_on_regression(base: Path, identity: str) -> None:
    """Stop a monitored loop at a generation boundary once a regression is published."""
    for monitor in monitor_records(base, identity):
        if monitor.manifest["verdict"] == "regressed":
            reference = monitor.manifest["reference"]
            raise ValueError(
                f"loop monitor found a regression at generation {monitor.generation}; "
                f"the loop stops. Resolve a new loop from the monitor reference "
                f"(actor {reference['actor']['payload_sha256']}, checkpoint "
                f"{reference['checkpoint']['payload_sha256']}, reference generation "
                f"{monitor.manifest['reference_generation']})"
            )


def run_self_play_loop(
    request: Mapping[str, Any],
    artifact_locations: Mapping[str, str | Path],
    *,
    catalog_path: str | Path = STANDARD_CATALOG,
    device_type: str = "cpu",
    data_workers: int = 0,
) -> list[GenerationRecord]:
    """Resolve, preflight, execute, and resume to the requested generation target."""
    closed(request, {"loop", "execution"}, "self-play loop request")
    execution = request["execution"]
    closed(
        execution,
        {
            "run_root",
            "checkpoint_interval_steps",
            "self_play_concurrent_games",
            "self_play_parallel_workers",
        },
        "loop execution",
    )
    run_root = execution["run_root"]
    if not isinstance(run_root, (str, Path)) or not str(run_root):
        raise ValueError("loop run_root must be a nonempty locator")
    concurrent_games = json_uint(
        execution["self_play_concurrent_games"],
        16,
        "self_play_concurrent_games",
        positive=True,
    )
    parallel_workers = execution["self_play_parallel_workers"]
    if parallel_workers is not None:
        parallel_workers = json_uint(
            parallel_workers, 16, "self_play_parallel_workers", positive=True
        )
    interval = json_uint(
        execution["checkpoint_interval_steps"],
        64,
        "checkpoint_interval_steps",
        positive=True,
    )
    locations = {
        digest: Path(path).absolute() for digest, path in artifact_locations.items()
    }
    resolved = resolve_loop(request["loop"], locations)
    base = Path(run_root).absolute() / resolved.identity
    settings = _ExecutionSettings(
        base,
        catalog_path,
        device_type,
        data_workers,
        concurrent_games,
        parallel_workers,
        interval,
        policy_target_reference(
            resolved.definition["challenger_training"]["preparation"]["policy_target_contract"],
            locations,
            device_type=device_type,
        ),
    )
    base.mkdir(parents=True, exist_ok=True)
    halt_path = base / "halt.json"
    if halt_path.exists():
        halt = json.loads(halt_path.read_bytes())
        raise ValueError(
            f"self-play loop halted at generation {halt['generation']}: {halt['reason']}"
        )
    records, lineage, history = _resume_prefix(base, resolved, locations)
    train_row_cache: dict[str, int] = {}
    _rebuild_projection(resolved, records, settings, train_row_cache)
    monitored = resolved.definition["arena"]["mode"] == "monitor"
    for generation in range(len(records), resolved.generation_bound):
        if monitored:
            _halt_on_regression(base, resolved.identity)
        record, lineage = _run_generation(
            resolved,
            generation,
            lineage,
            settings,
            locations,
            history,
            train_row_cache,
            records,
        )
        records.append(record)
    return records


__all__ = ["run_self_play_loop"]
