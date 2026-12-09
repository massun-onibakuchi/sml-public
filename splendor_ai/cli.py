"""Experimenter command-line adapters for the public experiment operations."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

import yaml


class _AuthoredLoader(yaml.SafeLoader):
    """Accepts JSON/YAML-1.2 exponent floats."""


# YAML 1.1 would read `1e-12` as a string.
_AuthoredLoader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)[eE][-+]?[0-9]+\Z"),
    list("-+0123456789."),
)


def _mapping(path: str | Path, name: str) -> Mapping[str, Any]:
    source = Path(path)
    value = yaml.load(source.read_text(encoding="utf-8"), Loader=_AuthoredLoader)
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must contain one YAML mapping")
    return value


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not parsed > 0 or parsed == float("inf"):
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return parsed


def _artifact(artifact: Any) -> dict[str, Any]:
    return {
        "artifact_ref": dict(artifact.artifact_ref),
        "locator": str(Path(artifact.root).absolute()),
    }


def _json(value: Any) -> str:
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _check_json_output(path: str | Path, name: str) -> Path:
    destination = _new_output(path, name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.probe.", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    probe = temporary.with_name(f"{temporary.name}.link")
    try:
        os.link(temporary, probe)
    except OSError as error:
        raise OSError(
            f"{name} filesystem does not support atomic no-replace publication"
        ) from error
    finally:
        probe.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)
    return destination


def _publish_json(path: str | Path, value: Any) -> Path:
    destination = _check_json_output(path, "output")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(_json(value))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            raise FileExistsError(
                f"output destination already exists: {destination}"
            ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def _generate_supervised(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.sources.supervised import generate_supervised_source

    source = generate_supervised_source(
        _mapping(args.request, "supervised request"),
        args.output,
        start_states=args.start_states,
        catalog_path=args.catalog,
    )
    return _artifact(source)


def _generate_self_play(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.sources.self_play import generate_self_play_source

    source = generate_self_play_source(
        _mapping(args.request, "self-play request"),
        args.generator,
        args.output,
        start_states=args.start_states,
        catalog_path=args.catalog,
        concurrent_games=args.concurrent_games,
        parallel_workers=args.parallel_workers,
    )
    return _artifact(source)


def _sample_start_states(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.starts.sampling import sample_start_states

    sampled = sample_start_states(
        _mapping(args.request, "start-state sampling request"),
        args.output,
        start_states=args.start_states,
        catalog_path=args.catalog,
        parallel_workers=args.parallel_workers,
    )
    return {
        **_artifact(sampled.states),
        "provenance": str(sampled.provenance),
        "stratum_attempts": list(sampled.stratum_attempts),
        "stratum_emitted": list(sampled.stratum_emitted),
    }


def _prepare_cache(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.eat.layout import EAT_INPUT_CONTRACT
    from splendor_ai.nnue.config import resolve_nnue_features
    from splendor_ai.preparation.cache import prepare_training_cache
    from splendor_ai.sources.envelope import POLICY_TARGET_CONTRACT
    from splendor_ai.bindings import NNUE_CHOICE_ROW_CONTRACT

    features = (
        EAT_INPUT_CONTRACT if args.nnue_seat_offsets is None
        else resolve_nnue_features(
            {"contract": NNUE_CHOICE_ROW_CONTRACT, "seat_offsets": args.nnue_seat_offsets})
    )
    cache = prepare_training_cache(
        args.source,
        _mapping(args.split, "split recipe"),
        args.cache_root,
        sampling=_mapping(args.sampling, "sampling recipe") if args.sampling else None,
        policy_target_contract=args.policy_target_contract or POLICY_TARGET_CONTRACT,
        feature_contract=features,
        catalog_path=args.catalog,
    )
    return {"cache_key": cache.cache_key, "locator": str(cache.root)}


def _prepare_run_cache(args: argparse.Namespace, preparation: Mapping[str, Any]):
    from splendor_ai.preparation.cache import prepare_training_cache
    from splendor_ai.training.reference_entropy import policy_target_reference

    return prepare_training_cache(
        args.source,
        preparation["split"],
        args.cache_root,
        sampling=preparation["sampling"],
        policy_target_contract=preparation["policy_target_contract"],
        reference_entropy=policy_target_reference(
            preparation["policy_target_contract"],
            _locations(args.locate),
            device_type=args.device_type,
        ),
        feature_contract=preparation["feature_contract"],
        catalog_path=args.catalog,
    )


def _train(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.training.checkpoint import open_learner_checkpoint
    from splendor_ai.training.contracts import resolve_training_run
    from splendor_ai.training.fit import (
        resume_training,
        train_fresh,
        train_warm_start,
    )

    latest_output = _new_output(args.latest_output, "latest checkpoint")
    selected_output = _new_output(args.selected_output, "selected checkpoint")
    if latest_output == selected_output:
        raise ValueError("latest and selected checkpoint outputs must be distinct")
    run = resolve_training_run(_mapping(args.run, "training run"))
    cache = _prepare_run_cache(args, run["preparation"])
    common = {
        "cache": cache,
        "checkpoint_root": args.checkpoint_root,
        "log_root": args.log_root,
        "checkpoint_interval": args.checkpoint_interval,
        "device_type": args.device_type,
        "data_workers": args.data_workers,
        "latest_checkpoint_path": latest_output,
        "selected_checkpoint_path": selected_output,
        "catalog_path": args.catalog,
    }
    if args.resume_from is not None:
        checkpoint = resume_training(run, args.resume_from, **common)
    elif args.warm_start is not None:
        checkpoint = train_warm_start(run, args.warm_start, **common)
    else:
        checkpoint = train_fresh(run, **common)
    latest = open_learner_checkpoint(latest_output)
    return {
        "cache_key": cache.cache_key,
        "latest_checkpoint": _artifact(latest),
        "selected_checkpoint": _artifact(checkpoint),
    }


def _evaluate_test(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.training.checkpoint import open_learner_checkpoint
    from splendor_ai.training.evaluation import evaluate_checkpoint

    checkpoint = open_learner_checkpoint(args.checkpoint)
    cache = _prepare_run_cache(args, checkpoint.manifest["resolved_run"]["preparation"])
    metrics = evaluate_checkpoint(
        checkpoint,
        cache,
        args.log_root,
        split="test",
        device_type=args.device_type,
        data_workers=args.data_workers,
        catalog_path=args.catalog,
    )
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise ValueError(f"test metric is not finite: {name}")
    return {"cache_key": cache.cache_key, "metrics": metrics}


def _dump_row_metrics(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.preparation.cache import open_prepared_cache
    from splendor_ai.training.checkpoint import open_learner_checkpoint
    from splendor_ai.training.row_metrics import dump_checkpoint_row_metrics

    checkpoint = open_learner_checkpoint(args.checkpoint)
    cache = open_prepared_cache(args.cache)
    destination = dump_checkpoint_row_metrics(
        checkpoint,
        cache,
        args.output,
        split=args.split,
        device_type=args.device_type,
        data_workers=args.data_workers,
    )
    return {"cache_key": cache.cache_key, "locator": str(destination)}


def _prepare_generation(args: argparse.Namespace) -> dict[str, str]:
    from splendor_ai.training.window.generation import prepare_generation

    path = prepare_generation(args.window, args.stores, args.targets, args.output,
                              parameter_seed=args.parameter_seed, order_seed=args.order_seed,
                              workers=args.workers, device=args.device, precision=args.precision,
                              predictions=args.predictions)
    return {"spec": str(path)}


def _reference_evidence(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.actors.published import open_actor
    from splendor_ai.policies.deployed import board_search
    from splendor_ai.policies.search import resolve_search
    from splendor_ai.preparation.evidence.reference import sample_rows, search_reference
    from splendor_ai.preparation.evidence.store import EvidenceStore

    store = EvidenceStore(args.store)
    rows = sample_rows(store, args.rows, args.seed, contested=args.contested)
    search = resolve_search({**board_search(args.simulations), "reuse_tree": False})
    actor = open_actor(args.actor)
    found = search_reference(store, sorted(args.sources), rows, actor.native, actor.artifact_ref, search,
                             args.output, execution_root=args.seed, sessions=args.sessions)
    return {"store": str(args.output), "decisions": len(found)}


def _reanalyse_evidence(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    from splendor_ai.actors.published import open_actor
    from splendor_ai.policies.deployed import board_search
    from splendor_ai.policies.search import resolve_search
    from splendor_ai.preparation.evidence.reanalyse import reanalyse_store
    from splendor_ai.preparation.evidence.store import EvidenceStore

    store = EvidenceStore(args.store)
    actor = open_actor(args.actor)
    search = resolve_search({**board_search(args.simulations, 0), "reuse_tree": False, "proof": None})
    out = reanalyse_store(
        store, sorted(args.sources), actor.native, actor.artifact_ref, search, args.output,
        execution_root=args.seed, max_rows=args.max_rows, seed=args.seed,
        concurrent=args.concurrent, sessions=args.sessions,
    )
    return {"store": str(args.output), "decisions": len(out), "reanalysed": int(np.asarray(out.full).sum())}


def _export_onnx(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.training.checkpoint import export_onnx_model

    return _artifact(export_onnx_model(args.checkpoint, args.output, row_layout=args.row_layout))


def _export_nnue(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.training.checkpoint import export_nnue_checkpoint

    return _artifact(export_nnue_checkpoint(
        args.checkpoint, args.output, check_source=args.check_source,
        catalog_path=args.catalog,
    ))


def _evaluate_arena(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.arena.play import run_evaluation_arena

    destination = _check_json_output(args.output, "evaluation arena evidence")
    evidence = run_evaluation_arena(
        _mapping(args.request, "evaluation arena request"),
        model_locations=_locations(args.locate),
        start_states=args.start_states,
        catalog_path=args.catalog,
        concurrent_games=args.concurrent_games,
        parallel_workers=args.parallel_workers,
        leaf_batch=args.leaf_batch,
    )
    destination = _publish_json(destination, evidence)
    return {"evidence": evidence, "locator": str(destination)}


def _tune_search(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.arena.tuning import tune_search

    return tune_search(
        _mapping(args.request, "search tuning request"),
        args.output,
        model_locations=_locations(args.locate),
        catalog_path=args.catalog,
        concurrent_games=args.concurrent_games,
        parallel_workers=args.parallel_workers,
        leaf_batch=args.leaf_batch,
    )


def _evaluate_timed_arena(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.arena.play import run_timed_arena

    destination = _check_json_output(args.output, "timed arena evidence")
    evidence = run_timed_arena(
        _mapping(args.request, "timed arena request"),
        model_locations=_locations(args.locate),
        start_states=args.start_states,
        catalog_path=args.catalog,
        concurrent_games=args.concurrent_games,
        parallel_workers=args.parallel_workers,
        leaf_batch=args.leaf_batch,
    )
    destination = _publish_json(destination, evidence)
    return {"evidence": evidence, "locator": str(destination)}


def _locations(values: Sequence[str]) -> dict[str, Path]:
    from splendor_ai.artifacts.scalars import sha256_digest

    locations: dict[str, Path] = {}
    for value in values:
        digest, separator, path = value.partition("=")
        if not separator or not path:
            raise ValueError("--locate must be SHA256=PATH")
        sha256_digest(digest, "--locate SHA256")
        if digest in locations:
            raise ValueError(f"duplicate artifact locator: {digest}")
        locations[digest] = Path(path)
    return locations


def _new_output(path: str | Path, name: str) -> Path:
    authored = Path(path).absolute()
    if authored.is_symlink():
        raise FileExistsError(f"{name} destination already exists: {authored}")
    destination = authored.resolve()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"{name} destination already exists: {destination}")
    return destination


def _loop(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.loop.controller import run_self_play_loop

    request = {
        "loop": _mapping(args.request, "self-play loop definition"),
        "execution": {
            "run_root": args.run_root,
            "checkpoint_interval_steps": args.checkpoint_interval,
            "self_play_concurrent_games": args.concurrent_games,
            "self_play_parallel_workers": args.parallel_workers,
        },
    }
    records = run_self_play_loop(
        request,
        _locations(args.locate),
        catalog_path=args.catalog,
        device_type=args.device_type,
        data_workers=args.data_workers,
    )
    return {"records": [_artifact(record) for record in records]}


def _loop_monitor(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.loop.monitor import run_loop_monitor

    records = run_loop_monitor(
        _mapping(args.request, "self-play loop definition"),
        args.run_root,
        _locations(args.locate),
        catalog_path=args.catalog,
        concurrent_games=args.concurrent_games,
        parallel_workers=args.parallel_workers,
        poll_seconds=args.follow,
    )
    return {
        "monitor_records": [
            {**_artifact(record), "verdict": record.manifest["verdict"]}
            for record in records
        ]
    }


def _ppo(args: argparse.Namespace) -> dict[str, Any]:
    from splendor_ai.ppo.run import run_ppo

    return run_ppo(
        _mapping(args.request, "PPO run definition"),
        _locations(args.locate),
        run_root=args.run_root,
        catalog_path=args.catalog,
        device_type=args.device_type,
        concurrent_games=args.concurrent_games,
        parallel_workers=args.parallel_workers,
        stop_after=args.stop_after,
    )


def _catalog(parser: argparse.ArgumentParser) -> None:
    from splendor_ai.bindings import STANDARD_CATALOG

    parser.add_argument(
        "--catalog",
        default=str(STANDARD_CATALOG),
        help="sml-standard-catalog-v1 locator (default: the package's standard catalog)",
    )


def _runtime(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device-type", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--data-workers", type=_nonnegative_int, default=0)


def _parallelism(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--concurrent-games",
        type=_positive_int,
        help="games each worker advances in lockstep (default: chosen for the device)",
    )
    parser.add_argument(
        "--parallel-workers",
        type=_positive_int,
        help="native workers (default: physical cores, capped at 4 for CUDA inference)",
    )


def _parser() -> argparse.ArgumentParser:
    from splendor_ai.bindings.execution import DEFAULT_PARALLEL_WORKERS
    from splendor_ai.sources.self_play import DEFAULT_CONCURRENT_GAMES
    from splendor_ai.preparation.split import SPLIT_NAMES
    from splendor_ai.training.window.cli import register as register_evidence_commands

    parser = argparse.ArgumentParser(
        prog="sml", description="Run SML policy-value experiments"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    register_evidence_commands(commands)

    generation = commands.add_parser("prepare-generation", help="prepare a rolling EAT window and its train-window spec")
    generation.add_argument("window", type=Path, help="teacher checkpoints and chunk extents of the lineages (JSON)")
    generation.add_argument("--stores", type=Path, required=True, help="host-local compact evidence cache")
    generation.add_argument("--targets", type=Path, required=True, help="reusable hybrid and trajectory targets")
    generation.add_argument("--output", type=Path, required=True, help="fit directory; its basename names the checkpoint")
    generation.add_argument("--parameter-seed", type=_nonnegative_int, default=101)
    generation.add_argument("--order-seed", type=_nonnegative_int, default=201)
    generation.add_argument("--workers", type=_positive_int, default=8)
    generation.add_argument("--device", default="cuda")
    generation.add_argument("--precision", choices=("float32", "bf16"), default="float32",
                            help="of anchor and teacher scoring; bf16 targets differ within that precision")
    generation.add_argument("--predictions", type=Path,
                            help="cache of per-checkpoint scores per store (default: TARGETS/pred-v1); "
                                 "publish it to spare other hosts the scoring")
    generation.set_defaults(handler=_prepare_generation)

    reference = commands.add_parser(
        "reference-evidence", help="search a reference over a store's decisions without concealed reserves")
    reference.add_argument("--store", type=Path, required=True)
    reference.add_argument("--sources", type=Path, nargs="+", required=True, help="the store's chunks")
    reference.add_argument("--actor", type=Path, required=True)
    reference.add_argument("--output", type=Path, required=True)
    reference.add_argument("--rows", type=int, required=True)
    reference.add_argument("--seed", type=int, required=True, help="row sample and execution root")
    reference.add_argument("--simulations", type=int, default=2048)
    reference.add_argument("--contested", type=float, default=1.0,
                           help="keep decisions whose unsearched value lies within this of zero")
    reference.add_argument("--sessions", type=int, default=1, help="evaluator sessions searching at once")
    reference.set_defaults(handler=_reference_evidence)

    reanalyse = commands.add_parser(
        "reanalyse-evidence", help="re-search open states of an evidence store with a stronger actor")
    reanalyse.add_argument("--store", type=Path, required=True)
    reanalyse.add_argument("--sources", type=Path, nargs="+", required=True, help="the store's chunks")
    reanalyse.add_argument("--actor", type=Path, required=True)
    reanalyse.add_argument("--output", type=Path, required=True)
    reanalyse.add_argument("--simulations", type=int, default=64)
    reanalyse.add_argument("--max-rows", type=int, help="subsample at most this many open MAIN rows")
    reanalyse.add_argument("--seed", type=int, default=0)
    reanalyse.add_argument("--concurrent", type=int, default=256)
    reanalyse.add_argument("--sessions", type=int, default=1)
    reanalyse.set_defaults(handler=_reanalyse_evidence)

    supervised = commands.add_parser(
        "generate-supervised", help="generate supervised PV source data"
    )
    supervised.add_argument("--request", required=True)
    supervised.add_argument("--output", required=True)
    supervised.add_argument("--start-states")
    _catalog(supervised)
    supervised.set_defaults(handler=_generate_supervised)

    self_play = commands.add_parser(
        "generate-self-play", help="generate search self-play PV source data"
    )
    self_play.add_argument("--request", required=True)
    self_play.add_argument(
        "--generator", required=True, help="the generator actor's published directory"
    )
    self_play.add_argument("--output", required=True)
    self_play.add_argument("--start-states")
    _parallelism(self_play)
    self_play.set_defaults(
        concurrent_games=DEFAULT_CONCURRENT_GAMES, parallel_workers=None
    )
    _catalog(self_play)
    self_play.set_defaults(handler=_generate_self_play)

    sampling = commands.add_parser(
        "sample-start-states",
        help="sample reachable start states from model-free rollouts",
    )
    sampling.add_argument("--request", required=True)
    sampling.add_argument("--output", required=True)
    sampling.add_argument("--start-states")
    sampling.add_argument(
        "--parallel-workers", type=_positive_int, default=DEFAULT_PARALLEL_WORKERS
    )
    _catalog(sampling)
    sampling.set_defaults(handler=_sample_start_states)

    prepare = commands.add_parser(
        "prepare-cache", help="build or reuse a prepared training cache"
    )
    prepare.add_argument("--source", action="append", required=True)
    prepare.add_argument("--split", required=True)
    prepare.add_argument("--sampling")
    prepare.add_argument(
        "--policy-target-contract",
        help="training policy target: sml-candidate-policy-target-v1 (stored, default) "
        "or sml-noise-cleaned-policy-target-v1",
    )
    prepare.add_argument("--cache-root", required=True)
    prepare.add_argument(
        "--nnue-seat-offsets", type=_positive_int,
        help="hold the NNUE rows of a layout of this many seat offsets instead of EAT features",
    )
    _catalog(prepare)
    prepare.set_defaults(handler=_prepare_cache)

    train = commands.add_parser("train", help="train fresh, warm-start, or resume")
    train.add_argument("--run", required=True)
    train.add_argument("--source", action="append", required=True)
    train.add_argument("--cache-root", required=True)
    train.add_argument("--checkpoint-root", required=True)
    train.add_argument("--log-root", required=True)
    train.add_argument("--checkpoint-interval", type=_positive_int, required=True)
    mode = train.add_mutually_exclusive_group()
    mode.add_argument("--warm-start")
    mode.add_argument("--resume-from")
    train.add_argument("--latest-output", required=True)
    train.add_argument("--selected-output", required=True)
    train.add_argument(
        "--locate", action="append", default=[], metavar="SHA256=PATH",
        help="a softened policy target's reference checkpoint",
    )
    _catalog(train)
    _runtime(train)
    train.set_defaults(handler=_train)

    evaluate = commands.add_parser(
        "evaluate-test", help="evaluate a selected checkpoint on the test split"
    )
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--source", action="append", required=True)
    evaluate.add_argument("--cache-root", required=True)
    evaluate.add_argument("--log-root", required=True)
    evaluate.add_argument(
        "--locate", action="append", default=[], metavar="SHA256=PATH",
        help="a softened policy target's reference checkpoint",
    )
    _catalog(evaluate)
    _runtime(evaluate)
    evaluate.set_defaults(handler=_evaluate_test)

    row_metrics = commands.add_parser(
        "dump-row-metrics",
        help="dump per-row checkpoint metrics for offline group aggregation",
    )
    row_metrics.add_argument("--checkpoint", required=True)
    row_metrics.add_argument("--cache", required=True)
    row_metrics.add_argument("--output", required=True)
    row_metrics.add_argument("--split", required=True, choices=SPLIT_NAMES)
    _runtime(row_metrics)
    row_metrics.set_defaults(handler=_dump_row_metrics)

    export = commands.add_parser(
        "export-onnx", help="export an EAT checkpoint as an ONNX actor"
    )
    export.add_argument("--checkpoint", required=True)
    export.add_argument("--output", required=True)
    export.add_argument(
        "--row-layout", choices=("packed", "dense"), default="packed",
        help="dense avoids mask-dependent row shapes for candidate-pool inference",
    )
    export.set_defaults(handler=_export_onnx)

    export_nnue = commands.add_parser(
        "export-nnue", help="export an NNUE learner checkpoint as an integer actor"
    )
    export_nnue.add_argument("--checkpoint", required=True)
    export_nnue.add_argument("--output", required=True)
    export_nnue.add_argument(
        "--check-source", required=True,
        help="a PV source whose decisions measure the integer networks' rounding",
    )
    _catalog(export_nnue)
    export_nnue.set_defaults(handler=_export_nnue)

    evaluation_arena = commands.add_parser(
        "evaluate-arena", help="run a paired policy evaluation arena"
    )
    evaluation_arena.add_argument("--request", required=True)
    evaluation_arena.add_argument(
        "--locate", action="append", default=[], metavar="SHA256=PATH"
    )
    evaluation_arena.add_argument("--output", required=True)
    evaluation_arena.add_argument("--start-states")
    _parallelism(evaluation_arena)
    evaluation_arena.add_argument(
        "--leaf-batch",
        type=_positive_int,
        default=1,
        help="simulations each searched player descends per evaluator call; above 1 "
        "changes the search (virtual visits) and is recorded in the evidence; 8 shortens "
        "GPU arenas (docs/remote-compute.md, arena leaf batch)",
    )
    _catalog(evaluation_arena)
    evaluation_arena.set_defaults(handler=_evaluate_arena)

    tuning = commands.add_parser(
        "tune-search", help="tune PUCT with Optuna TPE and confirm on held-out setups"
    )
    tuning.add_argument("--request", required=True)
    tuning.add_argument("--locate", action="append", default=[], metavar="SHA256=PATH")
    tuning.add_argument("--output", required=True, help="study directory; rerun to resume")
    tuning.add_argument("--leaf-batch", type=_positive_int, default=1)
    _parallelism(tuning)
    _catalog(tuning)
    tuning.set_defaults(handler=_tune_search)

    timed_arena = commands.add_parser(
        "evaluate-timed-arena",
        help="run a paired evaluation arena on the clock: equal time, not equal simulations",
    )
    timed_arena.add_argument("--request", required=True)
    timed_arena.add_argument("--locate", action="append", default=[], metavar="SHA256=PATH")
    timed_arena.add_argument("--output", required=True)
    timed_arena.add_argument("--start-states")
    timed_arena.add_argument(
        "--concurrent-games",
        type=_positive_int,
        help="games each worker advances in lockstep on simulated time (default: the "
        "evaluation arena's); the host's time allows one",
    )
    timed_arena.add_argument(
        "--parallel-workers",
        type=_positive_int,
        help="workers; on the host's time each plays one game at a time and they share "
        "it, which the evidence records (default 1)",
    )
    timed_arena.add_argument(
        "--leaf-batch",
        type=_positive_int,
        default=1,
        help="simulations each searched player descends per evaluator call; on a GPU a "
        "larger batch buys more simulations per second at some strength per simulation",
    )
    _catalog(timed_arena)
    timed_arena.set_defaults(handler=_evaluate_timed_arena)

    loop = commands.add_parser("loop", help="run or resume the bounded self-play loop")
    loop.add_argument("--request", required=True)
    loop.add_argument("--run-root", required=True)
    loop.add_argument("--checkpoint-interval", type=_positive_int, required=True)
    loop.add_argument("--concurrent-games", type=_positive_int, required=True)
    loop.add_argument(
        "--parallel-workers",
        type=_positive_int,
        help="self-play workers (default: physical cores, capped at 4 for CUDA inference)",
    )
    loop.add_argument("--locate", action="append", required=True, metavar="SHA256=PATH")
    _catalog(loop)
    _runtime(loop)
    loop.set_defaults(handler=_loop)

    monitor = commands.add_parser(
        "loop-monitor",
        help="arena-evaluate published generations of a monitor-mode loop",
    )
    monitor.add_argument("--request", required=True)
    monitor.add_argument("--run-root", required=True)
    monitor.add_argument("--locate", action="append", required=True, metavar="SHA256=PATH")
    monitor.add_argument(
        "--follow",
        type=_positive_float,
        metavar="SECONDS",
        help="keep polling for new generations every SECONDS until the loop's final "
        "generation is evaluated or a regression is published",
    )
    _parallelism(monitor)
    _catalog(monitor)
    monitor.set_defaults(handler=_loop_monitor)

    ppo = commands.add_parser("ppo", help="run or resume a self-play PPO run")
    ppo.add_argument("--request", required=True)
    ppo.add_argument("--run-root", required=True)
    ppo.add_argument("--locate", action="append", default=[], metavar="SHA256=PATH")
    ppo.add_argument(
        "--stop-after",
        type=_positive_int,
        metavar="ITERATIONS",
        help="stop once this many iterations are committed (execution only; "
        "the run continues from there when invoked again)",
    )
    ppo.add_argument("--device-type", choices=("cpu", "cuda", "mps"), default="cpu")
    _parallelism(ppo)
    _catalog(ppo)
    ppo.set_defaults(handler=_ppo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            result = args.handler(args)
        print(_json(result))
    except (ImportError, KeyError, OSError, ValueError, yaml.YAMLError) as error:
        parser.exit(1, f"sml: error: {error}\n")
    return 0


__all__ = ["main"]


if __name__ == "__main__":
    raise SystemExit(main())
