"""Prepare one rolling EAT window from immutable initial-setup self-play chunks.

A window plan names the anchor ensemble that re-anchors searched rows, the lineages (`generator`,
`older` or `distill` role, chunk extents, hold-out chunks and optionally a `name`, default `-<k>` in
plan order: its hold-out is `hold<name>`, its training chunks `train<name>`), an optional `recipe`,
an optional `teachers` ensemble whose predictions are the targets of `distill` rows (default: the
anchors), an optional `subset` `{"fold": k, "folds": n}` that trains on the opening groups with id
`≡ k (mod n)`, and an optional `init` checkpoint whose weights the fit continues from. A `distill`
lineage's hold-out chunks are left out entirely: they are another window's hold-out, which
distillation must not touch. A lineage whose chunks are all hold-outs only scores; a window without
a `generator` lineage re-anchors old evidence. The fit monitors the first `generator` hold-out, else
the first hold-out.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from splendor_ai.artifacts.identity import canonical_json_sha256, sha256_file
from splendor_ai.artifacts.output import atomic_output, replace_json
from splendor_ai.artifacts.scalars import positive_int, sha256_digest, uint
from splendor_ai.preparation.evidence.build import build_store
from splendor_ai.preparation.evidence.labels import DEFAULT_FUTURE_HORIZONS, trajectory_value_targets
from splendor_ai.preparation.evidence.store import MANIFEST, STORAGE, EvidenceStore
from splendor_ai.preparation.evidence.trajectory import write_trajectory_targets
from splendor_ai.training.auxiliary import HEADS
from splendor_ai.training.checkpoint import load_eat_model
from splendor_ai.training.window.recipe import ROLES, Recipe, generation_fit_spec
from splendor_ai.training.window.scoring import ensure_member_predictions, write_teacher

_STORE_AUX_COLUMNS = {"future_value", "td_value"}

_REQUIRED = {"anchors", "lineages"}
_OPTIONAL = {"recipe", "teachers", "subset", "init"}
_LINEAGE = {"directory", "role", "lanes", "chunks", "hold_chunks"}


@dataclass(frozen=True)
class _Partition:
    chunks: list[Path]
    key: str
    role: str
    held_out: bool
    name: str
    store_override: Path | None = None


@dataclass(frozen=True)
class _Window:
    anchors: list[Path]
    teachers: list[Path]
    partitions: list[_Partition]
    recipe: Recipe
    subset: tuple[int, int] | None
    init: Path | None


def _path(parent: Path, location: str) -> Path:
    if not isinstance(location, str) or not location:
        raise ValueError("expected a nonempty path")
    return (parent / location).resolve()


def _subset(raw) -> tuple[int, int] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != {"fold", "folds"}:
        raise ValueError("subset is {fold, folds}")
    folds = positive_int(raw["folds"], "subset.folds")
    fold = uint(raw["fold"], 32, "subset.fold")
    if fold >= folds:
        raise ValueError("subset.fold must be below subset.folds")
    return fold, folds


def _inputs(plan: Path) -> _Window:
    window = json.loads(plan.read_bytes())
    if not isinstance(window, dict) or not _REQUIRED <= set(window) <= _REQUIRED | _OPTIONAL:
        raise ValueError("generation window fields do not match its contract")
    for field in ("anchors", "lineages"):
        if not isinstance(window[field], list) or not window[field]:
            raise ValueError(f"generation window needs a nonempty {field} list")
    anchors = [_path(plan.parent, path) for path in window["anchors"]]
    teachers = [_path(plan.parent, path) for path in window.get("teachers") or window["anchors"]]
    partitions = []
    roots = set()
    for index, item in enumerate(window["lineages"], 1):
        if not isinstance(item, dict) or not _LINEAGE <= set(item) <= _LINEAGE | {"name", "store"}:
            raise ValueError("lineage fields do not match its contract")
        root, role = _path(plan.parent, item["directory"]), item["role"]
        store_override = None if not item.get("store") else _path(plan.parent, item["store"])
        lanes, count = positive_int(item["lanes"], "lanes"), positive_int(item["chunks"], "chunks")
        hold = uint(item["hold_chunks"], 32, "hold_chunks")
        no_hold = role in ("distill", "reanalyse")
        if role not in ROLES or hold > count or (no_hold and hold == count) or (hold == 0 and not no_hold):
            raise ValueError("a generator or older lineage needs hold-out chunks, a distill or reanalyse lineage "
                             "training chunks")
        lineage = item.get("name", f"-{index}")
        if not isinstance(lineage, str) or not lineage or any(
                p.name in (f"hold{lineage}", f"train{lineage}") for p in partitions):
            raise ValueError("lineage names are distinct nonempty strings")
        for held_out, indices in ((False, range(hold, count)), (True, range(0 if no_hold else hold))):
            if not indices:
                continue
            # Both extractions need this exact concatenation; never glob an interrupted generation.
            chunks = sorted(root / f"chunk-{lane}-{index:03d}" for lane in range(lanes) for index in indices)
            digests = []
            for chunk in chunks:
                manifest = json.loads((chunk / "manifest.json").read_bytes())
                if manifest["start_source"]["kind"] != "initial_setup":
                    raise ValueError(f"{chunk}: generation recipe needs initial-setup self-play")
                opening = manifest["execution_root"]
                if opening in roots:
                    raise ValueError(f"{chunk}: repeated opening root {opening} in training window or hold-out")
                roots.add(opening)
                digests.append(manifest["payload_sha256"])
            override = None if held_out else store_override
            key_parts: list = [digests]
            if override is not None:
                key_parts.append(json.loads((override / MANIFEST).read_bytes()))
            key = canonical_json_sha256(digests if override is None else key_parts)
            partitions.append(_Partition(chunks, key, role, held_out, f"{'hold' if held_out else 'train'}{lineage}",
                                         override))
    if all(p.held_out for p in partitions):
        raise ValueError("window has no training chunk")
    init = None if window.get("init") is None else _path(plan.parent, window["init"])
    return _Window(anchors, teachers, partitions, Recipe.parse(window.get("recipe")), _subset(window.get("subset")),
                   init)


@lru_cache(maxsize=64)
def _cached_sha256(resolved: Path, mtime_ns: int, size: int) -> str:
    return sha256_file(resolved)


def _checkpoint_key(path: Path) -> str:
    if path.is_file():
        resolved = path.resolve()
        stat = resolved.stat()
        return _cached_sha256(resolved, stat.st_mtime_ns, stat.st_size)
    return sha256_digest(json.loads((path / "manifest.json").read_bytes())["payload_sha256"], "checkpoint")


def _write_subset(train: list[dict], subset: tuple[int, int], path: Path) -> None:
    """Window-order decisions whose opening group falls in the fold (both orientations together)."""
    fold, folds = subset
    parts, base = [], 0
    for item in train:
        group = np.asarray(EvidenceStore(item["store"]).group, np.int64)
        parts.append(np.flatnonzero(group % folds == fold) + base)
        base += len(group)
    rows = np.concatenate(parts)
    if not len(rows):
        raise ValueError("the subset selects no training decision")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.save(handle, rows)


def _prediction_dir(predictions: Path, store_key: str, member_key: str, precision: str = "float32") -> Path:
    pred_key = canonical_json_sha256(
        [store_key, member_key, *(() if precision == "float32" else (precision,))]
    )
    return predictions.resolve() / pred_key


def member_prediction_dir(predictions: Path, store_key: str, checkpoint: Path, precision: str = "float32") -> Path:
    """Directory of one `(store_key, checkpoint, precision)` prediction pair in the cache `predictions`."""
    return _prediction_dir(predictions, store_key, _checkpoint_key(checkpoint), precision)


class _WindowPartition(NamedTuple):
    """A plan partition: its published name, store directory, chunks and store key."""
    name: str
    store: Path
    chunks: list[Path]
    key: str


def window_partitions(plan: Path, stores: Path, *, held_out: bool, role: str | None = None
                      ) -> list[_WindowPartition]:
    """The plan's hold-outs or training partitions (of `role`), in plan order."""
    return [_WindowPartition(part.name, part.store_override or stores.resolve() / STORAGE / part.key, part.chunks,
                             part.key)
            for part in _inputs(plan).partitions if part.held_out == held_out and role in (None, part.role)]


def prepare_generation(plan: Path, stores: Path, targets: Path, output: Path, *, parameter_seed: int,
                       order_seed: int, workers: int, device: str, precision: str = "float32",
                       predictions: Path | None = None) -> Path:
    """Publishes the train-window spec last. `precision` `bf16` scores the anchors and teachers under
    bfloat16 autocast: targets differ from the float32 ones within that precision and are kept apart.
    `predictions`: the cache of per-checkpoint scores of each store (default: under `targets`); a
    host that restores another's cache re-mixes targets without scoring those checkpoints again."""
    window = _inputs(plan)
    ensembles = {"anchors": window.anchors, "teachers": window.teachers}
    members = {name: [_checkpoint_key(path) for path in paths] for name, paths in ensembles.items()}
    for name, keys in members.items():
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate checkpoint in the {name} ensemble")
    positive_int(workers, "workers")
    stores, targets, output = stores.resolve(), targets.resolve(), output.resolve()
    predictions = (targets / "pred-v1" if predictions is None else predictions).resolve()
    train, holdouts, monitor, training_jobs = [], [], [], []
    columns = sorted({col for head in window.recipe.auxiliary for col in HEADS[head]})
    store_aux_cols = [col for col in columns if col in _STORE_AUX_COLUMNS]
    parquet_aux_cols = [col for col in columns if col not in _STORE_AUX_COLUMNS]
    aux_td_lambda = window.recipe.mixes["generator"].td_lambda
    for part in window.partitions:
        store = part.store_override if part.store_override is not None else stores / STORAGE / part.key
        if part.held_out:
            holdouts.append({"name": part.name, "store": str(store)})
            if part.role == "generator" and not monitor:
                monitor.append(holdouts[-1])
        else:
            ensemble = "teachers" if part.role in ("distill", "reanalyse") else "anchors"
            key = canonical_json_sha256([part.key, members[ensemble], window.recipe.targets_key(part.role),
                                         *(() if precision == "float32" else (precision,))])
            teacher = targets / "hybrid-v2" / key
            aux_key_parts: list = [key, columns]
            if store_aux_cols:
                aux_key_parts.append(["td_lambda", aux_td_lambda, list(DEFAULT_FUTURE_HORIZONS)])
            auxiliary = targets / "auxv2" / canonical_json_sha256(aux_key_parts)
            train.append({"store": str(store), "policy": str(teacher / "policy.npy"),
                          "value": str(teacher / "value.npy"), "policy_weight": str(teacher / "policy_weight.npy"),
                          "value_weight": str(teacher / "value_weight.npy"), "auxiliary": str(auxiliary)})
            training_jobs.append((part, store, teacher, auxiliary, ensemble))
    monitor = monitor or holdouts[:1]

    subset_path = None if window.subset is None else output / "subset-{}-of-{}.npy".format(*window.subset)
    subset = None if subset_path is None else str(subset_path)
    spec = generation_fit_spec(name=output.name, train=train, monitor=monitor, score=holdouts, output=output,
                               parameter_seed=parameter_seed, order_seed=order_seed, recipe=window.recipe,
                               subset=subset, init=window.init)
    path = output / "spec.json"
    if path.exists() and json.loads(path.read_bytes()) != spec:
        raise ValueError(f"{path}: different fit in this output directory")
    # Before CUDA init: extraction may fork.
    for part in window.partitions:
        if part.store_override is not None:
            if not (part.store_override / MANIFEST).is_file():
                raise FileNotFoundError(f"{part.store_override}: lineage store override is missing")
            continue
        store_dir = stores / STORAGE / part.key
        if not (store_dir / MANIFEST).is_file():
            build_store(part.chunks, store_dir, workers)
    loaded_models: dict[str, object] = {}
    for part, location, teacher, auxiliary, ensemble in training_jobs:
        if teacher.is_dir() and auxiliary.is_dir():
            continue
        store = EvidenceStore(location)
        if not teacher.is_dir():
            pred_dirs = []
            for ckpt_path, member_key in zip(ensembles[ensemble], members[ensemble], strict=True):
                pred_dir = _prediction_dir(predictions, part.key, member_key, precision)
                if not ((pred_dir / "wdl.npy").is_file() and (pred_dir / "policy.npy").is_file()):
                    if member_key not in loaded_models:
                        loaded_models[member_key] = load_eat_model(ckpt_path).to(device)
                    ensure_member_predictions(
                        store, ckpt_path, pred_dir, device, precision=precision, model=loaded_models[member_key]
                    )
                pred_dirs.append(pred_dir)
            write_teacher(store, pred_dirs, *window.recipe.turn_mixes(part.role), teacher)
        if not auxiliary.is_dir():
            if not columns:
                auxiliary.mkdir(parents=True, exist_ok=True)
            else:
                extra: dict[str, np.ndarray] = {}
                if store_aux_cols:
                    td_val, fut_val = trajectory_value_targets(store, aux_td_lambda, DEFAULT_FUTURE_HORIZONS)
                    if "td_value" in store_aux_cols:
                        extra["td_value"] = td_val
                    if "future_value" in store_aux_cols:
                        extra["future_value"] = fut_val
                if parquet_aux_cols:
                    policy = np.load(teacher / "policy.npy", mmap_mode="r")
                    write_trajectory_targets(
                        store, part.chunks, auxiliary, policy, workers,
                        columns=set(parquet_aux_cols), extra=extra,
                    )
                else:
                    with atomic_output(auxiliary, "store auxiliary targets") as stage:
                        for col_name, arr in extra.items():
                            np.save(stage / f"{col_name}.npy", np.ascontiguousarray(arr))
    if subset_path is not None:
        _write_subset(train, window.subset, subset_path)
    replace_json(path, spec)
    return path
