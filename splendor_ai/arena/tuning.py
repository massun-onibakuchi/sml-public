"""Bounded Optuna TPE studies over native, setup-paired PUCT arenas."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from splendor_ai.actors.published import located_actor
from splendor_ai.bindings import ARENA_WORK_FIELDS, PUCT_CONTRACT, SEARCH_POLICY_CONTRACT
from splendor_ai.bindings.onnx_runtime import execution_info
from splendor_ai.arena.play import resolve_execution, play_initial_setups
from splendor_ai.arena.statistics import PARITY_SCORE, paired_t_interval
from splendor_ai.artifacts.output import atomic_output, replace_json
from splendor_ai.artifacts.kinds import ACTOR_KINDS
from splendor_ai.policies.search import require_deterministic_puct, resolve_search
from splendor_ai.artifacts.scalars import artifact_ref, closed, finite, json_uint, uint

_CONTRACT = "sml-search-tuning-v1"
_LOG_PARAMETERS = {"c_puct", "prior_temperature"}
_PARAMETERS = _LOG_PARAMETERS | {"fpu_reduction"}


def _resolve(raw: Mapping[str, Any]) -> dict[str, Any]:
    closed(raw, {
        "contract", "models", "baseline", "space", "initial_points", "trials",
        "startup_trials", "sampler_seed", "tuning_root", "confirmation_root",
        "tuning_pairs", "confirmation_pairs", "max_game_plies",
    }, "search tuning request")
    if raw["contract"] != _CONTRACT:
        raise ValueError("unsupported search tuning contract")
    baseline = resolve_search(raw["baseline"])
    if baseline["contract"] != PUCT_CONTRACT:
        raise ValueError("search tuning requires PUCT")
    require_deterministic_puct(baseline)
    if not isinstance(raw["models"], list) or not raw["models"]:
        raise ValueError("search tuning needs at least one model")
    models = [artifact_ref(model, ACTOR_KINDS, "tuning model") for model in raw["models"]]
    if len({model["payload_sha256"] for model in models}) != len(models):
        raise ValueError("tuning models must be unique")
    if (not isinstance(raw["space"], Mapping) or not raw["space"]
            or not set(raw["space"]) <= _PARAMETERS):
        raise ValueError("tuning space fields must select c_puct, fpu_reduction, or prior_temperature")
    parameters = sorted(raw["space"])
    space = {}
    for name in parameters:
        fields = {"low", "high"} | ({"step"} if name == "fpu_reduction" else set())
        bounds = closed(raw["space"][name], fields, f"{name} bounds")
        low, high = (
            finite(bounds[key], f"{name}.{key}", positive=name in _LOG_PARAMETERS)
            for key in ("low", "high")
        )
        if not low < high:
            raise ValueError(f"{name} needs low < high")
        # Native validator owns parameter semantics (negative FPU allowed).
        for value in (low, high):
            resolve_search({**baseline, name: value})
        space[name] = {"low": low, "high": high}
        if "step" in bounds:
            step = finite(bounds["step"], "fpu_reduction.step", positive=True)
            if not math.isclose((high - low) / step, round((high - low) / step)):
                raise ValueError("FPU range must be divisible by step")
            space[name]["step"] = step
    points = raw["initial_points"]
    if not isinstance(points, list):
        raise ValueError("initial_points must be a list")
    initial = [{name: baseline[name] for name in parameters}]
    for point in points:
        closed(point, set(parameters), "initial point")
        initial.append({name: finite(point[name], name) for name in parameters})
    for point in initial:
        for name, value in point.items():
            bounds = space[name]
            if not bounds["low"] <= value <= bounds["high"]:
                raise ValueError(f"initial {name} is outside the tuning space")
            if "step" in bounds:
                steps = (value - bounds["low"]) / bounds["step"]
                if not math.isclose(steps, round(steps), abs_tol=1e-10):
                    raise ValueError("initial FPU is not on the step grid")
        resolve_search({**baseline, **point})
    resolved = {"contract": _CONTRACT, "models": models, "baseline": baseline,
                "space": space, "initial_points": initial[1:]}
    for name in ("trials", "startup_trials", "tuning_pairs", "confirmation_pairs", "max_game_plies"):
        resolved[name] = uint(raw[name], 32, name, positive=True)
    if min(resolved["tuning_pairs"], resolved["confirmation_pairs"]) < 2:
        raise ValueError("tuning and confirmation each need at least two pairs")
    if not len(initial) <= resolved["startup_trials"] < resolved["trials"]:
        raise ValueError("need initial points <= startup_trials < trials (including baseline)")
    resolved["sampler_seed"] = uint(raw["sampler_seed"], 32, "sampler_seed")
    for name in ("tuning_root", "confirmation_root"):
        resolved[name] = json_uint(raw[name], 64, name)
    if resolved["tuning_root"] == resolved["confirmation_root"]:
        raise ValueError("tuning and confirmation roots must differ")
    return resolved


def _statistics(scores: np.ndarray) -> dict[str, Any]:
    """One observation per setup, actors averaged first."""
    pooled = scores.mean(axis=0)
    interval = paired_t_interval(pooled, alpha=0.025, minimum_pairs=2)
    return {
        "sample_mean": interval["sample_mean"],
        "sample_sd": interval["sample_sd"],
        "standard_error": interval["standard_error"],
        "setup_count": len(pooled),
        "actor_scores": scores.mean(axis=1).tolist(),
        "confidence_level": 0.95,
        "lower_bound": max(0.0, interval["lower_bound"]),
        "upper_bound": min(1.0, interval["upper_bound"]),
    }


def _cell(
    path: Path, candidate: Mapping[str, Any], baseline: Mapping[str, Any], model: Any,
    *, models: Mapping[str, Any], root: int, pairs: int, max_game_plies: int,
    catalog_path: str | Path, workers: int, concurrent: int, leaf_batch: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not path.exists():
        player = {"contract": SEARCH_POLICY_CONTRACT, "model": model.artifact_ref}
        started = time.monotonic()
        games = play_initial_setups(
            {**player, "search": candidate}, {**player, "search": baseline}, models,
            root=root, pairs=pairs, max_game_plies=max_game_plies, catalog_path=catalog_path,
            workers=workers, concurrent=concurrent, leaf_batch=leaf_batch,
        )
        summary = json.loads(json.dumps({
            "candidate": candidate, "baseline": baseline, "model": model.artifact_ref,
            "root": str(root), "pairs": pairs, "wall_seconds": time.monotonic() - started,
            "aggregate": games.aggregate(), **games.work_summary(),
            "work_by_player": games.work.sum(axis=(0, 1)).tolist(),
            "work_fields": list(ARENA_WORK_FIELDS),
        }, allow_nan=False))
        with atomic_output(path, "tuning cell") as temporary:
            scores = games.write_archive(temporary / "games.npz")
            replace_json(temporary / "summary.json", summary, sort_keys=True)
        return scores, games.start_coordinate, summary
    summary = json.loads((path / "summary.json").read_text())
    expected = {"candidate": candidate, "baseline": baseline, "model": model.artifact_ref,
                "root": str(root), "pairs": pairs}
    if any(summary.get(key) != value for key, value in expected.items()):
        raise ValueError(f"cached tuning cell does not match its matchup: {path}")
    with np.load(path / "games.npz", allow_pickle=False) as arrays:
        return arrays["pair_scores"], arrays["start_coordinate"], summary


def tune_search(
    request: Mapping[str, Any], output: str | Path, *,
    model_locations: Mapping[str, str | Path], catalog_path: str | Path,
    concurrent_games: int | None = None, parallel_workers: int | None = None,
    leaf_batch: int = 1,
) -> dict[str, Any]:
    """Run/resume one serial TPE study of candidates against each actor's frozen baseline.
    Confirmation never feeds the sampler; a study directory has one writer and protocol."""
    import optuna
    from optuna.distributions import FloatDistribution
    from optuna.trial import TrialState

    resolved = _resolve(request)
    leaf_batch = uint(leaf_batch, 32, "leaf_batch", positive=True)
    models = {}
    for ref in resolved["models"]:
        digest = ref["payload_sha256"]
        if digest not in model_locations:
            raise ValueError(f"missing tuning model locator: {digest}")
        models[digest] = located_actor(ref, model_locations[digest], "tuning model")
    # ONNX execution binds an ONNX study; integer actors need none.
    info = (
        execution_info() if any(model.uses_onnx_runtime for model in models.values()) else None
    )
    concurrent, workers = resolve_execution(models.values(), concurrent_games, parallel_workers)
    protocol = {
        "request": resolved,
        "execution": {"parallel_workers": workers, "concurrent_games": concurrent,
                      "leaf_batch": leaf_batch, "onnx": info,
                      "optuna_version": optuna.__version__, "numpy_version": np.__version__},
    }
    # Normalize tuples to JSON arrays.
    protocol = json.loads(json.dumps(protocol, allow_nan=False))
    destination = Path(output).absolute()
    protocol_path = destination / "protocol.json"
    if destination.exists():
        if not protocol_path.is_file() or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("study directory does not match the requested protocol/execution")
    else:
        destination.mkdir(parents=True)
        replace_json(protocol_path, protocol, sort_keys=True)
    result_path = destination / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text())

    distributions = {
        name: FloatDistribution(**bounds, log=name in _LOG_PARAMETERS)
        for name, bounds in resolved["space"].items()
    }
    study = optuna.create_study(
        study_name="search-tuning", direction="maximize",
        storage=f"sqlite:///{destination / 'study.sqlite3'}", load_if_exists=True,
    )
    parameters = set(resolved["space"])
    initial = [{name: resolved["baseline"][name] for name in sorted(parameters)},
               *resolved["initial_points"]]

    def evaluate(search: Mapping[str, Any], label: str, phase: str):
        scores, coordinates, summaries = [], [], []
        for index, model in enumerate(models.values()):
            score, starts, summary = _cell(
                destination / label / f"actor-{index}", search, resolved["baseline"], model,
                models=models, root=resolved[f"{phase}_root"], pairs=resolved[f"{phase}_pairs"],
                max_game_plies=resolved["max_game_plies"], catalog_path=catalog_path,
                workers=workers, concurrent=concurrent, leaf_batch=leaf_batch,
            )
            scores.append(score)
            coordinates.append(starts)
            summaries.append(summary)
        if any(not np.array_equal(coordinates[0], starts) for starts in coordinates[1:]):
            raise ValueError("actors must share the same setup schedule")
        return _statistics(np.stack(scores)), coordinates[0], summaries

    for frozen in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        if set(frozen.params) != parameters:
            # Interrupted ask() can leave a partial trial.
            study.tell(frozen.number, state=TrialState.FAIL)
            continue
        stats, _, _ = evaluate(
            resolve_search({**resolved["baseline"], **frozen.params}),
            f"trial-{frozen.number:04d}", "tuning",
        )
        study.tell(frozen.number, stats["sample_mean"])
    for point in initial:
        if not any(
            trial.params == point or trial.system_attrs.get("fixed_params") == point
            for trial in study.get_trials()
            if trial.state in (TrialState.COMPLETE, TrialState.WAITING)
        ):
            study.enqueue_trial(point)
    while len(study.get_trials(states=(TrialState.COMPLETE,))) < resolved["trials"]:
        pending = study.get_trials(states=(TrialState.WAITING,))
        number = pending[0].number if pending else len(study.trials)
        study.sampler = optuna.samplers.TPESampler(
            seed=(resolved["sampler_seed"] + number) % (2**32),
            n_startup_trials=resolved["startup_trials"],
            multivariate=True,
        )
        trial = study.ask(fixed_distributions=distributions)
        candidate = resolve_search({**resolved["baseline"], **trial.params})
        stats, _, _ = evaluate(candidate, f"trial-{trial.number:04d}", "tuning")
        study.tell(trial, stats["sample_mean"])

    # The baseline is a control, never a finalist.
    candidates = [
        trial for trial in study.get_trials(states=(TrialState.COMPLETE,))
        if any(trial.params[name] != resolved["baseline"][name] for name in parameters)
    ]
    if not candidates:
        raise ValueError("study sampled no non-baseline candidate")
    best = max(candidates, key=lambda trial: (trial.value, -trial.number))
    candidate = resolve_search({**resolved["baseline"], **best.params})
    selection = {"trial": best.number, "search": candidate, "tuning_score": best.value}
    selection_path = destination / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("frozen finalist differs from the study winner")
    replace_json(selection_path, selection, sort_keys=True)
    with np.load(
        destination / f"trial-{best.number:04d}/actor-0/games.npz", allow_pickle=False
    ) as arrays:
        tuning_starts = arrays["start_coordinate"]
    confirmation, heldout_starts, summaries = evaluate(candidate, "confirmation", "confirmation")
    if np.intersect1d(tuning_starts, heldout_starts).size:
        raise ValueError("confirmation setups overlap tuning setups")
    improved = confirmation["lower_bound"] > PARITY_SCORE
    result = {
        "contract": _CONTRACT, "selection": selection, "confirmation": confirmation,
        "confirmation_cells": summaries,
        "confirmed_improvement": improved,
        "recommended_search": candidate if improved else resolved["baseline"],
        "baseline": resolved["baseline"],
        "trials": [{"number": trial.number, "parameters": trial.params, "score": trial.value}
                   for trial in study.get_trials(states=(TrialState.COMPLETE,))],
        "scope": "same-actor baseline opponents, fixed budget; not a deployment promotion",
        "locator": str(destination),
    }
    replace_json(result_path, result, sort_keys=True)
    return result


__all__ = ["tune_search"]
