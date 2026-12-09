"""One arm of a study as a host unit (docs/specs/eat-generations.md#window-fit): its window plan, the
prepared window, the fit, the fitted network's scores on further evidence sets and, on request, its
world-leaf calibration and actor.

Store extraction, training and ONNX export run in isolated `sml` processes (extraction forks before
CUDA starts); plan creation, cached float32 prequential packaging and post-fit scoring/calibration
reuse in-process state and skip or resume finished work. Stores and targets are host-local
under `scratch` and shared by every arm of the host. Under `output`: `fits/<name>/` (fit report and
state), `networks/<net>.pt` (the fitted weights, `net` being the EMA weights `<name>@ema` when the
recipe keeps them: later arms name them as anchors, teachers or `init`), `scores/<net>-<set>.npz` for
the window's hold-outs and every extra set, `scores/<checkpoint>-<train partition>.npz` for
`prequential` checkpoints, `calibration/<name>.json` with `calibrate` and `actors/<name>/` with `export`.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


def _sml(*arguments, env: dict[str, str] | None = None) -> None:
    subprocess.run([sys.executable, "-m", "splendor_ai", *map(str, arguments)], check=True,
                   env=None if env is None else {**os.environ, **env})


def _export(weights: Path, actor: Path, device: str) -> None:
    """Mixed FP16 on CUDA when the actor passes its export drift gate, else the strict graph."""
    providers = ("cuda-fp16", "cuda") if device.startswith("cuda") else (None,)
    for provider in providers:
        shutil.rmtree(actor, ignore_errors=True)
        try:
            _sml("export-onnx", "--checkpoint", weights, "--output", actor,
                 env=None if provider is None else {"SML_ONNX_PROVIDER": provider})
            return
        except subprocess.CalledProcessError:
            if provider == providers[-1]:
                raise


def fit_arm(*, arms: Path, window: str, recipe: str, name: str, work: Path, checkpoints: Sequence[Path],
            scratch: Path, output: Path, parameter_seed: int, order_seed: int, init: str | None = None,
            sets: Sequence[str] = (), prequential: Sequence[str] = (), export: bool = False,
            calibrate: bool = False, known_world: bool = False, workers: int = 8, device: str = "cuda",
            precision: str = "float32", predictions: Path | None = None, prepare_only: bool = False) -> dict:
    """`checkpoints`: directories searched, after `output/checkpoints`, for the plan's checkpoint names;
    `init`: the checkpoint the fit continues from; `sets`: `NAME=STORE` evidence sets scored beside the
    window's hold-outs; `prequential`: checkpoints scored on the `generator` training chunks, which
    they never fitted, before the fit; `calibrate`: fit the network's world-leaf calibration on the
    window's hold-outs; `precision`: of anchor and teacher scoring; `predictions`: where those scores
    are cached per store and checkpoint (default: host-local under `scratch`); `prepare_only`: stop
    once the window is prepared (a unit that scores the anchors once for the hosts that fit)."""
    from splendor_ai.training.window.generation import member_prediction_dir, window_partitions
    from splendor_ai.training.window.plan import checkpoint_path, window_plan
    from splendor_ai.training.window.scoring import package_score_archive

    fit, scores, published = output / "fits" / name, output / "scores", output / "networks"
    directories = [published, *checkpoints]
    plan = scratch / "plans" / f"{name}.json"
    plan_data = window_plan(json.loads(arms.read_text()), window, recipe, work, directories, init)
    plan.parent.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps(plan_data, indent=1) + "\n")
    _sml("prepare-generation", plan, "--stores", scratch / "stores", "--targets", scratch / "targets",
         "--output", fit, "--parameter-seed", parameter_seed, "--order-seed", order_seed,
         "--workers", workers, "--device", device, "--precision", precision,
         *(() if predictions is None else ("--predictions", predictions)))
    if prepare_only:
        return {"fit": str(fit), "prepared": True}
    scores.mkdir(parents=True, exist_ok=True)
    cache = scratch / "targets" / "pred-v1" if predictions is None else predictions
    fresh = window_partitions(plan, scratch / "stores", held_out=False, role="generator")
    for checkpoint in prequential:
        ckpt_file = checkpoint_path(checkpoint, directories)
        pending = []
        for partition in fresh:
            dest = scores / f"{checkpoint}-{partition.name}.npz"
            if dest.exists():
                continue
            cached = member_prediction_dir(cache, partition.key, ckpt_file, precision="float32")
            if (cached / "wdl.npy").is_file() and (cached / "policy.npy").is_file():
                package_score_archive(cached, dest, compressed=True)
            else:
                pending.append(f"{partition.name}={partition.store}")
        if pending:
            _sml("score-evidence", "--checkpoint", ckpt_file, "--name", checkpoint,
                 "--output", scores, "--device", device, *(part for item in pending for part in ("--set", item)))
    if not (fit / f"fit-{name}.json").is_file():
        _sml("train-window", fit / "spec.json", "--device", device)
    net = next(label for label in (f"{name}@ema", name)
               if (fit / f"{label}.pt").is_file() or (published / f"{label}.pt").is_file())
    weights = published / f"{net}.pt"
    if not weights.is_file():
        published.mkdir(parents=True, exist_ok=True)
        shutil.move(fit / f"{net}.pt", weights)
    for item in json.loads((fit / "spec.json").read_bytes())["score"]:
        archive = f"{net}-{item['name']}.npz"
        if not (scores / archive).exists():
            shutil.move(fit / archive, scores / archive)
    pending = [item for item in sets if not (scores / f"{net}-{item.partition('=')[0]}.npz").exists()]
    calibration = output / "calibration" / f"{name}.json"
    need_calibrate = calibrate and not calibration.is_file()
    if pending or need_calibrate:
        import torch

        from splendor_ai.preparation.evidence.store import named_stores
        from splendor_ai.training.checkpoint import load_eat_model
        from splendor_ai.training.window.calibration import calibration_holds, world_leaf_calibration
        from splendor_ai.training.window.scoring import score as score_sets

        model = load_eat_model(weights).eval().to(device)
        try:
            if pending:
                score_sets(model, named_stores(pending), scores, net, device)
            if need_calibrate:
                holds = calibration_holds(plan, scratch / "stores", scratch / "targets")
                report = world_leaf_calibration(
                    weights, holds, device, workers, known_world=known_world, model=model
                )
                calibration.parent.mkdir(parents=True, exist_ok=True)
                calibration.write_text(json.dumps(report, indent=1) + "\n")
        finally:
            del model
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
    actor = output / "actors" / name
    if export and not (actor / "manifest.json").is_file():
        _export(weights, actor, device)
    return {"fit": str(fit), "net": net, "checkpoint": str(weights), "scores": str(scores),
            "actor": str(actor) if export else None, "calibration": str(calibration) if calibrate else None}


__all__ = ["fit_arm"]
