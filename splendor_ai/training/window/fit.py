"""Fit an EAT network on a window of evidence stores, from a checkpoint or from scratch.

A fit is one JSON specification (`FIT_FIELDS`). Each training source names an evidence store,
its policy target (`"qpi"`, the stored generator-anchored target, or an `.npy` of anchored labels
over its candidates, `labels.anchored_policy`), its value target (the search weight of
`labels.value_targets`, or an `.npy` of `[D, 3]` WDL targets such as a teacher's) and optional
per-decision policy weights. The supervised engine fits these distributions with AdamW,
gradient clipping at 1 and linear warmup into cosine decay over the fit's steps. On
CUDA the training step runs the model's packed entry compiled (`compile`, default on).
Pass `k` visits the window rows in the order `default_rng([order_seed, k])`; the last pass is
cut at the step budget. With `ema` the fit keeps an exponential moving average of the weights,
saved as `<name>@ema.pt`. Every `eval_steps` the fit scores its monitor sets and saves its whole
state, so an interrupted fit resumes there with the same batches.

Outputs under `output`: `<name>.pt` (and `@ema`) as `sml-eat-checkpoint-v5`, `fit-<name>.json`
(settings, training history and monitor curve) and `<net>-<set>.npz` scores (`wdl [D, 3]`,
`policy [M]`) of every `score` set.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from splendor_ai.artifacts.scalars import finite, positive_int, uint
from splendor_ai.eat.model import build_eat_model, save_eat_checkpoint
from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.training.checkpoint import load_eat_model
from splendor_ai.training.engine import SupervisedLearner
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.window.data import Source, Window, WindowBatches
from splendor_ai.training.window.metrics import decision_rows
from splendor_ai.training.window.scoring import predict, score

FIT_FIELDS = {
    "name": None, "init": None, "parameter_seed": 0, "order_seed": None, "train": None,
    "subset": None, "steps": None, "batch": 1024, "learning_rate": 5e-4, "weight_decay": 1e-4,
    "warmup": 0.02, "minimum_lr": 0.05, "value_weight": 1.0, "ema": 0.0, "amp": "bf16",
    "eval_steps": 2254, "monitor": [], "score": [], "output": None, "stability": False,
    "limit": None, "threads": 2, "compile": True,
}
SOURCE_FIELDS = {"store": None, "policy": "qpi", "search_weight": 0.75, "value": None,
                 "policy_weight": None}


def resolve(spec: dict[str, Any]) -> dict[str, Any]:
    unknown = set(spec) - set(FIT_FIELDS)
    if unknown:
        raise ValueError(f"unknown fit fields {sorted(unknown)}")
    resolved = {**FIT_FIELDS, **spec}
    missing = [k for k, v in resolved.items() if v is None and k not in ("subset", "limit", "order_seed")]
    if missing:
        raise ValueError(f"fit fields {missing} are required")
    if resolved["order_seed"] is None:
        resolved["order_seed"] = resolved["parameter_seed"]
    if not resolved["train"] or any(set(item) - set(SOURCE_FIELDS) or not item.get("store")
                                    for item in resolved["train"]):
        raise ValueError("train must name evidence stores with supported target fields")
    resolved["train"] = [{**SOURCE_FIELDS, **s} for s in resolved["train"]]
    for key in ("batch", "steps", "eval_steps", "threads"):
        positive_int(resolved[key], key)
    if resolved["limit"] is not None:
        positive_int(resolved["limit"], "limit")
    for key in ("order_seed", "parameter_seed"):
        uint(resolved[key], 64, key)
    finite(resolved["learning_rate"], "learning_rate", positive=True)
    finite(resolved["weight_decay"], "weight_decay", nonnegative=True)
    finite(resolved["value_weight"], "value_weight", nonnegative=True)
    for key in ("minimum_lr", "warmup", "ema"):
        if not 0 <= finite(resolved[key], key) <= 1:
            raise ValueError(f"{key} must lie in [0,1]")
    for source in resolved["train"]:
        if not 0 <= finite(source["search_weight"], "search_weight") <= 1:
            raise ValueError("search_weight must lie in [0,1]")
    if resolved["ema"] == 1:
        raise ValueError("EMA decay must lie in [0,1)")
    if resolved["amp"] not in ("none", "bf16"):
        raise ValueError("amp is none or bf16")
    return resolved


def build_initial(init: dict[str, Any], seed: int):
    if set(init) == {"config"}:
        return build_eat_model(init["config"], seed)
    if set(init) == {"checkpoint"}:
        return load_eat_model(init["checkpoint"])
    raise ValueError("init requires an EAT config or checkpoint")


def _source(item: dict[str, Any], limit: int | None) -> Source:
    store = EvidenceStore(item["store"], limit)

    def column(path, shape):
        array = np.load(path, mmap_mode="r")
        if limit is not None:
            array = array[:shape[0]]
        if array.shape != shape:
            raise ValueError(f"{path}: expected target shape {shape}, got {array.shape}")
        return array

    policy = store.qpi if item["policy"] == "qpi" else column(item["policy"], (int(store.offsets[-1]),))
    weight = None if item["policy_weight"] is None else column(item["policy_weight"], (len(store),))
    values = None if item["value"] is None else column(item["value"], (len(store), 3))
    return Source(store, values, policy, weight, item["search_weight"])


def monitor_row(model, monitors, device) -> dict[str, float]:
    row = {}
    for name, store in monitors:
        wdl, policy = predict(model, store, device)
        rows = decision_rows(store, wdl, policy)
        main = store.main()
        row[f"{name}_value_mnat"] = float(rows["value"][main].mean())
        row[f"{name}_value_mnat_all"] = float(rows["value"].mean())
        row[f"{name}_policy_ce"] = float(rows["policy_ce"][main].mean())
        for key in ("kl", "nll", "tail"):
            if key in rows:
                row[f"{name}_{key}"] = float(rows[key][main].mean())
    return row


class _WindowLearner(SupervisedLearner):
    """Window recipe: decode, observe, average, and publish. Updates belong to the engine."""

    def __init__(self, spec, batches, monitors, restarted=False):
        device = batches.window.device
        model = build_initial(spec["init"], spec["parameter_seed"])
        packed = (torch.compile(model.forward_packed, dynamic=True, fullgraph=True)
                  if spec["compile"] and device.type == "cuda" else None)
        objective = {"search_value_mix": None, "value_loss_weight": spec["value_weight"]}
        optimization = {
            "adamw": {"learning_rate": spec["learning_rate"] / (2 if restarted else 1),
                      "weight_decay": spec["weight_decay"], "betas": (0.9, 0.999), "eps": 1e-8},
            "precision": "bfloat16-mixed" if spec["amp"] == "bf16" else "float32",
            "gradient_accumulation": 1, "gradient_clipping": {"max_norm": 1.0},
            "schedule": {"warmup_steps": max(1, round(spec["warmup"] * spec["steps"])),
                         "minimum_lr_ratio": spec["minimum_lr"]},
        }
        super().__init__(EatTrainingNetwork(model, packed), objective, optimization, spec["steps"],
                         device, ema_decay=spec["ema"])
        self.spec, self.batches, self.monitors = spec, batches, monitors
        self.restarted, self.retry = restarted, False
        self.history, self.curve = [], []
        self.register_buffer("running", torch.zeros(2))
        self.started = time.monotonic()

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        # Move only the packed codes and decode on device, just before network.prepare.
        return self.batches.window.feed(batch)

    def observe_losses(self, losses, batch_size):
        self.running += torch.stack([losses[key].detach() for key in ("policy_loss", "value_loss")])

    def on_train_start(self):
        if not self.curve:
            self.curve.append({"step": 0, "seconds": 0.0} | monitor_row(self.model, self.monitors, self.device))
            self.model.train()
            print(json.dumps(self.curve[-1]), flush=True)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        step = self.global_step
        seconds = time.monotonic() - self.started
        if step % 500 == 0 or step == self.total_steps:
            policy, value = (self.running / ((step - 1) % 500 + 1)).tolist()
            self.running.zero_()
            self.history.append({"step": step, "policy": policy, "value": value,
                                 "lr": self.lr_schedulers().get_last_lr()[0], "seconds": seconds})
            print(json.dumps(self.history[-1]), flush=True)
            finite = math.isfinite(policy + value)
            unstable = not finite or (step == 2000 and policy > self.history[0]["policy"])
            if self.spec["stability"] and unstable and not self.restarted:
                self.trainer.should_stop = self.retry = True
                return
            if not finite:
                raise FloatingPointError(f"non-finite training loss at step {step}")
        if step % self.spec["eval_steps"] == 0 or step == self.total_steps:
            row = {"step": step, "passes": step / self.batches.per_pass, "seconds": seconds}
            row.update(monitor_row(self.model, self.monitors, self.device))
            if self.average is not None:
                row.update({f"ema_{k}": v for k, v in monitor_row(self.average, self.monitors, self.device).items()})
            self.curve.append(row)
            print(json.dumps(row), flush=True)
            self.model.train()
            self.trainer.save_checkpoint(self.state_path)

    @property
    def state_path(self):
        return Path(self.spec["output"]) / f"{self.spec['name']}.state"

    def on_save_checkpoint(self, checkpoint):
        checkpoint["window"] = {"spec": self.spec, "history": self.history, "curve": self.curve,
                                "restarted": self.restarted, "seconds": time.monotonic() - self.started,
                                "rng": torch.get_rng_state(),
                                "device_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None}

    def on_load_checkpoint(self, checkpoint):
        state = checkpoint["window"]
        if self.spec != state["spec"]:
            raise ValueError("resume checkpoint does not match the requested window fit")
        self.history, self.curve, self.restarted = state["history"], state["curve"], state["restarted"]
        self.started = time.monotonic() - state["seconds"]
        torch.set_rng_state(state["rng"].cpu())
        if self.execution_device_type == "cuda" and state["device_rng"] is not None:
            torch.cuda.set_rng_state(state["device_rng"].cpu(), self.batches.window.device)


def run(spec: dict[str, Any], device: str = "cuda") -> dict[str, Any]:
    spec = resolve(spec)
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.set_num_threads(spec["threads"])
    output, name = Path(spec["output"]), spec["name"]
    output.mkdir(parents=True, exist_ok=True)

    def stores(key):
        return [(s["name"], EvidenceStore(s["store"], s.get("limit"))) for s in spec[key]]

    window = Window([_source(item, spec["limit"]) for item in spec["train"]], device)
    rows = (np.arange(len(window)) if spec["subset"] is None else np.sort(np.load(spec["subset"])))
    if rows.ndim != 1 or rows.dtype.kind not in "ui" or np.any(rows < 0):
        raise ValueError("subset must contain non-negative decision indices")
    if spec["limit"] is not None:
        rows = rows[rows < len(window)]
    elif len(rows) and rows[-1] >= len(window):
        raise ValueError("subset decision outside the window")
    batches = WindowBatches(window, rows, spec["batch"], spec["order_seed"], spec["steps"])
    monitors = stores("monitor")

    def attempt(restarted=False, started=None):
        torch.manual_seed(spec["parameter_seed"])
        learner = _WindowLearner(spec, batches, monitors, restarted)
        if started is not None:
            learner.started = started
        trainer = learner.fit_trainer(logger=False, max_epochs=1, deterministic=None)
        resume = not restarted and learner.state_path.exists()
        trainer.fit(learner, train_dataloaders=batches, ckpt_path=str(learner.state_path) if resume else None,
                    weights_only=False)
        return learner

    learner = attempt()
    if learner.retry:
        started = learner.started
        del learner
        batches.next_batch = 0
        learner = attempt(restarted=True, started=started)
    spent = time.monotonic() - learner.started
    scored = stores("score")
    for label, net in ((name, learner.model), (f"{name}@ema", learner.average)):
        if net is not None:
            save_eat_checkpoint(output / f"{label}.pt", net)
            if scored:
                score(net.to(device), scored, output, label, device)
                net.cpu()
    report = {"name": name, "spec": spec, "parameters": sum(p.numel() for p in learner.model.parameters()),
              "config": learner.model.config, "fit_decisions": len(rows), "window_decisions": len(window),
              "optimizer_steps": spec["steps"], "passes": spec["steps"] / batches.per_pass,
              "history": learner.history, "curve": learner.curve, "fit_seconds": spent,
              "peak_rate": spec["learning_rate"] / (2 if learner.restarted else 1),
              "restarted_half_rate": learner.restarted}
    (output / f"fit-{name}.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    learner.state_path.unlink(missing_ok=True)
    return report
