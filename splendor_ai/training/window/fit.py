"""Fit an EAT network on a window of evidence stores (spec: `FIT_FIELDS`).

Pass `k` reads rows in `default_rng([order_seed, k])` order; every `eval_steps` saves the full
state, so a resumed fit sees the same batches. `auxiliary_decay` `{"from": f, "floor": r}`
half-cosines aux weights (not `world`) to `r`×. Writes `<name>.pt`/`@ema.pt`
(`sml-eat-checkpoint-v5`), `fit-<name>.json` and `<net>-<set>.npz` scores.
"""
from __future__ import annotations

import json
import math
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch

from splendor_ai.artifacts.scalars import finite, positive_int, uint
from splendor_ai.eat.model import build_eat_model, save_eat_checkpoint
from splendor_ai.preparation.evidence.labels import fast_rows
from splendor_ai.preparation.evidence.store import EvidenceStore
from splendor_ai.training.auxiliary import HEADS, EatAuxiliaryHeads
from splendor_ai.training.checkpoint import load_eat_model
from splendor_ai.training.engine import SupervisedLearner
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.optimization import resolve_optimizer_config
from splendor_ai.training.runtime import evaluation_autocast
from splendor_ai.training.window.data import Source, Window, WindowBatches
from splendor_ai.training.window.scoring import monitor_models, score

FIT_FIELDS = {
    "name": None, "init": None, "parameter_seed": 0, "order_seed": None, "train": None,
    "subset": None, "steps": None, "batch": 1024, "learning_rate": 5e-4, "weight_decay": 1e-4,
    "warmup": 0.02, "minimum_lr": 0.05, "value_weight": 1.0, "ema": 0.0, "amp": "bf16",
    "eval_steps": 2254, "monitor": [], "score": [], "output": None, "stability": False,
    "limit": None, "threads": 2, "compile": True, "auxiliary": None, "auxiliary_decay": None,
    "optimizer": None,
    "auxiliary_warmup": 0,
    "warm_shrink": 0.0,
}
SOURCE_FIELDS = {"store": None, "policy": "qpi", "search_weight": 0.75, "value": None,
                 "policy_weight": None, "value_weight": None, "auxiliary": None}
_OPTIONAL = ("subset", "limit", "order_seed", "auxiliary", "auxiliary_decay", "optimizer")
_RATIO_STEP = 500
# fp16 + scaler: GPUs without bf16 (T4).
_PRECISION = {"none": "float32", "bf16": "bfloat16-mixed", "fp16": "float16-mixed"}


def resolve(spec: dict[str, Any]) -> dict[str, Any]:
    unknown = set(spec) - set(FIT_FIELDS)
    if unknown:
        raise ValueError(f"unknown fit fields {sorted(unknown)}")
    resolved = {**FIT_FIELDS, **spec}
    missing = [k for k, v in resolved.items() if v is None and k not in _OPTIONAL]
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
    uint(resolved["auxiliary_warmup"], 32, "auxiliary_warmup")
    finite(resolved["learning_rate"], "learning_rate", positive=True)
    finite(resolved["weight_decay"], "weight_decay", nonnegative=True)
    finite(resolved["value_weight"], "value_weight", nonnegative=True)
    for key in ("minimum_lr", "warmup", "ema"):
        if not 0 <= finite(resolved[key], key) <= 1:
            raise ValueError(f"{key} must lie in [0,1]")
    for source in resolved["train"]:
        if not 0 <= finite(source["search_weight"], "search_weight") <= 1:
            raise ValueError("search_weight must lie in [0,1]")
        if (source["auxiliary"] is None) != (resolved["auxiliary"] is None):
            raise ValueError("auxiliary heads need auxiliary targets on every training source, and only then")
    decay = resolved["auxiliary_decay"]
    if decay is not None and (resolved["auxiliary"] is None or set(decay) != {"from", "floor"} or any(
            not 0 <= finite(decay[key], f"auxiliary_decay.{key}") <= 1 for key in decay) or decay["from"] == 1):
        raise ValueError("auxiliary_decay is {from, floor} in [0,1] (from < 1) beside auxiliary heads")
    if resolved["ema"] == 1:
        raise ValueError("EMA decay must lie in [0,1)")
    if not 0 <= finite(resolved["warm_shrink"], "warm_shrink") < 1:
        raise ValueError("warm_shrink must lie in [0,1)")
    if resolved["amp"] not in _PRECISION:
        raise ValueError(f"amp is one of {sorted(_PRECISION)}")
    resolved["optimizer"] = resolve_optimizer_config(resolved["optimizer"])
    return resolved


def build_initial(init: dict[str, Any], seed: int, warm_shrink: float = 0.0):
    if set(init) == {"config"}:
        return build_eat_model(init["config"], seed)
    if set(init) == {"checkpoint"}:
        model = load_eat_model(init["checkpoint"])
        if warm_shrink > 0.0:
            fresh = build_eat_model(model.config, seed)
            with torch.no_grad():
                for param, fresh_param in zip(model.parameters(), fresh.parameters(), strict=True):
                    param.lerp_(fresh_param.to(device=param.device, dtype=param.dtype), warm_shrink)
        return model
    raise ValueError("init requires an EAT config or checkpoint")


def _source(item: dict[str, Any], limit: int | None, heads: dict[str, float] | None) -> Source:
    store = EvidenceStore(item["store"], limit)

    def column(path, shape):
        array = np.load(path, mmap_mode="r")
        if limit is not None:
            array = array[:shape[0]]
        if array.shape != shape:
            raise ValueError(f"{path}: expected target shape {shape}, got {array.shape}")
        return array

    policy = store.qpi if item["policy"] == "qpi" else column(item["policy"], (int(store.offsets[-1]),))
    weights = {name: None if item[name] is None else column(item[name], (len(store),))
               for name in ("policy_weight", "value_weight")}
    if weights["policy_weight"] is None and fast_rows(store).any():
        # A fast turn's visits are not a policy target.
        raise ValueError(f"{item['store']}: a playout-capped store needs policy_weight")
    values = None if item["value"] is None else column(item["value"], (len(store), 3))
    auxiliary = None
    if item["auxiliary"] is not None:
        auxiliary = {}
        for file in dict.fromkeys(file for head in heads for file in HEADS[head]):
            array = np.load(Path(item["auxiliary"]) / f"{file}.npy", mmap_mode="r")
            if limit is not None:
                array = array[:len(store)]
            if len(array) != len(store):
                raise ValueError(f"{item['auxiliary']}/{file}.npy does not align with {item['store']}")
            auxiliary[f"aux_{file}"] = array
    return Source(store, values, policy, weights["policy_weight"], weights["value_weight"],
                  item["search_weight"], auxiliary)


class _WindowLearner(SupervisedLearner):
    """Window recipe; updates belong to the engine."""

    def __init__(self, spec, batches, monitors, restarted=False):
        device = batches.window.device
        model = build_initial(spec["init"], spec["parameter_seed"], spec["warm_shrink"])
        state_only_world = model.value_pool_heads is None and model.action_context_heads is None
        heads = (None if spec["auxiliary"] is None
                 else EatAuxiliaryHeads(model.config["width"], spec["auxiliary"], state_only_world=state_only_world))
        packed = world_forward = None
        if spec["compile"] and device.type == "cuda":
            full_batch = spec["batch"]

            def forward(**inputs):
                return model.forward_packed(**inputs, rows=heads is not None)

            compiled = torch.compile(forward, dynamic=True, fullgraph=True)

            def packed(**inputs):
                # Avoid a 35-77s Inductor recompilation on the single short tail batch of pass 1.
                if inputs["action_masks"].shape[0] != full_batch:
                    return forward(**inputs)
                return compiled(**inputs)

            if heads is not None and ("world" in heads.weights or "world_td" in heads.weights):
                # In-graph WDL selection: no output gradient for other rows (and skip policy when state-only).
                if state_only_world:
                    def world_value(**inputs):
                        return model.value_packed(**inputs)
                else:
                    def world_value(**inputs):
                        return model.forward_packed(**inputs)[1]
                world_forward = torch.compile(world_value, dynamic=True, fullgraph=True)
        objective = {"search_value_mix": None, "value_loss_weight": spec["value_weight"]}
        scale = 0.5 if restarted else 1.0
        opt_cfg = None
        if spec["optimizer"] is not None:
            opt_cfg = dict(spec["optimizer"])
            if "muon_lr" in opt_cfg:
                opt_cfg["muon_lr"] = opt_cfg["muon_lr"] * scale
        optimization = {
            "adamw": {"learning_rate": spec["learning_rate"] * scale,
                      "weight_decay": spec["weight_decay"], "betas": (0.9, 0.999), "eps": 1e-8},
            "optimizer": opt_cfg,
            "precision": _PRECISION[spec["amp"]],
            "gradient_accumulation": 1, "gradient_clipping": {"max_norm": 1.0},
            "schedule": {"warmup_steps": max(1, round(spec["warmup"] * spec["steps"])),
                         "minimum_lr_ratio": spec["minimum_lr"]},
        }
        super().__init__(EatTrainingNetwork(model, packed, heads, world_forward), objective, optimization, spec["steps"],
                         device, ema_decay=spec["ema"])
        if (packed is not None and spec["amp"] == "bf16" and torch.cuda.get_device_capability(device) == (8, 9)
                and hasattr(torch.library, "triton_op") and find_spec("triton") is not None):
            from splendor_ai.eat._short_attention import attention

            for block in model.state_blocks:
                block.attention.short_kernel = attention
            model.policy_cross_attention.short_kernel = attention
        self.auxiliary = heads
        self.spec, self.batches, self.monitors = spec, batches, monitors
        self._monitor_cache = [
            (name, store, Window([Source(store)], device), store.main())
            for name, store in monitors
        ]
        self.restarted, self.retry = restarted, False
        self.history, self.curve = [], []
        self.written_scores = set()
        monitor_sets, score_sets = spec["monitor"], spec["score"]
        # A repeated name means ordered overwrites. Share only unambiguous publications.
        self.shared_scores = (
            tuple(item["name"] for item in monitor_sets if item in score_sets)
            if all(len({item["name"] for item in sets}) == len(sets) for sets in (monitor_sets, score_sets))
            else ()
        )
        self.loss_keys = ("policy_loss", "value_loss",
                          *(f"aux_{k}_loss" for k in HEADS if k in (spec["auxiliary"] or {})))
        self.register_buffer("running", torch.zeros(len(self.loss_keys)))
        self.started = time.monotonic()

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return self.batches.window.feed(batch)

    def observe_losses(self, losses, batch_size):
        self.running += torch.stack([losses[key].detach() for key in self.loss_keys])

    def gradient_ratios(self, batch) -> dict[str, float]:
        """Aux heads' weighted trunk-gradient norms over the policy-value objective's."""
        model, network = self.model, self.network
        trunk = [p for module in (model.entity_embedding, model.state_blocks, model.candidate_embedding)
                 for p in module.parameters()]
        with evaluation_autocast({"optimization": self.optimization}, self.device.type):
            eager = EatTrainingNetwork(model, None, self.auxiliary)
            policy, wdl, state, masks, candidates, hidden = eager.rows(batch)
            losses = network.losses(batch, self.objective, use_search_value=True, outputs=(policy, wdl))
            detached, self.auxiliary.detached = self.auxiliary.detached, False  # the ratio once the heads are attached
            heads = {k: self.auxiliary.weight(k) * v for k, v in self.auxiliary.losses(
                state, masks, candidates, hidden, batch, eager.world_value).items()}
            self.auxiliary.detached = detached
            main = losses["loss"]
        if len(heads.keys() - {"world", "world_td"}) > 1:
            heads["total"] = sum(v for k, v in heads.items() if k not in {"world", "world_td"})

        def norm(loss):
            grads = torch.autograd.grad(loss, trunk, retain_graph=True, allow_unused=True)
            return torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None))

        reference = norm(main)
        return {k: float(norm(v) / reference) for k, v in heads.items()}

    def on_train_batch_start(self, batch, batch_idx):
        if self.auxiliary is not None:
            self.auxiliary.detached = self.global_step < self.spec["auxiliary_warmup"]
        decay = self.spec["auxiliary_decay"]
        if decay is not None:
            late = max(0.0, (self.global_step / self.total_steps - decay["from"]) / (1 - decay["from"]))
            self.auxiliary.scale = decay["floor"] + (1 - decay["floor"]) * (1 + math.cos(math.pi * late)) / 2

    def _monitor_models(
        self, targets: list[tuple[str, str, torch.nn.Module, dict[str, Path]]]
    ) -> dict[str, float]:
        row: dict[str, float] = {}
        for name, store, window, main in self._monitor_cache:
            entries = [(model, archives.get(name)) for _, _, model, archives in targets]
            results = monitor_models(entries, store, self.device, window=window, main=main)
            for (prefix, label, _, archives), metrics in zip(targets, results, strict=True):
                row.update({f"{prefix}{name}_{key}": value for key, value in metrics.items()})
                if name in archives:
                    self.written_scores.add((label, name))
        return row

    def on_train_start(self):
        if not self.curve:
            self.curve.append(
                {"step": 0, "seconds": 0.0}
                | self._monitor_models([("", self.spec["name"], self.model, {})])
            )
            self.model.train()
            print(json.dumps(self.curve[-1]), flush=True)

    def on_train_batch_end(self, outputs, batch, batch_idx):
        step = self.global_step
        seconds = time.monotonic() - self.started
        if step % 500 == 0 or step == self.total_steps:
            means = (self.running / ((step - 1) % 500 + 1)).tolist()
            policy, value = means[:2]
            self.running.zero_()
            self.history.append({"step": step, "policy": policy, "value": value,
                                 **{key.removesuffix("_loss"): v for key, v in zip(self.loss_keys[2:], means[2:])},
                                 "lr": self.lr_schedulers().get_last_lr()[0], "seconds": seconds})
            if self.auxiliary is not None and step == _RATIO_STEP:
                self.history[-1]["aux_ratio"] = self.gradient_ratios(batch)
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
            if self.auxiliary is not None:
                row["aux_ratio"] = self.gradient_ratios(batch)
            targets = []
            for prefix, label, model in (("", self.spec["name"], self.model),
                                         ("ema_", self.spec["name"] + "@ema", self.average)):
                if model is None:
                    continue
                archives = ({key: Path(self.spec["output"]) / f"{label}-{key}.npz" for key in self.shared_scores}
                            if step == self.total_steps else {})
                targets.append((prefix, label, model, archives))
            row.update(self._monitor_models(targets))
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

    window = Window([_source(item, spec["limit"], spec["auxiliary"]) for item in spec["train"]], device)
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
                pending = [(key, store) for key, store in scored if (label, key) not in learner.written_scores]
                score(net.to(device), pending, output, label, device)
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
