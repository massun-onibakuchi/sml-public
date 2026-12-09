"""The measured fit of an EAT generation (docs/specs/eat-generations.md#window-fit).

A `Recipe` is the data of one generation's fit: the hybrid mix of every row class, the auxiliary
schedule, the model shape, the optimizer rate and the step budget. `GENERATION_7` is the `L7-AuxV2`
recipe with every field explicit, so it does not move with the window fit's defaults; a window
plan's `recipe` object overrides any field.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from splendor_ai.eat.config import default_eat_model_config
from splendor_ai.preparation.evidence.labels import Mix
from splendor_ai.training.optimization import resolve_optimizer_config

# Designed ratios; a step-500 trunk-gradient probe (sum 0.132, band [0.10, 0.30]) kept them.
AUXILIARY = {"opp_soft": 0.9290757220433472, "fate": 0.5574454332260083,
             "fate_near": 0.3716302888173389, "progress": 0.3716302888173389}
# Row classes: each lineage role's full searches and playout-capped fast turns. `distill` rows are
# states the distillation teachers never fitted; `reanalyse` rows are fresh searches of those states.
CLASSES = ("generator", "fast", "older", "older_fast", "distill")
OPTIONAL_CLASSES = ("reanalyse",)
_TURNS = {
    "generator": ("generator", "fast"),
    "older": ("older", "older_fast"),
    "distill": ("distill", "distill"),
    "reanalyse": ("reanalyse", "distill"),
}
ROLES = tuple(_TURNS)
_DEFAULT_REANALYSE = Mix(t=(0.0, 0.15, 0.35), outcome=0.0, root=0.90, teacher=0.10)


def _merge_model(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if value is None:
            merged.pop(key, None)
        elif key == "architecture" and isinstance(value, Mapping) and isinstance(merged.get("architecture"), Mapping):
            arch = {**merged["architecture"], **dict(value)}
            for opt in ("value_residual", "depth_readout", "depth_attention", "policy_gate"):
                if arch.get(opt) is False:
                    arch.pop(opt, None)
            merged["architecture"] = arch
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class Recipe:
    mixes: Mapping[str, Mix]
    auxiliary: Mapping[str, float] = field(default_factory=lambda: dict(AUXILIARY))
    auxiliary_decay: Mapping[str, float] = field(default_factory=lambda: {"from": 0.75, "floor": 0.25})
    model: Mapping[str, Any] = field(default_factory=default_eat_model_config)
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    steps: int = 36000
    value_weight: float = 1.0
    optimizer: Mapping[str, Any] | None = None
    warmup: float = 0.02
    ema: float = 0.999
    warm_shrink: float = 0.0

    def __post_init__(self) -> None:
        allowed = set(CLASSES) | set(OPTIONAL_CLASSES)
        if not set(CLASSES) <= set(self.mixes) <= allowed:
            raise ValueError(f"a recipe mixes {CLASSES} (optional: {OPTIONAL_CLASSES})")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate is positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay is nonnegative")
        if self.value_weight < 0:
            raise ValueError("value_weight is nonnegative")
        if not 0.0 <= self.warm_shrink < 1.0:
            raise ValueError("warm_shrink must lie in [0, 1)")
        if not isinstance(self.steps, int) or self.steps <= 0:
            raise ValueError("steps is a positive integer")
        if self.optimizer is not None:
            resolve_optimizer_config(self.optimizer)

    @classmethod
    def parse(cls, raw: Mapping[str, Any] | None, base: Recipe | None = None) -> Recipe:
        """`raw` overrides `base` (default `GENERATION_7`) field by field; `mixes` per class."""
        base = GENERATION_7 if base is None else base
        if raw is None:
            return base
        valid = {"mixes", "auxiliary", "auxiliary_decay", "model", "learning_rate", "weight_decay",
                 "steps", "value_weight", "optimizer", "warmup", "ema", "warm_shrink"}
        extra = set(raw) - valid
        if extra:
            raise ValueError(f"unknown recipe fields {sorted(extra)}")
        mixes = dict(base.mixes)
        all_classes = set(CLASSES) | set(OPTIONAL_CLASSES)
        for name, item in dict(raw.get("mixes", {})).items():
            if name not in all_classes:
                raise ValueError(f"row class is one of {tuple(sorted(all_classes))}, not {name!r}")
            mixes[name] = Mix.parse(item)
        model = _merge_model(base.model, dict(raw.get("model", {})))
        optimizer = base.optimizer if "optimizer" not in raw else resolve_optimizer_config(raw["optimizer"])
        return replace(base, mixes=mixes, model=model,
                       auxiliary=dict(raw.get("auxiliary", base.auxiliary)),
                       auxiliary_decay=dict(raw.get("auxiliary_decay", base.auxiliary_decay)),
                       learning_rate=float(raw.get("learning_rate", base.learning_rate)),
                       weight_decay=float(raw.get("weight_decay", base.weight_decay)),
                       steps=int(raw.get("steps", base.steps)),
                       value_weight=float(raw.get("value_weight", base.value_weight)),
                       optimizer=optimizer,
                       warmup=float(raw.get("warmup", base.warmup)), ema=float(raw.get("ema", base.ema)),
                       warm_shrink=float(raw.get("warm_shrink", base.warm_shrink)))

    def turn_mixes(self, role: str) -> tuple[Mix, Mix]:
        """The full-search and fast-turn mixes of a lineage of `role`."""
        full, fast = _TURNS[role]
        full_mix = self.mixes[full] if full in self.mixes else _DEFAULT_REANALYSE
        return full_mix, self.mixes[fast]

    def targets_key(self, role: str) -> list:
        """Identity of the label files a lineage of `role` gets (its full and fast mixes)."""
        return [mix.key() for mix in self.turn_mixes(role)]


GENERATION_7 = Recipe(mixes={
    "generator": Mix(t=(0.35, 0.35, 0.35), outcome=0.25, root=0.65, teacher=0.10),
    "fast": Mix(t=(0.35, 0.35, 0.35), outcome=0.25, root=0.65, teacher=0.10, policy_weight=0.0),
    "older": Mix(t=(0.5, 0.5, 0.5), outcome=0.25, root=0.375, teacher=0.375),
    "older_fast": Mix(t=(0.5, 0.5, 0.5), outcome=0.25, root=0.375, teacher=0.375, policy_weight=0.0),
    "distill": Mix(t=(1.0, 1.0, 1.0), outcome=0.0, root=0.0, teacher=1.0),
})


def generation_fit_spec(*, name: str, train: Sequence[Mapping[str, Any]], monitor: Sequence[Mapping[str, Any]],
                        score: Sequence[Mapping[str, Any]], output: str | Path, parameter_seed: int,
                        order_seed: int, recipe: Recipe = GENERATION_7, subset: str | None = None,
                        init: str | Path | None = None) -> dict[str, Any]:
    """`score`/`monitor` items: `{"name", "store"[, "limit"]}`. `init` continues from a checkpoint's
    weights instead of the recipe's freshly seeded model: the from-scratch stability retry (a policy
    loss still rising at step 2,000) then does not apply, and the auxiliary heads, which start fresh,
    read the trunk without gradient for the first steps."""
    spec = {
        "name": name, "init": {"config": dict(recipe.model)} if init is None else {"checkpoint": str(init)},
        "parameter_seed": parameter_seed, "order_seed": order_seed,
        "train": [dict(source) for source in train], "subset": subset,
        "steps": recipe.steps, "batch": 1024, "learning_rate": recipe.learning_rate,
        "weight_decay": recipe.weight_decay,
        "warmup": recipe.warmup, "minimum_lr": 0.0, "value_weight": recipe.value_weight, "ema": recipe.ema,
        "amp": "bf16", "eval_steps": 2250,
        "monitor": [dict(item) for item in monitor], "score": [dict(item) for item in score],
        "output": str(output), "stability": init is None, "limit": None, "threads": 2, "compile": True,
        "auxiliary": dict(recipe.auxiliary), "auxiliary_decay": dict(recipe.auxiliary_decay),
        "auxiliary_warmup": 0 if init is None else min(1000, recipe.steps // 10),
    }
    if recipe.warm_shrink > 0.0:
        spec["warm_shrink"] = recipe.warm_shrink
    if recipe.optimizer is not None:
        spec["optimizer"] = dict(recipe.optimizer)
    return spec
