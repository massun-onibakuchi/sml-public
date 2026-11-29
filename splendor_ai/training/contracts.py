"""Closed resolution, identity, and step schedule for one sml-training-run definition."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from splendor_ai.eat.config import EAT_CHECKPOINT_CONTRACT, resolve_eat_model_config
from splendor_ai.eat.layout import EAT_INPUT_CONTRACT
from splendor_ai.nnue.config import NNUE_MODEL_CONTRACT, nnue_features, resolve_nnue_model_config
from splendor_ai.artifacts.kinds import PV_LEARNER_CHECKPOINT_KIND
from splendor_ai.artifacts.scalars import (
    artifact_ref,
    closed,
    finite,
    json_uint,
)
from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.preparation.policy_targets import (
    REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
    SELF_PLAY_POLICY_TARGET_CONTRACTS,
    TRAINING_POLICY_TARGET_CONTRACTS,
    policy_target_contract,
)
from splendor_ai.sources.envelope import VALUE_TARGET_CONTRACT
from splendor_ai.preparation.sampling import resolve_sampling
from splendor_ai.sources.self_play import SELF_PLAY_ARTIFACT_CONTRACT
from splendor_ai.preparation.split import resolve_split
from splendor_ai.sources.supervised import SUPERVISED_ARTIFACT_CONTRACT

TRAINING_RUN_CONTRACT = "sml-training-run-v5"
# Trained parameters a run may start from: a learner checkpoint (with its AdamW state) or a
# PPO actor's `sml-eat-checkpoint-v5` weights file (parameters only).
MODEL_CHECKPOINT_KINDS = frozenset({PV_LEARNER_CHECKPOINT_KIND, EAT_CHECKPOINT_CONTRACT})
_COSINE_DECAY_CONTRACT = "sml-cosine-decay-v1"
_SETTINGS_FIELDS = {"preparation", "model", "objective", "optimization"}


def _resolved_split(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("training split must be an object")
    return resolve_split(raw)


def _resolved_sampling(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("training sampling must be an object or null")
    return resolve_sampling(raw)


def _resolve_search_value_mix(raw: Any) -> dict[str, float] | None:
    """`null` or `{weight}`, the searched-value share of a training value target."""
    if raw is None:
        return None
    closed(raw, {"weight"}, "search-value mix")
    weight = finite(raw["weight"], "search_value_mix.weight")
    if not 0 < weight < 1:
        # Below 1 the terminal outcome always anchors the target.
        raise ValueError("search_value_mix.weight must be in (0, 1)")
    return {"weight": weight}


def _resolve_initialization(initialization: Any) -> dict[str, Any]:
    if not isinstance(initialization, Mapping) or initialization.get("kind") not in {
        "fresh",
        "warm_start",
    }:
        raise ValueError("training initialization is invalid")
    if initialization["kind"] == "fresh":
        closed(initialization, {"kind", "parameter_seed"}, "fresh initialization")
        return {
            "kind": "fresh",
            "parameter_seed": str(
                json_uint(initialization["parameter_seed"], 64, "parameter_seed")
            ),
        }
    closed(initialization, {"kind", "checkpoint"}, "warm-start initialization")
    return {
        "kind": "warm_start",
        "checkpoint": artifact_ref(
            initialization["checkpoint"],
            MODEL_CHECKPOINT_KINDS,
            "warm-start checkpoint",
        ),
    }


def resolve_training_run(raw: Mapping[str, Any]) -> dict[str, Any]:
    closed(
        raw,
        {"contract", "sources", "initialization", *_SETTINGS_FIELDS},
        "training run",
    )
    if raw["contract"] != TRAINING_RUN_CONTRACT:
        raise ValueError("unsupported training run contract")
    initialization = _resolve_initialization(raw["initialization"])
    if not isinstance(raw["sources"], list) or not raw["sources"]:
        raise ValueError("training sources must be a nonempty array")
    sources = [
        artifact_ref(
            source,
            {SUPERVISED_ARTIFACT_CONTRACT, SELF_PLAY_ARTIFACT_CONTRACT},
            "training source",
        )
        for source in raw["sources"]
    ]
    if len({(source["kind"], source["payload_sha256"]) for source in sources}) != len(
        sources
    ):
        raise ValueError("training sources must be duplicate-free")
    settings = resolve_training_settings({name: raw[name] for name in _SETTINGS_FIELDS})
    if settings["objective"]["search_value_mix"] is not None and not any(
        source["kind"] == SELF_PLAY_ARTIFACT_CONTRACT for source in sources
    ):
        raise ValueError("search-value mixing requires a self-play source")
    target = policy_target_contract(settings["preparation"]["policy_target_contract"])
    if target in SELF_PLAY_POLICY_TARGET_CONTRACTS and any(
        source["kind"] != SELF_PLAY_ARTIFACT_CONTRACT for source in sources
    ):
        raise ValueError("visit-derived policy targets require self-play sources")
    return {
        "contract": TRAINING_RUN_CONTRACT,
        "sources": sources,
        "initialization": initialization,
        **settings,
    }


_PREPARATION_FIELDS = {
    "feature_contract",
    "policy_target_contract",
    "value_target_contract",
    "split",
    "sampling",
}


def resolve_policy_target(raw: Any) -> str | dict[str, Any]:
    """A contract name, or the `sml-reference-softened-policy-target-v1` object naming its
    frozen reference checkpoint and entropy ratio in `(0, 1]`."""
    if isinstance(raw, str):
        if raw not in TRAINING_POLICY_TARGET_CONTRACTS or (
            raw == REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT
        ):
            raise ValueError("training preparation contracts are unsupported")
        return raw
    closed(raw, {"contract", "reference", "entropy_ratio"}, "softened policy target")
    if raw["contract"] != REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT:
        raise ValueError("training preparation contracts are unsupported")
    ratio = finite(raw["entropy_ratio"], "entropy_ratio")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("entropy_ratio must lie in (0, 1]")
    return {
        "contract": REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
        "reference": artifact_ref(
            raw["reference"], MODEL_CHECKPOINT_KINDS, "softened target reference"
        ),
        "entropy_ratio": ratio,
    }


def _resolve_preparation_contracts(
    preparation: Mapping[str, Any], model: Mapping[str, Any]
) -> dict[str, Any]:
    """The preparation's contracts, whose features must be those `model` reads."""
    if model["contract"] == NNUE_MODEL_CONTRACT:
        features = nnue_features(model["resolved_config"])
    else:
        features = EAT_INPUT_CONTRACT
    if (
        preparation["feature_contract"] != features
        or preparation["value_target_contract"] != VALUE_TARGET_CONTRACT
    ):
        raise ValueError("training preparation contracts are unsupported")
    policy_target = resolve_policy_target(preparation["policy_target_contract"])
    if features != EAT_INPUT_CONTRACT and isinstance(policy_target, Mapping):
        raise ValueError("a softened policy target's reference reads EAT features")
    return {
        "feature_contract": features,
        "policy_target_contract": policy_target,
        "value_target_contract": VALUE_TARGET_CONTRACT,
    }


def _resolve_model(model: Any) -> dict[str, Any]:
    """An EAT or NNUE model configuration and its digest."""
    closed(model, {"contract", "resolved_config", "config_sha256"}, "training model")
    if model["contract"] == NNUE_MODEL_CONTRACT:
        model_config = resolve_nnue_model_config(model["resolved_config"])
    else:
        model_config = resolve_eat_model_config(model["resolved_config"])
    model_digest = sha256_bytes(canonical_json_bytes(model_config))
    if (
        model["contract"] != model_config["contract"]
        or model["config_sha256"] != model_digest
    ):
        raise ValueError("training model identity is invalid")
    return {
        "contract": model_config["contract"],
        "resolved_config": model_config,
        "config_sha256": model_digest,
    }


def _resolve_objective(objective: Any) -> dict[str, Any]:
    closed(
        objective,
        {"value_loss_weight", "search_value_mix"},
        "training objective",
    )
    return {
        "value_loss_weight": finite(
            objective["value_loss_weight"], "value_loss_weight", positive=True
        ),
        "search_value_mix": _resolve_search_value_mix(objective["search_value_mix"]),
    }


def resolve_adamw(adamw: Any) -> dict[str, Any]:
    """Closed AdamW hyperparameters, shared by every learner driver."""
    closed(adamw, {"learning_rate", "betas", "eps", "weight_decay"}, "AdamW")
    if not isinstance(adamw["betas"], list) or len(adamw["betas"]) != 2:
        raise ValueError("AdamW betas must contain two values")
    betas = [finite(value, "AdamW beta") for value in adamw["betas"]]
    if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
        raise ValueError("AdamW betas must be in [0, 1)")
    return {
        "learning_rate": finite(adamw["learning_rate"], "learning_rate", positive=True),
        "betas": betas,
        "eps": finite(adamw["eps"], "AdamW eps", positive=True),
        "weight_decay": finite(adamw["weight_decay"], "weight_decay", nonnegative=True),
    }


def resolve_training_settings(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve the source-independent part of a run: preparation, model, objective,
    and optimization."""
    closed(raw, _SETTINGS_FIELDS, "training settings")
    preparation = raw["preparation"]
    closed(preparation, _PREPARATION_FIELDS, "training preparation")
    resolved_model = _resolve_model(raw["model"])
    resolved_preparation = {
        **_resolve_preparation_contracts(preparation, resolved_model),
        "split": _resolved_split(preparation["split"]),
        "sampling": _resolved_sampling(preparation["sampling"]),
    }
    resolved_objective = _resolve_objective(raw["objective"])

    optimization = raw["optimization"]
    closed(
        optimization,
        {
            "batch_size",
            "sample_order_seed",
            "adamw",
            "schedule",
            "precision",
            "gradient_accumulation",
            "gradient_clipping",
            "stopping",
        },
        "optimization",
    )
    resolved_adamw = resolve_adamw(optimization["adamw"])

    schedule = optimization["schedule"]
    if schedule is not None:
        closed(
            schedule,
            {"contract", "warmup_steps", "minimum_lr_ratio"},
            "cosine schedule",
        )
        minimum = finite(schedule["minimum_lr_ratio"], "minimum_lr_ratio")
        if schedule["contract"] != _COSINE_DECAY_CONTRACT or not 0 <= minimum <= 1:
            raise ValueError("cosine schedule is invalid")
        resolved_schedule = {
            "contract": _COSINE_DECAY_CONTRACT,
            "warmup_steps": str(
                json_uint(schedule["warmup_steps"], 64, "warmup_steps")
            ),
            "minimum_lr_ratio": minimum,
        }
    else:
        resolved_schedule = None

    if optimization["precision"] not in {
        "float32",
        "float16-mixed",
        "bfloat16-mixed",
    }:
        raise ValueError("training precision is invalid")
    clipping = optimization["gradient_clipping"]
    if clipping is not None:
        closed(clipping, {"max_norm"}, "gradient clipping")
        clipping = {"max_norm": finite(clipping["max_norm"], "max_norm", positive=True)}
    stopping = optimization["stopping"]
    closed(stopping, {"max_epochs", "max_optimizer_steps"}, "stopping")
    maximum_steps = stopping["max_optimizer_steps"]
    if maximum_steps is not None:
        maximum_steps = str(
            json_uint(maximum_steps, 64, "max_optimizer_steps", positive=True)
        )
    resolved_optimization = {
        "batch_size": json_uint(
            optimization["batch_size"], 32, "batch_size", positive=True
        ),
        "sample_order_seed": str(
            json_uint(optimization["sample_order_seed"], 64, "sample_order_seed")
        ),
        "adamw": resolved_adamw,
        "schedule": resolved_schedule,
        "precision": optimization["precision"],
        "gradient_accumulation": json_uint(
            optimization["gradient_accumulation"],
            32,
            "gradient_accumulation",
            positive=True,
        ),
        "gradient_clipping": clipping,
        "stopping": {
            "max_epochs": json_uint(
                stopping["max_epochs"], 32, "max_epochs", positive=True
            ),
            "max_optimizer_steps": maximum_steps,
        },
    }
    return {
        "preparation": resolved_preparation,
        "model": resolved_model,
        "objective": resolved_objective,
        "optimization": resolved_optimization,
    }


def training_identity(resolved_run: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(resolved_run))


def training_steps(
    resolved_run: Mapping[str, Any], training_rows: int
) -> tuple[int, int, int]:
    optimization = resolved_run["optimization"]
    batches_per_epoch = math.ceil(training_rows / optimization["batch_size"])
    steps_per_epoch = math.ceil(
        batches_per_epoch / optimization["gradient_accumulation"]
    )
    total = optimization["stopping"]["max_epochs"] * steps_per_epoch
    maximum = optimization["stopping"]["max_optimizer_steps"]
    if maximum is not None:
        total = min(total, int(maximum))
    if total <= 0:
        raise ValueError("resolved training run has no optimizer steps")
    schedule = optimization["schedule"]
    if schedule is not None and int(schedule["warmup_steps"]) >= total:
        raise ValueError("warmup_steps must be less than total optimizer steps")
    return batches_per_epoch, steps_per_epoch, total


__all__ = [
    "MODEL_CHECKPOINT_KINDS",
    "TRAINING_RUN_CONTRACT",
    "resolve_adamw",
    "resolve_policy_target",
    "resolve_training_run",
    "resolve_training_settings",
    "training_identity",
    "training_steps",
]
