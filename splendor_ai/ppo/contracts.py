"""Closed `sml-ppo-run-v8` resolution: the run definition, its identity and its inputs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from splendor_ai.bindings import (
    CATALOG_CONTRACT,
    CATALOG_SHA256,
    GAME_CONTRACT,
    STAGED_ACTION_CONTRACT,
)
from splendor_ai.eat.actor import OnnxModelArtifact, located_onnx_model
from splendor_ai.eat.model import EatPolicyValueModel, build_eat_model
from splendor_ai.eat.config import POLICY_LAWS, resolve_eat_model_config, with_policy_law
from splendor_ai.policies.evaluation import resolve_stage_reference
from splendor_ai.artifacts.kinds import EAT_ONNX_KIND
from splendor_ai.artifacts.scalars import artifact_ref, closed, finite, json_uint, uint
from splendor_ai.artifacts.identity import canonical_json_bytes, locate, sha256_bytes
from splendor_ai.policies.search import resolve_search
from splendor_ai.training.checkpoint import open_model_checkpoint
from splendor_ai.training.contracts import MODEL_CHECKPOINT_KINDS, resolve_adamw

PPO_RUN_CONTRACT = "sml-ppo-run-v8"
# The stage-wise regularizer's stages, in the action tree's order.
REGULARIZER_STAGES = ("family", "intent", "parameter")
# Ω's family reference: uniform over the legal families, or the family prior fitted to
# π_old on each rollout's MAIN rows, restricted to the legal families.
FAMILY_REFERENCES = ("uniform", "marginal")
_RUN_FIELDS = {
    "contract",
    "initialization",
    "game",
    "max_game_plies",
    "run_seed",
    "iteration_bound",
    "rollout",
    "advantage",
    "critic",
    "policy",
    "update",
    "parity_max_abs_gap",
    "probe",
}


@dataclass(frozen=True)
class ResolvedPpoRun:
    definition: Mapping[str, Any]  # identity-bearing: neither the bound nor the probes are
    identity: str
    iteration_bound: int
    probe: Mapping[str, Any] | None
    # The initialization's network: the learner's starting point.
    initial_model: EatPolicyValueModel
    probe_opponent: OnnxModelArtifact | None


def _lambda_schedule(raw: Any, name: str) -> dict[str, float]:
    """`{opening, end}`, each in `[0, 1]`."""
    closed(raw, {"opening", "end"}, name)
    resolved = {key: finite(raw[key], f"{name}.{key}") for key in ("opening", "end")}
    if not all(0.0 <= value <= 1.0 for value in resolved.values()):
        raise ValueError(f"{name} values must lie in [0, 1]")
    return resolved


def _unit_interval(value: Any, name: str) -> float:
    resolved = finite(value, name)
    if not 0.0 < resolved < 1.0:
        raise ValueError(f"{name} must lie in (0, 1)")
    return resolved


def _initialization(
    raw: Any, locations: Mapping[str, str | Path]
) -> tuple[dict[str, Any], EatPolicyValueModel]:
    if not isinstance(raw, Mapping) or raw.get("kind") not in {"checkpoint", "fresh"}:
        raise ValueError("PPO initialization kind must be checkpoint or fresh")
    if raw["kind"] == "fresh":
        closed(raw, {"kind", "model", "parameter_seed"}, "fresh initialization")
        config = resolve_eat_model_config(raw["model"])
        seed = json_uint(raw["parameter_seed"], 64, "parameter_seed")
        return (
            {"kind": "fresh", "model": config, "parameter_seed": str(seed)},
            build_eat_model(config, seed),
        )
    closed(raw, {"kind", "checkpoint"}, "checkpoint initialization")
    reference = artifact_ref(raw["checkpoint"], MODEL_CHECKPOINT_KINDS, "initial checkpoint")
    checkpoint = open_model_checkpoint(locate(reference, locations))
    if checkpoint.artifact_ref != reference:
        raise ValueError("initial checkpoint locator is incorrect")
    return {"kind": "checkpoint", "checkpoint": reference}, checkpoint.model()


def _rollout(raw: Any) -> dict[str, Any]:
    closed(raw, {"pairs", "history", "cap_halt_share"}, "PPO rollout")
    history = raw["history"]
    if history is not None:
        closed(history, {"share", "size", "snapshot_every"}, "PPO history opponents")
        history = {
            "share": _unit_interval(history["share"], "history.share"),
            "size": uint(history["size"], 32, "history.size", positive=True),
            "snapshot_every": uint(
                history["snapshot_every"], 32, "history.snapshot_every", positive=True
            ),
        }
    halt = finite(raw["cap_halt_share"], "cap_halt_share")
    if not 0.0 <= halt <= 1.0:
        raise ValueError("cap_halt_share must lie in [0, 1]")
    return {
        "pairs": uint(raw["pairs"], 32, "rollout.pairs", positive=True),
        "history": history,
        "cap_halt_share": halt,
    }


def _regularizer(raw: Any) -> dict[str, Any] | None:
    """Null, the flat entropy bonus `{kind: entropy, coefficient}`, or the stage-wise
    regularizer `{kind: stage, coefficients: {family, intent, parameter}, reference}` over
    the action tree with its declared stage reference `{null_share, family}`."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or raw.get("kind") not in {"entropy", "stage"}:
        raise ValueError("PPO regularizer kind must be entropy or stage")
    if raw["kind"] == "entropy":
        closed(raw, {"kind", "coefficient"}, "PPO entropy regularizer")
        return {
            "kind": "entropy",
            "coefficient": finite(raw["coefficient"], "regularizer.coefficient", positive=True),
        }
    closed(raw, {"kind", "coefficients", "reference"}, "PPO stage regularizer")
    closed(raw["coefficients"], set(REGULARIZER_STAGES), "regularizer.coefficients")
    closed(raw["reference"], {"null_share", "family"}, "regularizer.reference")
    reference = resolve_stage_reference(
        {"null_share": raw["reference"]["null_share"]}, "regularizer.reference"
    )
    if reference["null_share"] is not None:
        _unit_interval(reference["null_share"], "regularizer.reference.null_share")
    if raw["reference"]["family"] not in FAMILY_REFERENCES:
        raise ValueError(f"regularizer.reference.family must be one of {list(FAMILY_REFERENCES)}")
    return {
        "kind": "stage",
        "coefficients": {
            stage: finite(
                raw["coefficients"][stage], f"regularizer.coefficients.{stage}", positive=True
            )
            for stage in REGULARIZER_STAGES
        },
        "reference": {**reference, "family": raw["reference"]["family"]},
    }


def _policy(raw: Any) -> dict[str, Any]:
    closed(raw, {"law", "clip", "regularizer", "reference_kl"}, "PPO policy")
    if raw["law"] not in POLICY_LAWS:
        raise ValueError(f"policy.law must be one of {list(POLICY_LAWS)}")
    reference = raw["reference_kl"]
    if reference is not None:
        closed(reference, {"alpha", "refresh_every"}, "PPO reference KL")
        reference = {
            "alpha": finite(reference["alpha"], "reference_kl.alpha", positive=True),
            "refresh_every": uint(
                reference["refresh_every"], 32, "reference_kl.refresh_every", positive=True
            ),
        }
    return {
        "law": raw["law"],
        "clip": _unit_interval(raw["clip"], "clip"),
        "regularizer": _regularizer(raw["regularizer"]),
        "reference_kl": reference,
    }


def _with_law(model: EatPolicyValueModel, law: str) -> EatPolicyValueModel:
    """The learner's network: `model`'s parameters under the run's policy law."""
    if model.policy_law == law:
        return model
    learner = EatPolicyValueModel(with_policy_law(model.config, law))
    learner.load_state_dict(model.state_dict())
    return learner


def stage_reference_null_share(run: Mapping[str, Any]) -> float | None:
    """The null share of the run's declared stage reference: the stage regularizer's; none
    (the null an ordinary gain) for a run without one, whose action-tree diagnostics read
    the uniform stage reference."""
    regularizer = run["policy"]["regularizer"]
    if regularizer is None or regularizer["kind"] != "stage":
        return None
    return regularizer["reference"]["null_share"]


def _update(raw: Any) -> dict[str, Any]:
    closed(
        raw,
        {
            "value_warmup_iterations", "value_warmup_epochs", "epochs", "minibatch",
            "target_kl", "gradient_clip", "adamw", "average",
        },
        "PPO update",
    )
    average = raw["average"]
    if average is not None:
        closed(average, {"decay"}, "PPO average")
        average = {"decay": _unit_interval(average["decay"], "average.decay")}
    return {
        "value_warmup_iterations": uint(
            raw["value_warmup_iterations"], 32, "value_warmup_iterations"
        ),
        "value_warmup_epochs": uint(
            raw["value_warmup_epochs"], 32, "value_warmup_epochs", positive=True
        ),
        "epochs": uint(raw["epochs"], 32, "epochs", positive=True),
        "minibatch": uint(raw["minibatch"], 32, "minibatch", positive=True),
        "target_kl": finite(raw["target_kl"], "target_kl", positive=True),
        "gradient_clip": finite(raw["gradient_clip"], "gradient_clip", positive=True),
        "adamw": resolve_adamw(raw["adamw"]),
        "average": average,
    }


def _probe(
    raw: Any, locations: Mapping[str, str | Path]
) -> tuple[dict[str, Any] | None, OnnxModelArtifact | None]:
    if raw is None:
        return None, None
    closed(raw, {"every", "opponent", "greedy_pairs", "searched"}, "PPO probe")
    reference = artifact_ref(raw["opponent"], EAT_ONNX_KIND, "probe opponent")
    opponent = located_onnx_model(reference, locate(reference, locations), "probe opponent")
    searched = raw["searched"]
    if searched is not None:
        closed(searched, {"pairs", "search"}, "searched probe")
        searched = {
            "pairs": uint(searched["pairs"], 32, "searched.pairs", positive=True),
            "search": resolve_search(searched["search"]),
        }
    return {
        "every": uint(raw["every"], 32, "probe.every", positive=True),
        "opponent": reference,
        "greedy_pairs": uint(raw["greedy_pairs"], 32, "greedy_pairs", positive=True),
        "searched": searched,
    }, opponent


def resolve_ppo_run(
    raw: Mapping[str, Any], locations: Mapping[str, str | Path]
) -> ResolvedPpoRun:
    """Resolve a closed run definition, open its initial model and probe opponent."""
    closed(raw, _RUN_FIELDS, "PPO run")
    if raw["contract"] != PPO_RUN_CONTRACT:
        raise ValueError("unsupported PPO run contract")
    game = {
        "game_contract": GAME_CONTRACT,
        "catalog": {"contract": CATALOG_CONTRACT, "payload_sha256": CATALOG_SHA256},
        "candidate_contract": STAGED_ACTION_CONTRACT,
    }
    if raw["game"] != game:
        raise ValueError("PPO game contracts are incompatible")
    initialization, model = _initialization(raw["initialization"], locations)
    if model.config["dropout"] != 0.0:
        # The update's π_θ must be the function that acted, and a resumed update the one
        # an uninterrupted run would take.
        raise ValueError("PPO trains a deterministic network: dropout must be 0")
    advantage = raw["advantage"]
    closed(advantage, {"lambda", "normalize"}, "PPO advantage")
    if not isinstance(advantage["normalize"], bool):
        raise ValueError("advantage.normalize must be boolean")
    critic = raw["critic"]
    closed(critic, {"lambda", "loss_weight"}, "PPO critic")
    probe, opponent = _probe(raw["probe"], locations)
    gap = finite(raw["parity_max_abs_gap"], "parity_max_abs_gap", positive=True)
    definition = {
        "contract": PPO_RUN_CONTRACT,
        "initialization": initialization,
        "game": game,
        "max_game_plies": uint(raw["max_game_plies"], 32, "max_game_plies", positive=True),
        "run_seed": str(json_uint(raw["run_seed"], 64, "run_seed")),
        "rollout": _rollout(raw["rollout"]),
        "advantage": {
            "lambda": _lambda_schedule(advantage["lambda"], "advantage.lambda"),
            "normalize": advantage["normalize"],
        },
        "critic": {
            "lambda": _lambda_schedule(critic["lambda"], "critic.lambda"),
            "loss_weight": finite(critic["loss_weight"], "critic.loss_weight", positive=True),
        },
        "policy": _policy(raw["policy"]),
        "update": _update(raw["update"]),
        "parity_max_abs_gap": gap,
    }
    return ResolvedPpoRun(
        definition=definition,
        identity=sha256_bytes(canonical_json_bytes(definition)),
        iteration_bound=uint(raw["iteration_bound"], 32, "iteration_bound", positive=True),
        probe=probe,
        # A checkpoint contributes parameters only: the learner acts under the run's law.
        initial_model=_with_law(model, definition["policy"]["law"]),
        probe_opponent=opponent,
    )


__all__ = [
    "FAMILY_REFERENCES",
    "PPO_RUN_CONTRACT",
    "REGULARIZER_STAGES",
    "ResolvedPpoRun",
    "resolve_ppo_run",
    "stage_reference_null_share",
]
