"""Canonical model configuration and inference interface, independent of PyTorch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from splendor_ai import bindings
from splendor_ai.artifacts.scalars import finite, positive_int, uint
from splendor_ai.eat.layout import EAT_INPUT_CONTRACT, EAT_ONNX_INTERFACE, WDL_CLASS_ORDER

EAT_MODEL_CONTRACT = bindings.EAT_MODEL_CONTRACT
EAT_CHECKPOINT_CONTRACT = "sml-eat-checkpoint-v5"


def reference_eat_model_config() -> dict[str, Any]:
    return {
        "contract": EAT_MODEL_CONTRACT,
        "width": 128,
        "state_layers": 3,
        "attention_heads": 4,
        "feed_forward_width": 512,
        "dropout": 0.0,
    }


def default_eat_model_config() -> dict[str, Any]:
    """Candidate-pool network trained from scratch."""
    return {
        "contract": EAT_MODEL_CONTRACT,
        "width": 256,
        "state_layers": 6,
        "attention_heads": 8,
        "feed_forward_width": 640,
        "dropout": 0.0,
        "architecture": {
            "relation_bias": False,
            "unknown_pool": "tier",
            "feed_forward": "swiglu",
            "attention_gate": True,
        },
        "value_readout": {"kind": "candidate_pool", "heads": 4},
    }


REFERENCE_ARCHITECTURE = {
    "relation_bias": False,
    "unknown_pool": "tier",
    "feed_forward": "gelu",
    "attention_gate": False,
}
_ARCHITECTURE_CHOICES = {
    "relation_bias": (False, True),
    "unknown_pool": ("tier", "player_conditioned", "seat_multihead"),
    "feed_forward": ("gelu", "swiglu"),
    "attention_gate": (False, True),
}
_OPTIONAL_ARCHITECTURE_CHOICES = {
    "value_residual": (False, True),
    "depth_readout": (False, True),
    "depth_attention": (False, True),
    "policy_gate": (False, True),
}


def _resolve_architecture(raw: Any) -> dict[str, Any]:
    required = set(REFERENCE_ARCHITECTURE)
    optional = set(_OPTIONAL_ARCHITECTURE_CHOICES)
    if not isinstance(raw, Mapping) or not required <= set(raw) <= required | optional:
        raise ValueError("EAT architecture fields do not match the contract")
    for field, choices in _ARCHITECTURE_CHOICES.items():
        value = raw[field]
        if not any(type(value) is type(choice) and value == choice for choice in choices):
            raise ValueError(f"architecture.{field} must be one of {list(choices)}")
    resolved = {field: raw[field] for field in REFERENCE_ARCHITECTURE}
    for field, choices in _OPTIONAL_ARCHITECTURE_CHOICES.items():
        if field not in raw:
            continue
        value = raw[field]
        if not any(type(value) is type(choice) and value == choice for choice in choices):
            raise ValueError(f"architecture.{field} must be one of {list(choices)}")
        if value:
            resolved[field] = value
    if resolved == REFERENCE_ARCHITECTURE:
        # Omitted for the reference, keeping its digests.
        raise ValueError("the reference architecture omits the architecture member")
    return resolved


POLICY_LAWS = ("leaf", "staged")


def policy_law(config: Mapping[str, Any]) -> str:
    return config.get("policy_law", "leaf")


def with_policy_law(config: Mapping[str, Any], law: str) -> dict[str, Any]:
    if law not in POLICY_LAWS:
        raise ValueError(f"policy law must be one of {list(POLICY_LAWS)}")
    resolved = {key: value for key, value in config.items() if key != "policy_law"}
    if law != "leaf":
        resolved["policy_law"] = law
    return resolve_eat_model_config(resolved)


# docs/specs/model-training.md#value-readout
VALUE_READOUT_KINDS = ("candidate_pool", "state_seat")


def value_readout(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """None for the state readout."""
    return config.get("value_readout")


def _resolve_value_readout(raw: Any, width: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or "kind" not in raw:
        raise ValueError("value_readout fields do not match the contract")
    kind = raw["kind"]
    if kind not in VALUE_READOUT_KINDS:
        raise ValueError(f"value_readout.kind must be one of {list(VALUE_READOUT_KINDS)}")
    if kind == "candidate_pool":
        if set(raw) != {"kind", "heads"}:
            raise ValueError("value_readout fields do not match the contract")
        heads = raw["heads"]
        if positive_int(heads, "value_readout.heads") > width:
            raise ValueError("value_readout.heads must be no wider than width")
        if width % heads:
            raise ValueError("width must be divisible by value_readout.heads")
        return {"kind": kind, "heads": heads}
    if set(raw) != {"kind", "queries"}:
        raise ValueError("value_readout fields do not match the contract")
    queries = uint(raw["queries"], 16, "value_readout.queries", positive=True)
    return {"kind": kind, "queries": queries}


def resolve_eat_model_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "contract",
        "width",
        "state_layers",
        "attention_heads",
        "feed_forward_width",
        "dropout",
    }
    optional = {"architecture", "policy_law", "value_readout", "action_context"}
    if not isinstance(raw, Mapping) or not fields <= set(raw) <= fields | optional:
        raise ValueError("EAT model configuration fields do not match the contract")
    if raw["contract"] != EAT_MODEL_CONTRACT:
        raise ValueError("unsupported EAT model contract")
    integer_fields = (
        "width",
        "state_layers",
        "attention_heads",
        "feed_forward_width",
    )
    for field in integer_fields:
        uint(raw[field], 16, field, positive=True)
    if raw["width"] % raw["attention_heads"] != 0:
        raise ValueError("width must be divisible by attention_heads")
    dropout = raw["dropout"]
    if finite(dropout, "dropout", nonnegative=True) >= 1.0:
        raise ValueError("dropout must be finite in [0, 1)")
    resolved = {
        "contract": raw["contract"],
        "width": raw["width"],
        "state_layers": raw["state_layers"],
        "attention_heads": raw["attention_heads"],
        "feed_forward_width": raw["feed_forward_width"],
        "dropout": float(dropout),
    }
    if "architecture" in raw:
        resolved["architecture"] = _resolve_architecture(raw["architecture"])
    if "policy_law" in raw:
        # Omitted for the leaf law, keeping its digests.
        if raw["policy_law"] != "staged":
            raise ValueError("policy_law is staged; the leaf law omits the member")
        resolved["policy_law"] = "staged"
    if "value_readout" in raw:
        resolved["value_readout"] = _resolve_value_readout(raw["value_readout"], raw["width"])
    if "action_context" in raw:
        resolved["action_context"] = _resolve_action_context(raw["action_context"], raw["width"])
    return resolved


def action_context(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """docs/specs/model-training.md#action-context"""
    return config.get("action_context")


def _resolve_action_context(raw: Any, width: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != {"heads"}:
        raise ValueError("action_context fields do not match the contract")
    heads = uint(raw["heads"], 16, "action_context.heads", positive=True)
    if width % heads != 0:
        raise ValueError("width must be divisible by action_context.heads")
    return {"heads": heads}


# Not carried by native tensor specs.
_INTERFACE_ANNOTATIONS = {
    "entity_masks": {"true_means": "present"},
    "action_masks": {"true_means": "legal"},
    "eligible_nobles": {"true_means": "eligible"},
    "wdl_logits": {"class_order": list(WDL_CLASS_ORDER)},
}


def _tensor_declarations(specs: Sequence[tuple[Any, ...]]) -> list[dict[str, Any]]:
    """Native `(name, dtype, dims, symbols)`; symbols name dynamic dims."""
    return [
        {
            "name": name,
            "dtype": dtype,
            "shape": [symbol or dim for dim, symbol in zip(dims, symbols, strict=True)],
            **_INTERFACE_ANNOTATIONS.get(name, {}),
        }
        for name, dtype, dims, symbols in specs
    ]


def eat_interface() -> dict[str, Any]:
    return {
        "contract": EAT_ONNX_INTERFACE,
        "feature_contract": EAT_INPUT_CONTRACT,
        "inputs": _tensor_declarations(bindings.EAT_ONNX_INPUT_SPECS),
        "outputs": _tensor_declarations(bindings.ONNX_OUTPUT_SPECS),
        "candidate_alignment": "action_keys remain ordered metadata outside the neural network",
        "value_scalar": "softmax(wdl_logits)[win] - softmax(wdl_logits)[loss]",
        "target_reference": "entity_reference_indices[..., 0] names a market or own-reserve card row, or the tier summary row a blind reservation draws from",
    }

__all__ = [
    "EAT_CHECKPOINT_CONTRACT", "EAT_MODEL_CONTRACT", "POLICY_LAWS",
    "REFERENCE_ARCHITECTURE", "VALUE_READOUT_KINDS", "default_eat_model_config",
    "eat_interface", "reference_eat_model_config", "policy_law", "resolve_eat_model_config", "value_readout",
    "with_policy_law",
]
