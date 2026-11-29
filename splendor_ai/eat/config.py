"""Canonical model configuration and inference interface, independent of PyTorch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from splendor_ai import bindings
from splendor_ai.eat.layout import EAT_INPUT_CONTRACT, EAT_ONNX_INTERFACE, WDL_CLASS_ORDER

EAT_MODEL_CONTRACT = bindings.EAT_MODEL_CONTRACT
EAT_CHECKPOINT_CONTRACT = "sml-eat-checkpoint-v5"
def default_eat_model_config() -> dict[str, Any]:
    return {
        "contract": EAT_MODEL_CONTRACT,
        "width": 128,
        "state_layers": 3,
        "attention_heads": 4,
        "feed_forward_width": 512,
        "dropout": 0.0,
    }


# The reference architecture: a configuration without an `architecture` member builds it.
REFERENCE_ARCHITECTURE = {
    "relation_bias": False,
    "unknown_pool": "tier",
    "feed_forward": "gelu",
    "attention_gate": False,
}
_ARCHITECTURE_CHOICES = {
    "relation_bias": (False, True),
    "unknown_pool": ("tier", "player_conditioned"),
    "feed_forward": ("gelu", "swiglu"),
    "attention_gate": (False, True),
}


def _resolve_architecture(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != set(REFERENCE_ARCHITECTURE):
        raise ValueError("EAT architecture fields do not match the contract")
    for field, choices in _ARCHITECTURE_CHOICES.items():
        value = raw[field]
        if not any(type(value) is type(choice) and value == choice for choice in choices):
            raise ValueError(f"architecture.{field} must be one of {list(choices)}")
    resolved = {field: raw[field] for field in REFERENCE_ARCHITECTURE}
    if resolved == REFERENCE_ARCHITECTURE:
        # One spelling per network: the reference omits the member, so configurations and
        # digests of every reference artifact stay what they were.
        raise ValueError("the reference architecture omits the architecture member")
    return resolved


# How the network's leaf scores become its policy (docs/specs/model-training.md#policy-law):
# the leaf softmax, or the action tree's staged law. A configuration without a
# `policy_law` member has the leaf law.
POLICY_LAWS = ("leaf", "staged")


def policy_law(config: Mapping[str, Any]) -> str:
    """The policy law of a resolved model configuration."""
    return config.get("policy_law", "leaf")


def with_policy_law(config: Mapping[str, Any], law: str) -> dict[str, Any]:
    """`config` with policy law `law`, in its one spelling."""
    if law not in POLICY_LAWS:
        raise ValueError(f"policy law must be one of {list(POLICY_LAWS)}")
    resolved = {key: value for key, value in config.items() if key != "policy_law"}
    if law != "leaf":
        resolved["policy_law"] = law
    return resolve_eat_model_config(resolved)


# How the network reads its WDL (docs/specs/model-training.md#value-readout): absent, a
# learned query over the encoded state alone; `candidate_pool`, that readout beside a
# value-owned pooling of the candidates' scorer features in `heads` heads.
VALUE_READOUT_KINDS = ("candidate_pool",)


def value_readout(config: Mapping[str, Any]) -> dict[str, Any] | None:
    """The candidate-pool readout of a resolved configuration, or None for the state readout."""
    return config.get("value_readout")


def _resolve_value_readout(raw: Any, width: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != {"kind", "heads"}:
        raise ValueError("value_readout fields do not match the contract")
    if raw["kind"] not in VALUE_READOUT_KINDS:
        raise ValueError(f"value_readout.kind must be one of {list(VALUE_READOUT_KINDS)}")
    heads = raw["heads"]
    if isinstance(heads, bool) or not isinstance(heads, int) or not 0 < heads <= width:
        raise ValueError("value_readout.heads must be a positive integer no wider than width")
    if width % heads:
        raise ValueError("width must be divisible by value_readout.heads")
    return {"kind": raw["kind"], "heads": heads}


def resolve_eat_model_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "contract",
        "width",
        "state_layers",
        "attention_heads",
        "feed_forward_width",
        "dropout",
    }
    optional = {"architecture", "policy_law", "value_readout"}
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
        value = raw[field]
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 < value < 1 << 16
        ):
            raise ValueError(f"{field} must be a positive uint16")
    if raw["width"] % raw["attention_heads"] != 0:
        raise ValueError("width must be divisible by attention_heads")
    dropout = raw["dropout"]
    if (
        isinstance(dropout, bool)
        or not isinstance(dropout, (int, float))
        or not 0.0 <= dropout < 1.0
    ):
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
        # One spelling per network: the leaf law omits the member, so configurations and
        # digests of every leaf-law artifact stay what they were.
        if raw["policy_law"] != "staged":
            raise ValueError("policy_law is staged; the leaf law omits the member")
        resolved["policy_law"] = "staged"
    if "value_readout" in raw:
        resolved["value_readout"] = _resolve_value_readout(raw["value_readout"], raw["width"])
    return resolved


# What a true mask or a class index means: interface annotations the native tensor
# specs do not carry.
_INTERFACE_ANNOTATIONS = {
    "entity_masks": {"true_means": "present"},
    "action_masks": {"true_means": "legal"},
    "eligible_nobles": {"true_means": "eligible"},
    "wdl_logits": {"class_order": list(WDL_CLASS_ORDER)},
}


def _tensor_declarations(specs: Sequence[tuple[Any, ...]]) -> list[dict[str, Any]]:
    """The native `(name, dtype, dims, symbols)` specs; a symbol names a dynamic dim."""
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
    "eat_interface", "policy_law", "resolve_eat_model_config", "value_readout",
    "with_policy_law",
]
