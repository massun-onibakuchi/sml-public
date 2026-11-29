"""The NNUE-form model configuration and the prepared features it reads, without importing
the training stack (docs/specs/nnue.md#fitting)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from splendor_ai import bindings
from splendor_ai.artifacts.scalars import closed

# The float value and policy networks one learner fits jointly; their integer forms are the
# native `sml-nnue-value-v1` and `sml-nnue-policy-v1`.
NNUE_MODEL_CONTRACT = "sml-nnue-policy-value-v1"


def _count(value: Any, maximum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return value


def resolve_seat_offsets(value: Any, name: str = "seat_offsets") -> int:
    """A row layout's seat offsets: a seat count the native row layout supports."""
    offsets = bindings.NNUE_SEAT_OFFSETS
    if isinstance(value, bool) or value not in offsets:
        raise ValueError(f"{name} must be an integer in [{offsets.start}, {offsets.stop - 1}]")
    return value


def resolve_nnue_model_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """`{contract, seat_offsets, value: {width, hidden: [h1, h2]}, policy: {width}}`: the
    row layout's seat offsets (the most seats a decision may have) and each network's
    shape."""
    closed(raw, {"contract", "seat_offsets", "value", "policy"}, "NNUE model configuration")
    if raw["contract"] != NNUE_MODEL_CONTRACT:
        raise ValueError("unsupported NNUE model contract")
    value = closed(raw["value"], {"width", "hidden"}, "NNUE value network")
    policy = closed(raw["policy"], {"width"}, "NNUE policy network")
    hidden = value["hidden"]
    if not isinstance(hidden, list) or len(hidden) != 2:
        raise ValueError("NNUE value hidden must hold two layer widths")
    return {
        "contract": NNUE_MODEL_CONTRACT,
        "seat_offsets": resolve_seat_offsets(raw["seat_offsets"]),
        "value": {
            "width": _count(value["width"], bindings.NNUE_MAX_WIDTH, "value width"),
            "hidden": [
                _count(width, bindings.NNUE_MAX_HIDDEN, "value hidden width") for width in hidden
            ],
        },
        "policy": {"width": _count(policy["width"], bindings.NNUE_MAX_WIDTH, "policy width")},
    }


def nnue_features(config: Mapping[str, Any]) -> dict[str, Any]:
    """The prepared features a model of `config` reads: the choice rows of its layout,
    whose state rows the frames index."""
    return {"contract": bindings.NNUE_CHOICE_ROW_CONTRACT, "seat_offsets": config["seat_offsets"]}


def resolve_nnue_features(raw: Any) -> dict[str, Any]:
    """A prepared-feature declaration of NNUE rows, `{contract, seat_offsets}`."""
    closed(raw, {"contract", "seat_offsets"}, "NNUE features")
    if raw["contract"] != bindings.NNUE_CHOICE_ROW_CONTRACT:
        raise ValueError("unsupported NNUE feature contract")
    return {"contract": raw["contract"], "seat_offsets": resolve_seat_offsets(raw["seat_offsets"])}


__all__ = [
    "NNUE_MODEL_CONTRACT",
    "nnue_features",
    "resolve_nnue_features",
    "resolve_nnue_model_config",
    "resolve_seat_offsets",
]
