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
# Native limits of the integer networks (`kNnueMaxWidth`, `kNnueMaxHidden`).
_MAX_WIDTH = 2048
_MAX_HIDDEN = 256
_SEAT_OFFSETS = range(2, 5)


def _count(value: Any, maximum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be an integer in [1, {maximum}]")
    return value


def _seat_offsets(value: Any) -> int:
    if isinstance(value, bool) or value not in _SEAT_OFFSETS:
        raise ValueError("seat_offsets must be 2, 3 or 4")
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
        "seat_offsets": _seat_offsets(raw["seat_offsets"]),
        "value": {
            "width": _count(value["width"], _MAX_WIDTH, "value width"),
            "hidden": [_count(width, _MAX_HIDDEN, "value hidden width") for width in hidden],
        },
        "policy": {"width": _count(policy["width"], _MAX_WIDTH, "policy width")},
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
    return {"contract": raw["contract"], "seat_offsets": _seat_offsets(raw["seat_offsets"])}


__all__ = [
    "NNUE_MODEL_CONTRACT",
    "nnue_features",
    "resolve_nnue_features",
    "resolve_nnue_model_config",
]
