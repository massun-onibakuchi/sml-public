"""Search resolvers; native code (`cppsml::parse_search_config`) owns shapes and semantics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from splendor_ai.bindings import PUCT_CONTRACT
from splendor_ai.bindings._cppsml import _resolve_belief, _resolve_playout_cap, _resolve_proof, _resolve_search


def resolve_proof(raw: Any) -> dict[str, int] | None:
    """Null or a canonical endgame-proof object; values are checked natively."""
    return _resolve_proof(raw)


def parse_world_leaf_calibration(text: str) -> dict[str, float]:
    """Operator CLI spelling: SCALE,BIAS, SCALE,BIAS,TWO_PLUS_BIAS,PROGRESS_BIAS, or the path of a
    `calibrate-world-leaves` report (`.json`)."""
    if text.endswith(".json"):
        report = json.loads(Path(text).read_bytes())
        result = {"scale": float(report["scale"]), "bias": float(report["bias"])}
        for key in ("two_plus_bias", "progress_bias"):
            if key in report and float(report[key]) != 0.0:
                result[key] = float(report[key])
        return result
    parts = [float(item) for item in text.split(",")]
    if len(parts) == 2:
        return {"scale": parts[0], "bias": parts[1]}
    if len(parts) == 4:
        result = {"scale": parts[0], "bias": parts[1]}
        if parts[2] != 0.0:
            result["two_plus_bias"] = parts[2]
        if parts[3] != 0.0:
            result["progress_bias"] = parts[3]
        return result
    raise ValueError("world_leaf_calibration expects SCALE,BIAS or SCALE,BIAS,TWO_PLUS_BIAS,PROGRESS_BIAS")


def resolve_search(raw: Mapping[str, Any]) -> dict[str, Any]:
    return _resolve_search(raw)


def resolve_playout_cap(
    raw: Mapping[str, Any] | None, search: Mapping[str, Any]
) -> dict[str, Any] | None:
    """A fast search shrinking the resolved full one."""
    return _resolve_playout_cap(raw, search)


def resolve_search_belief(raw: Mapping[str, Any] | None) -> dict[str, float] | None:
    """Null or a belief per docs/specs/search.md#belief-tracking; checked natively."""
    return _resolve_belief(raw)


def require_deterministic_puct(search: Mapping[str, Any]) -> None:
    if search["contract"] == PUCT_CONTRACT and (
        search["root_noise"] is not None
        or search["move_selection"] != {"temperature": 0.0, "opening": None}
    ):
        raise ValueError("evaluation PUCT must use clean deterministic selection")


__all__ = ["parse_world_leaf_calibration", "require_deterministic_puct", "resolve_playout_cap", "resolve_proof", "resolve_search",
           "resolve_search_belief"]
