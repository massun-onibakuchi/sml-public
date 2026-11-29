"""Resolve search configurations independently of episode and artifact drivers.

The resolvers own the closed JSON shape and its scalar types; the native validators own
the semantics (budgets, ranges, allocations, proof limits, playout-cap shrinkage).
"""

from __future__ import annotations

from typing import Any, Mapping

from splendor_ai.bindings import GUMBEL_CONTRACT, PUCT_CONTRACT
from splendor_ai.bindings._cppsml import _validate_playout_cap, _validate_search
from splendor_ai.artifacts.scalars import closed, finite, uint


def resolve_proof(raw: Any) -> dict[str, int] | None:
    """The shape of an optional endgame-proof object shared by the search contracts and the
    raw arena policy; its owner's native validator checks its values."""
    if raw is None:
        return None
    closed(raw, {"horizon_turns", "root_node_budget", "entry_node_budget"}, "search proof")
    return {
        name: uint(raw[name], 32, f"proof.{name}")
        for name in ("horizon_turns", "root_node_budget", "entry_node_budget")
    }


def _cleanup(raw: Any, name: str) -> dict[str, int] | None:
    if raw is None:
        return None
    closed(raw, {"minimum_visits", "additional_simulations"}, name)
    return {
        "minimum_visits": uint(raw["minimum_visits"], 32, "cleanup.minimum_visits"),
        "additional_simulations": uint(
            raw["additional_simulations"], 32, "cleanup.additional_simulations"
        ),
    }


def _resolve_shape(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("search must be an object")
    contract = raw.get("contract")
    if contract == GUMBEL_CONTRACT:
        closed(
            raw,
            {
                "contract",
                "simulation_budget",
                "max_considered_candidates",
                "improvement_scale",
                "reuse_tree",
                "model_simulations",
                "proof",
            },
            "Gumbel search",
        )
        if not isinstance(raw["reuse_tree"], bool):
            raise ValueError("search reuse_tree must be boolean")
        return {
            "contract": contract,
            "simulation_budget": uint(raw["simulation_budget"], 32, "simulation_budget"),
            "max_considered_candidates": uint(
                raw["max_considered_candidates"], 16, "max_considered_candidates"
            ),
            "improvement_scale": finite(raw["improvement_scale"], "improvement_scale"),
            "reuse_tree": raw["reuse_tree"],
            "model_simulations": uint(raw["model_simulations"], 32, "model_simulations"),
            "proof": resolve_proof(raw["proof"]),
        }
    if contract == PUCT_CONTRACT:
        # Optional opening schedule; the resolved request always records it explicitly.
        raw = {"prior_opening": None, **raw}
        closed(
            raw,
            {
                "contract",
                "simulation_budget",
                "c_puct",
                "prior_temperature",
                "prior_opening",
                "fpu_reduction",
                "root_noise",
                "move_selection",
                "reuse_tree",
                "cleanup",
                "model_simulations",
                "proof",
            },
            "PUCT search",
        )
        if not isinstance(raw["reuse_tree"], bool):
            raise ValueError("search reuse_tree must be boolean")
        root_noise = raw["root_noise"]
        if root_noise is not None:
            closed(root_noise, {"alpha", "epsilon"}, "PUCT root noise")
            root_noise = {
                "alpha": finite(root_noise["alpha"], "root_noise.alpha"),
                "epsilon": finite(root_noise["epsilon"], "root_noise.epsilon"),
            }
        prior_opening = raw["prior_opening"]
        if prior_opening is not None:
            closed(prior_opening, {"before_game_ply", "temperature"}, "PUCT prior opening")
            prior_opening = {
                "before_game_ply": uint(prior_opening["before_game_ply"], 32, "prior_opening.before_game_ply"),
                "temperature": finite(prior_opening["temperature"], "prior_opening.temperature"),
            }
        move_selection = raw["move_selection"]
        closed(move_selection, {"temperature", "opening"}, "PUCT move selection")
        opening = move_selection["opening"]
        if opening is not None:
            closed(opening, {"turns", "temperature"}, "PUCT opening")
            opening = {
                "turns": uint(opening["turns"], 32, "opening.turns"),
                "temperature": finite(opening["temperature"], "opening.temperature"),
            }
        return {
            "contract": contract,
            "simulation_budget": uint(raw["simulation_budget"], 32, "simulation_budget"),
            "c_puct": finite(raw["c_puct"], "c_puct"),
            "prior_temperature": finite(raw["prior_temperature"], "prior_temperature"),
            "prior_opening": prior_opening,
            "fpu_reduction": finite(raw["fpu_reduction"], "fpu_reduction"),
            "root_noise": root_noise,
            "move_selection": {
                "temperature": finite(
                    move_selection["temperature"], "move_selection.temperature"
                ),
                "opening": opening,
            },
            "reuse_tree": raw["reuse_tree"],
            "cleanup": _cleanup(raw["cleanup"], "PUCT CLEANUP allocation"),
            "model_simulations": uint(raw["model_simulations"], 32, "model_simulations"),
            "proof": resolve_proof(raw["proof"]),
        }
    raise ValueError("unsupported search contract")


def resolve_search(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return one exact resolved search object."""
    resolved = _resolve_shape(raw)
    _validate_search(resolved)
    return resolved


def resolve_playout_cap(
    raw: Mapping[str, Any] | None, search: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Resolve a self-play playout cap against its already resolved full search: a fast
    search shrinking the full one (native `validate_playout_cap`)."""
    if raw is None:
        return None
    closed(raw, {"full_search_probability", "fast_search"}, "playout cap")
    fast = raw["fast_search"]
    closed(fast, {"simulation_budget", "model_simulations", "cleanup"}, "fast search")
    resolved = {
        "full_search_probability": finite(
            raw["full_search_probability"], "full_search_probability"
        ),
        "fast_search": {
            "simulation_budget": uint(fast["simulation_budget"], 32, "fast simulation_budget"),
            "model_simulations": uint(fast["model_simulations"], 32, "fast model_simulations"),
            "cleanup": _cleanup(fast["cleanup"], "fast CLEANUP allocation"),
        },
    }
    _validate_playout_cap(resolved, dict(search))
    return resolved


def require_deterministic_puct(search: Mapping[str, Any]) -> None:
    """Require clean PUCT moves from an already resolved evaluation search."""
    if search["contract"] == PUCT_CONTRACT and (
        search["root_noise"] is not None
        or search["move_selection"] != {"temperature": 0.0, "opening": None}
    ):
        raise ValueError("evaluation PUCT must use clean deterministic selection")


__all__ = ["require_deterministic_puct", "resolve_playout_cap", "resolve_proof", "resolve_search"]
