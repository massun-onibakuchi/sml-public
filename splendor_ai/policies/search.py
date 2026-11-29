"""Resolve search configurations independently of episode and artifact drivers.

The native parser owns each configuration's closed JSON shape and its canonical resolved
form, and the native validators own the semantics (budgets, ranges, allocations, proof
limits, playout-cap shrinkage); see `cppsml::parse_search_config`.
"""

from __future__ import annotations

from typing import Any, Mapping

from splendor_ai.bindings import PUCT_CONTRACT
from splendor_ai.bindings._cppsml import _resolve_playout_cap, _resolve_proof, _resolve_search


def resolve_proof(raw: Any) -> dict[str, int] | None:
    """Null, or the canonical shape of an endgame-proof object shared by the search
    contracts and the raw arena policy; its owner's native validator checks its values."""
    return _resolve_proof(raw)


def resolve_search(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and return one exact resolved search object."""
    return _resolve_search(raw)


def resolve_playout_cap(
    raw: Mapping[str, Any] | None, search: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Resolve a self-play playout cap against its already resolved full search: a fast
    search shrinking the full one (native `validate_playout_cap`)."""
    return _resolve_playout_cap(raw, search)


def require_deterministic_puct(search: Mapping[str, Any]) -> None:
    """Require clean PUCT moves from an already resolved evaluation search."""
    if search["contract"] == PUCT_CONTRACT and (
        search["root_noise"] is not None
        or search["move_selection"] != {"temperature": 0.0, "opening": None}
    ):
        raise ValueError("evaluation PUCT must use clean deterministic selection")


__all__ = ["require_deterministic_puct", "resolve_playout_cap", "resolve_proof", "resolve_search"]
