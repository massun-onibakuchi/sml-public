"""Closed evaluation policies; this module owns the envelope, native code the rest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from splendor_ai.artifacts.kinds import ACTOR_KINDS
from splendor_ai.artifacts.scalars import artifact_ref, closed, finite
from splendor_ai.bindings import RAW_POLICY_CONTRACT, SEARCH_POLICY_CONTRACT
from splendor_ai.bindings._cppsml import _validate_policy
from splendor_ai.policies.rule import RULE_POLICY_CONTRACTS, resolve_rule_policy
from splendor_ai.policies.search import resolve_proof, resolve_search, resolve_search_belief

if TYPE_CHECKING:
    from splendor_ai.actors.published import PublishedActor

# Actor-played policies; all others are rule policies.
MODEL_POLICY_CONTRACTS = frozenset({SEARCH_POLICY_CONTRACT, RAW_POLICY_CONTRACT})


def resolve_evaluation_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(policy, Mapping):
        raise ValueError("arena policy must be an object")
    contract = policy.get("contract")
    if contract in RULE_POLICY_CONTRACTS:
        return resolve_rule_policy(policy)
    if contract == SEARCH_POLICY_CONTRACT:
        # Optional belief (docs/specs/search.md#belief-tracking); the uniform prior omits it.
        believes = isinstance(policy, Mapping) and "belief" in policy
        closed(policy, {"contract", "model", "search"} | ({"belief"} if believes else set()),
               "arena search policy")
        resolved = {
            "contract": contract,
            "model": artifact_ref(policy["model"], ACTOR_KINDS, "arena model"),
            "search": resolve_search(policy["search"]),
        }
        if believes:
            resolved["belief"] = resolve_search_belief(policy["belief"])
        return resolved
    if contract != RAW_POLICY_CONTRACT:
        raise ValueError("unsupported arena policy contract")
    closed(policy, {"contract", "model", "selection", "exploration", "proof"}, "raw policy")
    if not isinstance(policy["selection"], str):
        raise ValueError("raw selection must be a string")
    resolved = {
        "contract": contract,
        "model": artifact_ref(policy["model"], ACTOR_KINDS, "arena model"),
        "selection": policy["selection"],
        "exploration": _resolve_exploration(policy["exploration"]),
        "proof": resolve_proof(policy["proof"]),
    }
    _validate_policy(resolved)
    return resolved


def resolve_stage_reference(raw: Any, name: str = "reference") -> dict[str, Any]:
    """`{null_share}`: the null move's share of the take family, or null."""
    closed(raw, {"null_share"}, name)
    share = raw["null_share"]
    return {"null_share": None if share is None else finite(share, f"{name}.null_share")}


def _resolve_exploration(raw: Any) -> dict[str, Any] | None:
    """Positive exploration floor and stage reference (zero spelled null); bounds are native."""
    if raw is None:
        return None
    closed(raw, {"floor", "reference"}, "exploration")
    return {
        "floor": finite(raw["floor"], "exploration.floor", positive=True),
        "reference": resolve_stage_reference(raw["reference"], "exploration.reference"),
    }


def raw_policy(
    model: PublishedActor, selection: str = "sampled",
    exploration: Mapping[str, Any] | None = None,
    proof: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Greedy play consults the sure-win solver first."""
    return {
        "contract": RAW_POLICY_CONTRACT,
        "model": model.artifact_ref,
        "selection": selection,
        "exploration": _resolve_exploration(exploration),
        "proof": resolve_proof(proof),
    }


__all__ = [
    "MODEL_POLICY_CONTRACTS",
    "raw_policy",
    "resolve_evaluation_policy",
    "resolve_stage_reference",
]
