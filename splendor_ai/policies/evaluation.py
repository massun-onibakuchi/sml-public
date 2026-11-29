"""Closed evaluation policies: rule policies, and a model's raw or searched policy over
any published actor. This module owns the envelope (contract, model reference, raw
selection and exploration); native parsers own the searches, proofs and rule policies
within, and the native player validator their combination."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from splendor_ai.artifacts.kinds import ACTOR_KINDS
from splendor_ai.artifacts.scalars import artifact_ref, closed, finite
from splendor_ai.bindings import RAW_POLICY_CONTRACT, SEARCH_POLICY_CONTRACT
from splendor_ai.bindings._cppsml import _validate_policy
from splendor_ai.policies.rule import RULE_POLICY_CONTRACTS, resolve_rule_policy
from splendor_ai.policies.search import resolve_proof, resolve_search

if TYPE_CHECKING:
    from splendor_ai.actors.published import PublishedActor

# The policies a published actor plays; every other evaluation policy is a rule policy.
MODEL_POLICY_CONTRACTS = frozenset({SEARCH_POLICY_CONTRACT, RAW_POLICY_CONTRACT})


def resolve_evaluation_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve one closed policy used only for evaluation arenas: a rule policy by its
    resolver, a model policy's JSON shape here and its semantics by the native player
    validator (searches by their resolver). A model policy's actor is of any family."""
    if not isinstance(policy, Mapping):
        raise ValueError("arena policy must be an object")
    contract = policy.get("contract")
    if contract in RULE_POLICY_CONTRACTS:
        return resolve_rule_policy(policy)
    if contract == SEARCH_POLICY_CONTRACT:
        closed(policy, {"contract", "model", "search"}, "arena search policy")
        return {
            "contract": contract,
            "model": artifact_ref(policy["model"], ACTOR_KINDS, "arena model"),
            "search": resolve_search(policy["search"]),
        }
    if contract != RAW_POLICY_CONTRACT:
        raise ValueError("unsupported arena policy contract")
    closed(policy, {"contract", "model", "selection", "exploration", "proof"}, "raw policy")
    if not isinstance(policy["selection"], str):
        raise ValueError("raw selection must be a string")
    resolved = {
        "contract": contract,
        "model": artifact_ref(policy["model"], ACTOR_KINDS, "arena model"),
        "selection": policy["selection"],
        "exploration": resolve_exploration(policy["exploration"]),
        "proof": resolve_proof(policy["proof"]),
    }
    _validate_policy(resolved)
    return resolved


def resolve_stage_reference(raw: Any, name: str = "reference") -> dict[str, Any]:
    """The declared stage reference `{null_share}`: the null move's share of the take family,
    or null for an ordinary gain. Its range is the native validator's or its owner's."""
    closed(raw, {"null_share"}, name)
    share = raw["null_share"]
    return {"null_share": None if share is None else finite(share, f"{name}.null_share")}


def resolve_exploration(raw: Any) -> dict[str, Any] | None:
    """A raw policy's exploration mixture: a positive floor of the exploration law, the
    product measure of its declared stage reference (zero is spelled null); the native
    player checks the floor's bound and the reference."""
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
    """A model's raw arena player, optionally sampling a training exploration mixture or,
    when greedy, consulting the sure-win solver before its decoder."""
    return {
        "contract": RAW_POLICY_CONTRACT,
        "model": model.artifact_ref,
        "selection": selection,
        "exploration": resolve_exploration(exploration),
        "proof": resolve_proof(proof),
    }


__all__ = [
    "MODEL_POLICY_CONTRACTS",
    "raw_policy",
    "resolve_evaluation_policy",
    "resolve_exploration",
    "resolve_stage_reference",
]
