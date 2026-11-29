"""Resolved rule-policy configurations: their closed JSON shapes here, their semantics by the
native rule-policy validator (docs/specs/rule-policy.md)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from splendor_ai.bindings import (
    OPPONENT_DENIAL_POLICY_CONTRACT,
    POINT_RUSH_POLICY_CONTRACT,
    RANDOM_POLICY_CONTRACT,
    RESERVE_ANCHOR_POLICY_CONTRACT,
    TEACHER_POLICY_CONTRACT,
)
from splendor_ai.bindings._cppsml import _validate_rule_policy
from splendor_ai.artifacts.scalars import closed, finite, uint

_TEACHER_INTEGERS = ("max_depth_plies", "root_top_k", "opponent_top_k", "self_continuation_top_k")
_TEACHER_REALS = (
    "depth2_opponent_scale",
    "depth3_self_weight",
    "prior_probability_floor",
    "output_temperature",
)
_TEMPERATURE_POLICIES = {
    POINT_RUSH_POLICY_CONTRACT: "point rush policy",
    RESERVE_ANCHOR_POLICY_CONTRACT: "reserve anchor policy",
}
RULE_POLICY_CONTRACTS = frozenset({
    RANDOM_POLICY_CONTRACT,
    TEACHER_POLICY_CONTRACT,
    POINT_RUSH_POLICY_CONTRACT,
    RESERVE_ANCHOR_POLICY_CONTRACT,
    OPPONENT_DENIAL_POLICY_CONTRACT,
})


def resolve_teacher(raw: Mapping[str, Any]) -> dict[str, Any]:
    """One exact resolved teacher configuration, the only rule policy that supplies
    supervised targets."""
    closed(raw, {"contract", *_TEACHER_INTEGERS, *_TEACHER_REALS}, "teacher configuration")
    if raw["contract"] != TEACHER_POLICY_CONTRACT:
        raise ValueError("unsupported teacher contract")
    resolved = {
        "contract": TEACHER_POLICY_CONTRACT,
        **{name: uint(raw[name], 32, name) for name in _TEACHER_INTEGERS},
        **{name: finite(raw[name], name) for name in _TEACHER_REALS},
    }
    _validate_rule_policy(resolved)
    return resolved


def resolve_rule_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    """One exact resolved rule-policy configuration of any rule contract."""
    if not isinstance(policy, Mapping):
        raise ValueError("rule policy must be an object")
    contract = policy.get("contract")
    if contract == TEACHER_POLICY_CONTRACT:
        return resolve_teacher(policy)
    if contract == RANDOM_POLICY_CONTRACT:
        closed(policy, {"contract"}, "uniform random policy")
        resolved: dict[str, Any] = {"contract": RANDOM_POLICY_CONTRACT}
    elif contract in _TEMPERATURE_POLICIES:
        closed(policy, {"contract", "output_temperature"}, _TEMPERATURE_POLICIES[contract])
        resolved = {
            "contract": contract,
            "output_temperature": finite(policy["output_temperature"], "output_temperature"),
        }
    elif contract == OPPONENT_DENIAL_POLICY_CONTRACT:
        closed(
            policy,
            {"contract", "opponent_profile", "output_temperature"},
            "opponent denial policy",
        )
        resolved = {
            "contract": contract,
            "opponent_profile": policy["opponent_profile"],
            "output_temperature": finite(policy["output_temperature"], "output_temperature"),
        }
    else:
        raise ValueError("unsupported rule policy contract")
    _validate_rule_policy(resolved)
    return resolved


__all__ = ["RULE_POLICY_CONTRACTS", "resolve_rule_policy", "resolve_teacher"]
