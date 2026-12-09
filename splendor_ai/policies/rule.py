"""Rule-policy resolvers: `cppsml::parse_rule_policy` owns shapes, docs/specs/rule-policy.md
semantics.
"""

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
from splendor_ai.bindings._cppsml import _resolve_rule_policy

RULE_POLICY_CONTRACTS = frozenset({
    RANDOM_POLICY_CONTRACT,
    TEACHER_POLICY_CONTRACT,
    POINT_RUSH_POLICY_CONTRACT,
    RESERVE_ANCHOR_POLICY_CONTRACT,
    OPPONENT_DENIAL_POLICY_CONTRACT,
})


def resolve_teacher(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The only rule policy supplying supervised targets."""
    return _resolve_rule_policy(raw, teacher=True)


def resolve_rule_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    return _resolve_rule_policy(policy)


__all__ = ["RULE_POLICY_CONTRACTS", "resolve_rule_policy", "resolve_teacher"]
