"""Closed arena requests: promotion and evaluation matchups, and the clock a timed arena
plays on. Resolvers own the JSON shapes and scalar types; the native validators own the
values."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from splendor_ai.artifacts.scalars import closed, finite, json_uint, uint
from splendor_ai.bindings._cppsml import (
    _default_time_allocation,
    _validate_clocked_policy,
    _validate_simulated_time,
    _validate_time_allocation,
    _validate_time_control,
)
from splendor_ai.policies.evaluation import resolve_evaluation_policy
from splendor_ai.policies.search import resolve_search
from splendor_ai.starts.states import resolve_start_source

# Evidence names its first player, the seat and score perspective, and its opponent.
EVALUATION_ROLES = ("player_a", "player_b")
PROMOTION_ROLES = ("challenger", "incumbent")
_REQUEST_FIELDS = {"max_game_plies", "start_source", "search", "arena_root", "pair_count"}
_EVALUATION_REQUEST_FIELDS = {
    "max_game_plies",
    "start_source",
    "player_a",
    "player_b",
    "arena_root",
    "pair_count",
}
_TIMED_REQUEST_FIELDS = _EVALUATION_REQUEST_FIELDS | {"time_control"}
_TIME_CONTROL_KINDS = ("turn", "bank")
_TIME_CONTROL_FIELDS = {"kind", "milliseconds", "simulated", "allocation"}
_SIMULATED_TIME_FIELDS = {
    "simulation_microseconds",
    "evaluation_microseconds",
    "call_microseconds",
}


def _arena_request_scalars(request: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "max_game_plies": uint(
            request["max_game_plies"], 32, "max_game_plies", positive=True
        ),
        "start_source": resolve_start_source(request["start_source"]),
        "arena_root": json_uint(request["arena_root"], 64, "arena_root"),
        "pair_count": json_uint(request["pair_count"], 64, "pair_count", positive=True),
    }


def resolve_evaluation_arena_request(request: Mapping[str, Any]) -> dict[str, Any]:
    closed(request, _EVALUATION_REQUEST_FIELDS, "evaluation arena request")
    return {
        **_arena_request_scalars(request),
        "player_a": resolve_evaluation_policy(request["player_a"]),
        "player_b": resolve_evaluation_policy(request["player_b"]),
    }


def resolve_time_allocation(value: Any) -> dict[str, Any]:
    """How a player spends its clock (versus spec, time allocation): `None` is the
    default allocation, which every board plays. Its values are the native allocation's
    to check."""
    default = _default_time_allocation()
    if value is None:
        return default
    closed(value, set(default), "time allocation")
    resolved = {
        name: None
        if name == "settle_after" and value[name] is None
        else finite(value[name], name)
        for name in default
    }
    _validate_time_allocation(resolved)
    return resolved


def resolve_arena_time_control(value: Any) -> dict[str, Any]:
    """A time-controlled arena's clock: `turn` gives each of a player's turns, `bank` its
    whole game, `milliseconds`; both players get the same allowance and each its own
    `allocation` of it. `simulated` charges a search its work instead of the host's time:
    a cost per completed simulation, per evaluator row and per evaluator call, or `None`
    for the host's time. The values are the native clock's to check."""
    closed(value, _TIME_CONTROL_FIELDS, "arena time control")
    if value["kind"] not in _TIME_CONTROL_KINDS:
        raise ValueError("arena time control kind must be turn or bank")
    milliseconds = uint(value["milliseconds"], 32, "milliseconds")
    _validate_time_control(value["kind"], (milliseconds, milliseconds))
    simulated = value["simulated"]
    if simulated is not None:
        closed(simulated, _SIMULATED_TIME_FIELDS, "simulated time")
        simulated = {name: finite(simulated[name], name) for name in sorted(simulated)}
        _validate_simulated_time(simulated)
    closed(value["allocation"], set(EVALUATION_ROLES), "arena time allocation")
    return {
        "kind": value["kind"],
        "milliseconds": milliseconds,
        "simulated": simulated,
        "allocation": {
            role: resolve_time_allocation(value["allocation"][role])
            for role in EVALUATION_ROLES
        },
    }


def resolve_timed_arena_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """An evaluation arena request played on the clock: its players must be able to play
    under it (searched players search open-ended)."""
    closed(request, _TIMED_REQUEST_FIELDS, "timed arena request")
    resolved = {
        **resolve_evaluation_arena_request(
            {name: request[name] for name in _EVALUATION_REQUEST_FIELDS}
        ),
        "time_control": resolve_arena_time_control(request["time_control"]),
    }
    for role in EVALUATION_ROLES:
        _validate_clocked_policy(resolved[role])
    return resolved


def resolve_arena_request(request: Mapping[str, Any]) -> dict[str, Any]:
    closed(request, _REQUEST_FIELDS, "arena request")
    return {
        **_arena_request_scalars(request),
        "search": resolve_search(request["search"]),
    }


__all__ = [
    "EVALUATION_ROLES",
    "PROMOTION_ROLES",
    "resolve_arena_request",
    "resolve_arena_time_control",
    "resolve_evaluation_arena_request",
    "resolve_time_allocation",
    "resolve_timed_arena_request",
]
