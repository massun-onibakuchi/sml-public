"""Closed arena requests and timed-arena clocks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from splendor_ai.artifacts.scalars import closed, finite, json_uint, uint
from splendor_ai.bindings import PLAYER_COUNT
from splendor_ai.bindings._cppsml import (
    _resolve_time_allocation,
    _validate_clocked_policy,
    _validate_simulated_time,
    _validate_time_control,
)
from splendor_ai.policies.evaluation import resolve_evaluation_policy
from splendor_ai.policies.search import resolve_search
from splendor_ai.starts.states import resolve_start_source

# Player A: seat and score perspective.
EVALUATION_ROLES = tuple(f"player_{chr(ord('a') + seat)}" for seat in range(PLAYER_COUNT))
PROMOTION_ROLES = (
    "challenger",
    "incumbent",
    *(f"incumbent_{seat}" for seat in range(2, PLAYER_COUNT)),
)
_REQUEST_FIELDS = {"max_game_plies", "start_source", "search", "arena_root", "pair_count"}
_EVALUATION_REQUEST_FIELDS = {
    "max_game_plies",
    "start_source",
    *EVALUATION_ROLES,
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
        **{role: resolve_evaluation_policy(request[role]) for role in EVALUATION_ROLES},
    }


def _resolve_arena_time_control(value: Any) -> dict[str, Any]:
    """`turn`/`bank` `milliseconds`, equal for all players, each with its own `allocation`;
    `simulated`: per-work costs, `None` for host time."""
    closed(value, _TIME_CONTROL_FIELDS, "arena time control")
    if value["kind"] not in _TIME_CONTROL_KINDS:
        raise ValueError("arena time control kind must be turn or bank")
    milliseconds = uint(value["milliseconds"], 32, "milliseconds")
    _validate_time_control(value["kind"], (milliseconds,) * PLAYER_COUNT)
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
            role: _resolve_time_allocation(value["allocation"][role])
            for role in EVALUATION_ROLES
        },
    }


def resolve_timed_arena_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Players must be able to play on the clock (searches run open-ended)."""
    closed(request, _TIMED_REQUEST_FIELDS, "timed arena request")
    resolved = {
        **resolve_evaluation_arena_request(
            {name: request[name] for name in _EVALUATION_REQUEST_FIELDS}
        ),
        "time_control": _resolve_arena_time_control(request["time_control"]),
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
    "resolve_evaluation_arena_request",
    "resolve_timed_arena_request",
]
