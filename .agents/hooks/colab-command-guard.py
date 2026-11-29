#!/usr/bin/env python3
"""Block agent shell calls that bypass the guarded Colab session wrapper."""

from __future__ import annotations

import json
import re
import shlex
import sys
from typing import Any

_PROTECTED_SUBCOMMANDS = frozenset({"new", "exec", "run", "upload", "download"})
_SHELL_BOUNDARY = re.compile(r"[;&|()\n]")
_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*\Z")

_REPLACEMENT = (
    "Use the session wrapper to enforce allocation limits and bind commands to the expected endpoint. "
    "Use `uv run python scripts/colab/session.py ensure NAME ...` and "
    "`uv run python scripts/colab/session.py exec-file NAME SCRIPT --timeout SECONDS` instead. "
    "Bulk transfer is blocked as well: contents-API transfers share the proxy token and the "
    "in-VM fileshim with `colab exec`, so a transfer failure is misreported as session loss. "
    "Stage bytes through Cloud Storage with `uv run python scripts/colab/transport.py` instead."
)


def _strip_shell_prefix(tokens: list[str]) -> list[str]:
    tokens = list(tokens)
    while tokens and _ASSIGNMENT.fullmatch(tokens[0]):
        tokens.pop(0)
    if tokens[:1] == ["env"]:
        tokens.pop(0)
        while tokens and (_ASSIGNMENT.fullmatch(tokens[0]) or tokens[0].startswith("-")):
            tokens.pop(0)
    if tokens[:1] == ["rtk"]:
        tokens.pop(0)
        if tokens[:1] == ["proxy"]:
            tokens.pop(0)
    return tokens


def protected_colab_subcommand(command: str) -> str | None:
    """Return a raw protected `colab` subcommand, including `uv run` forms."""
    for segment in _SHELL_BOUNDARY.split(command):
        try:
            tokens = _strip_shell_prefix(shlex.split(segment))
        except ValueError:
            continue
        if len(tokens) >= 2 and tokens[0] == "colab" and tokens[1] in _PROTECTED_SUBCOMMANDS:
            return tokens[1]
        if len(tokens) >= 3 and tokens[0] == "uv" and tokens[1] == "run":
            # `uv run --group colab colab exec ...` contains `colab` once as
            # an option value and once as the executable, so match only a
            # `colab` token immediately followed by a protected subcommand.
            for index in range(2, len(tokens) - 1):
                if tokens[index] == "colab" and tokens[index + 1] in _PROTECTED_SUBCOMMANDS:
                    return tokens[index + 1]
    return None


def block_reason(command: str) -> str | None:
    subcommand = protected_colab_subcommand(command)
    if subcommand is not None:
        return f"Blocked raw `colab {subcommand}`. {_REPLACEMENT}"


def guard_hook_response(payload: dict[str, Any]) -> dict[str, object] | None:
    if payload.get("tool_name") not in {"Bash", "bash"}:
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    command = tool_input.get("command")
    if not isinstance(command, str):
        return None
    reason = block_reason(command)
    if reason is None:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "--command":
        if (reason := block_reason(sys.argv[2])) is not None:
            print(reason)
        return

    response = guard_hook_response(json.load(sys.stdin))
    if response is not None:
        json.dump(response, sys.stdout)


if __name__ == "__main__":
    main()
