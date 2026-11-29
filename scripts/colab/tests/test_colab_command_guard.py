"""Tests for the repository hook that blocks unsafe raw Colab commands."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / ".agents/hooks/colab-command-guard.py"


def _module():
    spec = importlib.util.spec_from_file_location("colab_command_guard", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


guard = _module()


@pytest.mark.parametrize(
    ("command", "subcommand"),
    [
        ("colab exec -s sml -f job.py", "exec"),
        ("uv run colab exec -s sml -f job.py", "exec"),
        ("uv run --group colab colab new -s sml --gpu A100", "new"),
        ("uv run -- colab run job.py", "run"),
        ("rtk proxy uv run --group colab colab exec -s sml -f job.py", "exec"),
        ("FOO=1 uv run colab exec -s sml -f job.py", "exec"),
        ("cd /tmp && uv run colab exec -s sml -f job.py", "exec"),
        ("uv run colab upload local.bin /content/local.bin -s sml", "upload"),
        ("uv run colab download /content/out.tar.zst . -s sml", "download"),
    ],
)
def test_protected_raw_colab_commands_are_detected(command: str, subcommand: str) -> None:
    assert guard.protected_colab_subcommand(command) == subcommand


@pytest.mark.parametrize(
    "command",
    [
        "uv run python scripts/colab/session.py ensure sml --gpu A100",
        "uv run python scripts/colab/session.py exec-file sml job.py --timeout 600",
        "uv run colab sessions",
        "uv run colab status -s sml",
        "uv run python scripts/colab/transport.py stage repo.tar.gz repo/abc.tar.gz",
        "echo 'colab exec -s sml -f job.py'",
    ],
)
def test_non_bypassing_commands_are_allowed(command: str) -> None:
    assert guard.protected_colab_subcommand(command) is None


def test_pre_tool_hook_denies_with_session_wrapper_replacement() -> None:
    response = guard.guard_hook_response(
        {"tool_name": "Bash", "tool_input": {"command": "uv run colab exec -s sml -f job.py"}}
    )

    assert response is not None
    output = response["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    assert "scripts/colab/session.py" in output["permissionDecisionReason"]
