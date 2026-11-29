"""Turn-end monitor lifecycle shared by the paid remote-resource hooks (Colab, Kaggle, Runpod, Vast.ai).

A turn that ran a matching shell command arms one check at its stop. The check probes the
provider; when the probe finds live resources (or fails), the agent is asked to finalize,
but only for a set holding something this conversation's previous check had not observed.
A resource that finishes is not news; one that ends and reappears is; an empty probe resets.

Adapters:
- Per-call hook (Claude Code, Codex): `--record-activity` with the PreToolUse payload on
  stdin, then the bare script with the Stop payload on stdin; prints a block decision.
- Stop-only adapters (OMP, Pi): `--prompt [--session-id ID] COMMAND...`; prints the prompt text.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PROBE_FAILED = "probe-failed"


@dataclass(frozen=True)
class Observation:
    """What a probe saw: report text for the agent and stable keys for the live resources."""

    report: str
    keys: frozenset[str]


@dataclass
class ProviderCli:
    """A provider CLI that probes run outside the project environment, so a stale or mid-edit
    native build cannot fail or stall them."""

    argv: tuple[str, ...]
    timeout_seconds: float

    @classmethod
    def group(cls, group: str, executable: str, timeout_seconds: float) -> ProviderCli:
        """Run from only its dependency group; `--frozen` never rewrites `uv.lock`."""
        return cls(("uv", "run", "--frozen", "--only-group", group, executable), timeout_seconds)

    @classmethod
    def tool(cls, requirement: str, timeout_seconds: float) -> ProviderCli:
        """Run as an isolated, version-pinned uv tool (`NAME@VERSION`), for a CLI whose exact
        dependency pins must not constrain the project lock."""
        return cls(("uvx", requirement), timeout_seconds)

    @property
    def display(self) -> str:
        return shlex.join(self.argv)

    def run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [*self.argv, *args],
            capture_output=True,
            check=False,
            cwd=REPO,
            stdin=subprocess.DEVNULL,
            text=True,
            timeout=self.timeout_seconds,
        )

    def failure(self, args: Sequence[str], error: Exception | subprocess.CompletedProcess[str]) -> str:
        command = f"`{shlex.join((*self.argv, *args))}`"
        if isinstance(error, subprocess.TimeoutExpired):
            return f"{command} timed out after {self.timeout_seconds:g}s."
        if isinstance(error, Exception):
            return f"{command} could not start: {error}"
        detail = (error.stderr or error.stdout).strip()
        return f"{command} failed (exit {error.returncode}):\n{detail}"

    def call(self, *args: str) -> subprocess.CompletedProcess[str] | Observation:
        """Run the CLI; a failure to start or a nonzero exit becomes a probe-failed observation."""
        try:
            result = self.run(*args)
        except (OSError, subprocess.TimeoutExpired) as error:
            return Observation(self.failure(args, error), frozenset({PROBE_FAILED}))
        if result.returncode != 0:
            return Observation(self.failure(args, result), frozenset({PROBE_FAILED}))
        return result


@dataclass(frozen=True)
class ResourceMonitor:
    state_dir: Path
    is_activity: Callable[[str], bool]
    probe: Callable[[], Observation | None]
    prompt: str  # Template with one `{report}` field.

    def _path(self, session_id: str, suffix: str = "") -> Path:
        return self.state_dir / (hashlib.sha256(session_id.encode()).hexdigest() + suffix)

    @staticmethod
    def _session_id(payload: dict[str, Any]) -> str | None:
        session_id = payload.get("session_id")
        return session_id if isinstance(session_id, str) and session_id else None

    def _has_unreported(self, session_id: str | None, keys: frozenset[str]) -> bool:
        """Store `keys` as the observed set; return whether any is new since the last check."""
        if session_id is None:
            return bool(keys)
        path = self._path(session_id, ".observed")
        try:
            previous = set(json.loads(path.read_text()))
        except (FileNotFoundError, ValueError, TypeError):
            previous = set()
        if keys:
            self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(descriptor, "w") as file:
                json.dump(sorted(keys), file)
        else:
            path.unlink(missing_ok=True)
        return not keys <= previous

    def check(self, session_id: str | None) -> str | None:
        """Probe and return the finalize prompt, or None when nothing new is live."""
        observation = self.probe() or Observation("", frozenset())
        if not self._has_unreported(session_id, observation.keys):
            return None
        return self.prompt.format(report=observation.report)

    def record_activity(self, payload: dict[str, Any]) -> None:
        tool_input = payload.get("tool_input")
        session_id = self._session_id(payload)
        if payload.get("tool_name") != "Bash" or not isinstance(tool_input, dict) or session_id is None:
            return
        command = tool_input.get("command")
        if isinstance(command, str) and self.is_activity(command):
            self.state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._path(session_id).touch(mode=0o600)

    def stop_hook_response(self, payload: dict[str, Any]) -> dict[str, str] | None:
        session_id = self._session_id(payload)
        if session_id is None:
            return None
        try:
            self._path(session_id).unlink()
        except FileNotFoundError:
            return None
        if payload.get("stop_hook_active") is True:
            return None
        prompt = self.check(session_id)
        return None if prompt is None else {"decision": "block", "reason": prompt}

    def main(self, argv: Sequence[str] | None = None) -> None:
        args = list(sys.argv[1:] if argv is None else argv)
        if args == ["--record-activity"]:
            self.record_activity(json.load(sys.stdin))
            return
        if args[:1] == ["--prompt"]:
            commands, session_id = args[1:], None
            if commands[:1] == ["--session-id"]:
                session_id, commands = commands[1] or None, commands[2:]
            if any(self.is_activity(command) for command in commands):
                prompt = self.check(session_id)
                if prompt is not None:
                    print(prompt)
            return
        response = self.stop_hook_response(json.load(sys.stdin))
        if response is not None:
            json.dump(response, sys.stdout)
