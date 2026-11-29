"""Turn-end lifecycle contracts shared by the Colab and Kaggle monitors."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from resource_monitor import Observation, ResourceMonitor

PAYLOAD = {
    "session_id": "conversation-a",
    "tool_name": "Bash",
    "tool_input": {"command": "provider launch"},
}


class Provider:
    """A fake provider whose live resources the test sets directly."""

    def __init__(self, state_dir: Path) -> None:
        self.live: tuple[str, ...] = ()
        self.monitor = ResourceMonitor(
            state_dir=state_dir,
            is_activity=lambda command: command.startswith("provider "),
            probe=self.probe,
            prompt="FINALIZE\n{report}",
        )

    def probe(self) -> Observation | None:
        if not self.live:
            return None
        return Observation("\n".join(self.live), frozenset(self.live))

    def turn(self, payload: dict = PAYLOAD) -> str | None:
        """One agent turn that ran a provider command; return the injected prompt, if any."""
        self.monitor.record_activity(payload)
        response = self.monitor.stop_hook_response(payload)
        return None if response is None else response["reason"]


@pytest.fixture
def provider(tmp_path: Path) -> Provider:
    return Provider(tmp_path / "state")


def test_check_needs_activity_and_skips_reentry(provider: Provider) -> None:
    provider.live = ("a",)
    assert provider.monitor.stop_hook_response(PAYLOAD) is None
    provider.monitor.record_activity({**PAYLOAD, "tool_input": {"command": "cat provider.md"}})
    assert provider.monitor.stop_hook_response(PAYLOAD) is None
    provider.monitor.record_activity(PAYLOAD)
    assert provider.monitor.stop_hook_response({**PAYLOAD, "stop_hook_active": True}) is None
    assert provider.monitor.stop_hook_response(PAYLOAD) is None


def test_nothing_live_stays_silent(provider: Provider) -> None:
    assert provider.turn() is None


def test_each_resource_is_reported_once_per_conversation(provider: Provider) -> None:
    provider.live = ("a",)
    assert provider.turn() == "FINALIZE\na"
    assert provider.turn() is None  # Same live resource on a later turn: already reported.
    provider.live = ("a", "b")
    assert provider.turn() is not None
    provider.live = ("b",)
    assert provider.turn() is None  # A resource finishing is not news.
    provider.live = ("a", "b")
    assert provider.turn() is not None  # One that left and came back is new again.
    assert provider.turn({**PAYLOAD, "session_id": "conversation-b"}) is not None
    provider.live = ()
    assert provider.turn() is None
    provider.live = ("a",)
    assert provider.turn() is not None  # An empty check resets the memory.


def test_stop_only_adapter_entrypoint(provider: Provider, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    provider.live = ("a",)

    def prompt(*args: str) -> str:
        provider.monitor.main(["--prompt", *args])
        return capsys.readouterr().out

    assert prompt("--session-id", "omp-1", "cat provider.md") == ""
    assert prompt("--session-id", "omp-1", "provider launch") == "FINALIZE\na\n"
    assert prompt("--session-id", "omp-1", "provider status") == ""
    assert prompt("--session-id", "", "provider status") != ""  # No id, no memory.

    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(PAYLOAD)))
    provider.monitor.main(["--record-activity"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({**PAYLOAD, "session_id": "claude-1"})))
    provider.monitor.main([])
    assert capsys.readouterr().out == ""  # Activity was recorded for conversation-a only.
