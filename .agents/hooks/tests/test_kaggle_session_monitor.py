from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
HOOK = ROOT / ".agents/hooks/kaggle-session-monitor.py"
SPEC = importlib.util.spec_from_file_location("kaggle_session_monitor", HOOK)
assert SPEC is not None and SPEC.loader is not None
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)

NOW = datetime(2026, 11, 13, 12, 0, tzinfo=timezone.utc)
WARNING = "Warning: Looks like you're using an outdated `kaggle` version\n"


def fake_kaggle(monkeypatch: pytest.MonkeyPatch, kernels: list[dict], statuses: dict[str, str]) -> list[str]:
    asked: list[str] = []

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        if args[:2] == ("kernels", "list"):
            return subprocess.CompletedProcess(args, 0, WARNING + json.dumps(kernels), "")
        ref = args[2]
        asked.append(ref)
        return subprocess.CompletedProcess(args, 0, f'{WARNING}{ref} has status "KernelWorkerStatus.{statuses[ref]}"\n', "")

    monkeypatch.setattr(monitor.CLI, "run", run)
    return asked


def kernel(ref: str, started: str) -> dict:
    return {"ref": ref, "title": ref, "author": "a", "lastRunTime": started, "totalVotes": 0}


@pytest.mark.parametrize(
    "command",
    [
        "kaggle kernels push -p job",
        "scripts/kaggle/kaggle kernels push -p job",
        "$R/scripts/kaggle/kaggle kernels status owner/job",
        "uv run --project $R --locked --python 3.12 --group kaggle kaggle kernels push -p kernel",
        "rtk uv run --no-sync --group kaggle kaggle kernels list",
        "cd repo && uv run kaggle kernels status owner/job",
        "echo ready\nkaggle kernels list",
        "(kaggle kernels list)",
    ],
)
def test_kaggle_cli_invocations_arm(command: str) -> None:
    assert monitor.is_kaggle_activity(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo kaggle kernels push",
        "cat docs/kaggle.md",
        "kaggle-other kernels list",
        "uv run --group kaggle python scripts/kaggle/prepare.py",
    ],
)
def test_mentions_of_kaggle_do_not_arm(command: str) -> None:
    assert not monitor.is_kaggle_activity(command)


def test_probe_runs_the_repo_wrapper() -> None:
    wrapper = ROOT / "scripts/kaggle/kaggle"
    assert monitor.CLI.argv == (str(wrapper),)
    assert os.access(wrapper, os.X_OK)


def test_finished_runs_stay_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_kaggle(
        monkeypatch,
        [kernel("me/a", "2026-11-13T11:00:00"), kernel("me/b", "2026-11-13T02:00:00")],
        {"me/a": "COMPLETE", "me/b": "ERROR"},
    )
    assert monitor.run_probe(NOW) is None


def test_unfinished_runs_are_reported_and_stale_runs_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = fake_kaggle(
        monkeypatch,
        [
            kernel("me/running", "2026-11-13T11:30:00.123000"),
            kernel("me/done", "2026-11-13T10:00:00"),
            kernel("me/stale", "2026-11-11T05:53:03.720000"),
        ],
        {"me/running": "RUNNING", "me/done": "COMPLETE"},
    )
    probe = monitor.run_probe(NOW)
    assert probe is not None
    report, keys = probe.report, probe.keys
    assert "me/running: RUNNING" in report
    assert "me/done" not in report
    assert keys == {"me/running"}
    assert sorted(asked) == ["me/done", "me/running"]


def test_failed_listing_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        monitor.CLI, "run", lambda *args: subprocess.CompletedProcess(args, 1, "", "401 Unauthorized")
    )
    probe = monitor.run_probe(NOW)
    assert probe is not None and "401 Unauthorized" in probe.report
