"""Injected CLI responses; no live SDK or session verification."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/colab"))
import session  # noqa: E402


def _completed(returncode: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


class FakeRunner:
    def __init__(self, expectations: list[tuple[Sequence[str], object]]) -> None:
        self._expectations = list(expectations)
        self.calls: list[list[str]] = []

    def __call__(self, argv: Sequence[str]) -> subprocess.CompletedProcess:
        self.calls.append(list(argv))
        assert self._expectations, f"unexpected extra invocation: {list(argv)}"
        expected_argv, outcome = self._expectations.pop(0)
        assert list(argv) == list(expected_argv), f"expected {list(expected_argv)}, got {list(argv)}"
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def assert_exhausted(self) -> None:
        assert not self._expectations, f"expected further calls: {self._expectations}"


UV_COLAB = [
    "uv",
    "run",
    "--isolated",
    "--frozen",
    "--project",
    str(ROOT),
    "--only-group",
    "colab",
    "--python",
    "3.12",
]
CLI_PREFIX = [*UV_COLAB, "colab"]


class FakeScriptRunner:
    def __init__(self, outcomes: list[subprocess.CompletedProcess]) -> None:
        self._outcomes = list(outcomes)
        self.scripts: list[str] = []

    def __call__(self, argv: Sequence[str], script: str) -> subprocess.CompletedProcess:
        assert list(argv) == [*UV_COLAB, "python", "-"]
        self.scripts.append(script)
        return self._outcomes.pop(0)


@pytest.mark.parametrize("gpu", ["A100", "a100", " A100 "])
def test_ensure_rejects_a100_before_any_allocation(gpu: str) -> None:
    runner = FakeRunner([])
    with pytest.raises(session.CreationRefused, match="A100 is disabled"):
        session.ensure("sml-paid", gpu=gpu, runner=runner)
    assert runner.calls == []


def test_successful_output_containing_404_is_not_replayed() -> None:
    argv = [*CLI_PREFIX, "exec", "--session", "sml-markov-prod-f"]
    runner = FakeRunner([(argv, _completed(0, stdout="processed item 404"))])

    result = session.run(
        ["exec", "--session", "sml-markov-prod-f"],
        session="sml-markov-prod-f",
        retry=False,
        runner=runner,
    )

    assert result.outcome is session.Outcome.OK
    assert result.stdout == "processed item 404"
    runner.assert_exhausted()


def test_poll_does_not_execute_when_expected_endpoint_is_absent() -> None:
    endpoint = "gpu-gone"
    script_runner = FakeScriptRunner(
        [_completed(0, stdout=json.dumps({"status": "gone", "name": "sml-paid", "endpoint": endpoint}))]
    )
    runner = FakeRunner([])

    result = session.poll(
        "sml-paid", "job.py", timeout=30, endpoint=endpoint, runner=runner, script_runner=script_runner
    )

    assert result.outcome is session.Outcome.LOST
    runner.assert_exhausted()


def test_poll_refuses_a_cell_that_would_hold_a_long_job_before_touching_the_vm() -> None:
    runner = FakeRunner([])
    script_runner = FakeScriptRunner([])

    with pytest.raises(ValueError, match="detached"):
        session.poll(
            "sml-paid", "job.py", timeout=session.MAX_EXEC_SECONDS + 1, endpoint="gpu-paid",
            runner=runner, script_runner=script_runner,
        )

    assert script_runner.scripts == []
    runner.assert_exhausted()


def test_poll_refuses_live_name_bound_to_another_endpoint() -> None:
    endpoint = "gpu-original"
    script_runner = FakeScriptRunner(
        [
            _completed(
                0,
                stdout=json.dumps(
                    {
                        "status": "name_conflict",
                        "name": "sml-paid",
                        "endpoint": endpoint,
                        "bound_endpoint": "gpu-replacement",
                    }
                ),
            )
        ]
    )
    runner = FakeRunner([])

    with pytest.raises(RuntimeError, match="gpu-replacement"):
        session.poll(
            "sml-paid", "job.py", timeout=30, endpoint=endpoint, runner=runner, script_runner=script_runner
        )

    runner.assert_exhausted()


def test_poll_reconciles_exact_endpoint_after_local_timeout() -> None:
    endpoint = "gpu-paid-a100"
    alive = _completed(0, stdout=json.dumps({"status": "alive", "name": "sml-paid", "endpoint": endpoint}))
    script_runner = FakeScriptRunner([alive, alive])

    def timeout_runner(argv):
        raise subprocess.TimeoutExpired(argv, 45, output=b"partial \xff", stderr=b"busy")

    result = session.poll(
        "sml-paid", "job.py", timeout=30, endpoint=endpoint, runner=timeout_runner, script_runner=script_runner
    )

    assert result.outcome is session.Outcome.RETRY_FAILED
    assert json.loads(json.dumps(result.to_dict()))["stdout"] == "partial \ufffd"
    assert len(script_runner.scripts) == 2


@pytest.mark.parametrize("failure", ["401", "404", "timeout"])
@pytest.mark.parametrize("alive_after", [True, False])
def test_named_poll_reconciles_original_endpoint_without_replaying(failure: str, alive_after: bool) -> None:
    endpoint = "gpu-paid-l4"
    exec_argv = [*CLI_PREFIX, "exec", "--session", "sml-paid", "--file", "job.py", "--timeout", "30"]
    failed = (
        subprocess.TimeoutExpired(exec_argv, 45)
        if failure == "timeout"
        else _completed(1, stderr=f"Session 'sml-paid' appears to be lost ({failure}). Cleaning up.")
    )
    runner = FakeRunner([
        ([*CLI_PREFIX, "sessions"], _completed(0, stdout=f"[sml-paid] {endpoint} | Hardware: L4\n")),
        (exec_argv, failed),
    ])
    script_runner = FakeScriptRunner([
        _completed(0, stdout=json.dumps({"status": "alive", "name": "sml-paid", "endpoint": endpoint})),
        _completed(0, stdout=json.dumps({
            "status": "alive" if alive_after else "gone", "name": "sml-paid", "endpoint": endpoint,
        })),
    ])

    result = session.poll("sml-paid", "job.py", timeout=30, runner=runner, script_runner=script_runner)

    assert result.outcome is (session.Outcome.RETRY_FAILED if alive_after else session.Outcome.LOST)
    assert result.returncode == (124 if failure == "timeout" and alive_after else 1)
    runner.assert_exhausted()
    assert not script_runner._outcomes


def test_named_poll_requires_explicit_adoption_of_an_orphan() -> None:
    runner = FakeRunner([
        ([*CLI_PREFIX, "sessions"], _completed(0, stdout="[?] gpu-other | Hardware: L4\n")),
    ])
    with pytest.raises(RuntimeError, match="session.py adopt sml-paid"):
        session.poll("sml-paid", "job.py", timeout=30, runner=runner)
    runner.assert_exhausted()


def test_ensure_reuses_expected_endpoint_and_never_allocates_replacement() -> None:
    endpoint = "gpu-original"
    script_runner = FakeScriptRunner(
        [_completed(0, stdout=json.dumps({"status": "alive", "name": "sml-paid", "endpoint": endpoint}))]
    )
    runner = FakeRunner([])

    record = session.ensure(
        "sml-paid", gpu="L4", endpoint=endpoint, runner=runner, script_runner=script_runner
    )

    assert record.endpoint == endpoint
    runner.assert_exhausted()


def test_ensure_fails_when_expected_endpoint_is_gone() -> None:
    endpoint = "gpu-original"
    script_runner = FakeScriptRunner(
        [_completed(0, stdout=json.dumps({"status": "gone", "name": "sml-paid", "endpoint": endpoint}))]
    )

    with pytest.raises(session.AllocationGone):
        session.ensure("sml-paid", gpu="L4", endpoint=endpoint, script_runner=script_runner)


def test_sessions_recognizes_authoritative_empty_after_pruning():
    stdout = "[colab] Pruned 1 stale local session(s).\n[colab] No active sessions found on server.\n"
    assert session.sessions(runner=FakeRunner([([*CLI_PREFIX, "sessions"], _completed(0, stdout))])) == []


@pytest.mark.parametrize("stdout", ["", "No sessions", "[camp-a] gpu-a | Hardware: L4\ntruncated row"])
def test_unrecognized_session_list_cannot_prove_absence(stdout):
    call = ([*CLI_PREFIX, "sessions"], _completed(0, stdout))
    with pytest.raises(RuntimeError, match="unrecognized colab sessions output"):
        session.sessions(runner=FakeRunner([call]))
    assert session._try_list(FakeRunner([call])) is None


def test_update_banner_is_not_a_session_or_proof_of_absence():
    banner = ("\n[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)\n"
              "[colab] Run 'colab update' to update.\n"
              '[colab] To silence this check, set "enable_update_check": false in ~/.config/colab-cli/settings.json\n\n')
    assert session.parse_session_listing(banner) is None
    assert session.parse_session_listing(banner + "[colab] No active sessions found on server.") == []
    assert session.parse_session_listing(banner + "[busy] gpu-a | Hardware: L4")[0].name == "busy"


def test_sessions_parses_real_line_format_and_unknown_fields() -> None:
    listing = (
        "[sml-paid] gpu-a100 | Hardware: A100 | Shape: Standard | Variant: GPU | Zone: us-east1-b\n"
    )
    runner = FakeRunner([([*CLI_PREFIX, "sessions"], _completed(0, stdout=listing))])

    records = session.sessions(runner=runner)

    assert records[0].endpoint == "gpu-a100"
    assert records[0].fields["Zone"] == "us-east1-b"


@pytest.fixture
def isolated_creation_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(session, "_CREATION_LOCK_PATH", tmp_path / "creation.lock")
    monkeypatch.setattr(session, "_PENDING_CREATION_PATH", tmp_path / "pending-creation.json")
    monkeypatch.setenv("SML_COLAB_MAX_ALLOCATIONS", "2")
    return tmp_path / "pending-creation.json"


def test_ensure_creates_beside_live_assignments_below_the_limit_and_refuses_at_it(
    isolated_creation_state: Path,
) -> None:
    other = "[camp-a] gpu-a | Hardware: A100\n"
    created = FakeRunner(
        [
            ([*CLI_PREFIX, "sessions"], _completed(0, stdout=other)),
            ([*CLI_PREFIX, "new", "--session", "camp-b", "--gpu", "L4"], _completed(0)),
            ([*CLI_PREFIX, "sessions"], _completed(0, stdout=other + "[camp-b] gpu-b | Hardware: A100\n")),
        ]
    )

    record = session.ensure("camp-b", gpu="L4", runner=created)

    created.assert_exhausted()
    assert record.endpoint == "gpu-b"
    assert not isolated_creation_state.exists()

    full = FakeRunner([([*CLI_PREFIX, "sessions"], _completed(0, stdout=other + "[?] gpu-orphan | Hardware: A100\n"))])
    with pytest.raises(session.CreationRefused, match="SML_COLAB_MAX_ALLOCATIONS is 2"):
        session.ensure("camp-c", gpu="L4", runner=full)
    full.assert_exhausted()


def test_a_failed_creation_is_named_for_its_campaign_before_the_next_creation(
    isolated_creation_state: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "[camp-b] gpu-b | Hardware: A100\n"
    failed = FakeRunner(
        [
            ([*CLI_PREFIX, "sessions"], _completed(0, stdout=other)),
            ([*CLI_PREFIX, "new", "--session", "camp-a", "--gpu", "L4"], _completed(1, stderr="Service Unavailable")),
        ]
    )
    with pytest.raises(RuntimeError, match="Service Unavailable"):
        session.ensure("camp-a", gpu="L4", runner=failed)
    assert isolated_creation_state.exists()

    monkeypatch.setattr(session, "creation_running", lambda name: False)
    bound: list[tuple[str, str]] = []

    def script_runner(argv, script):
        bound.append((script.split("target_name = ")[1].split("\n")[0], script.split("target_endpoint = ")[1].split("\n")[0]))
        return _completed(0, stdout=json.dumps({"status": "alive", "name": "camp-a", "endpoint": "gpu-a"}))

    following = FakeRunner(
        [
            ([*CLI_PREFIX, "sessions"], _completed(0, stdout=other + "[?] gpu-a | Hardware: A100\n")),
            ([*CLI_PREFIX, "sessions"], _completed(0, stdout=other + "[camp-a] gpu-a | Hardware: A100\n")),
        ]
    )
    with pytest.raises(session.CreationRefused, match="2 assignments are live"):
        session.ensure("camp-c", gpu="L4", runner=following, script_runner=script_runner)

    following.assert_exhausted()
    assert bound == [("'camp-a'", "'gpu-a'")]
    assert not isolated_creation_state.exists()


def test_a_server_session_limit_refusal_allocates_nothing_and_leaves_no_pending_creation(
    isolated_creation_state: Path,
) -> None:
    other = "[camp-a] gpu-a | Hardware: L4\n"
    refused = FakeRunner(
        [
            ([*CLI_PREFIX, "sessions"], _completed(0, stdout=other)),
            (
                [*CLI_PREFIX, "new", "--session", "camp-b", "--gpu", "L4"],
                _completed(1, stderr="Allocation refused (precondition failed): too many active sessions"),
            ),
        ]
    )

    with pytest.raises(session.CreationRefused, match="too many active sessions"):
        session.ensure("camp-b", gpu="L4", runner=refused)

    refused.assert_exhausted()
    assert not isolated_creation_state.exists()



@pytest.mark.parametrize(
    ("running", "listing", "match"),
    [
        (True, "", "still running"),
        (False, "[?] gpu-x | Hardware: A100\n[?] gpu-y | Hardware: A100\n", "cannot be attributed"),
    ],
)
def test_an_unresolvable_pending_creation_blocks_creation_and_is_retained(
    isolated_creation_state: Path, monkeypatch: pytest.MonkeyPatch, running: bool, listing: str, match: str,
) -> None:
    session._write_pending_creation("camp-a", [])
    monkeypatch.setattr(session, "creation_running", lambda name: running)
    runner = FakeRunner([] if running else [([*CLI_PREFIX, "sessions"], _completed(0, stdout=listing))])

    with pytest.raises(session.CreationRefused, match=match):
        session.ensure("camp-c", gpu="L4", runner=runner)

    runner.assert_exhausted()
    assert isolated_creation_state.exists()
