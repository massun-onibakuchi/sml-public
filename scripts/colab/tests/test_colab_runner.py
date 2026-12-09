from __future__ import annotations

import contextlib
import io
import json
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "scripts/colab/runner.py"


def _module():
    spec = importlib.util.spec_from_file_location("colab_runner", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = _module()


@pytest.fixture(autouse=True)
def _isolated_creation_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.session, "_CREATION_LOCK_PATH", tmp_path / "creation.lock")
    monkeypatch.setattr(runner.session, "_PENDING_CREATION_PATH", tmp_path / "pending-creation.json")


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.value = start

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def _plan_payload(*, timeout_seconds: object = 600, **overrides: object) -> dict[str, object]:
    """Units without their own `timeout_seconds` take `timeout_seconds`."""
    payload: dict[str, object] = {
        "campaign_id": "camp-1",
        "session": {"gpu": "L4", "high_mem": False},
        "deadline_seconds": 3600,
        "inputs": [{"key": "inputs/data.bin", "path": "data/data.bin"}],
        "units": [{"unit_id": "u1", "commands": ["echo hi"], "outputs": "out"}],
    }
    payload.update(overrides)
    payload["units"] = [{"timeout_seconds": timeout_seconds, **unit} for unit in payload["units"]]
    return payload


def _plan(**overrides: object):
    return runner.Plan.from_json(_plan_payload(**overrides))


def test_output_key_derivation() -> None:
    assert _plan().units[0].output_key == "runs/camp-1/u1/outputs.tar.gz"


@pytest.mark.parametrize("key", ["../x", "a//b", "/x", "", "-x", None, 7])
def test_a_malformed_input_key_is_rejected_at_parse_time(key: object) -> None:
    """Validate before paid allocation: transport signs and stores plan keys."""
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(_plan_payload(inputs=[{"key": key, "path": "data/x"}]))


def test_parsed_keys_carry_their_validation() -> None:
    plan = _plan()

    assert isinstance(plan.inputs[0].key, runner.transport.ObjectKey)
    assert isinstance(plan.units[0].output_key, runner.transport.ObjectKey)


@pytest.mark.parametrize("gpu", ["A100", "a100", " A100 "])
def test_a100_plan_is_rejected(gpu: str) -> None:
    with pytest.raises(runner.PlanError, match="A100 is disabled"):
        _plan(session={"gpu": gpu})


@pytest.mark.parametrize("campaign_id", ["has/slash", "has.dot", "..", "", "has space", None])
def test_invalid_campaign_id_is_rejected(campaign_id: object) -> None:
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(_plan_payload(campaign_id=campaign_id))


@pytest.mark.parametrize("unit_id", ["has/slash", "..", ""])
def test_invalid_unit_id_is_rejected(unit_id: str) -> None:
    payload = _plan_payload(units=[{"unit_id": unit_id, "commands": ["a"], "outputs": "out"}])
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(payload)


def test_duplicate_unit_ids_are_rejected() -> None:
    payload = _plan_payload(
        units=[
            {"unit_id": "u1", "commands": ["a"], "outputs": "out1"},
            {"unit_id": "u1", "commands": ["b"], "outputs": "out2"},
        ]
    )
    with pytest.raises(runner.PlanError, match="distinct"):
        runner.Plan.from_json(payload)


def test_duplicate_input_paths_are_rejected() -> None:
    payload = _plan_payload(
        inputs=[
            {"key": "a", "path": "shared/x"},
            {"key": "b", "path": "shared/x"},
        ]
    )
    with pytest.raises(runner.PlanError, match="distinct"):
        runner.Plan.from_json(payload)


def test_empty_commands_are_rejected() -> None:
    payload = _plan_payload(units=[{"unit_id": "u1", "commands": [], "outputs": "out"}])
    with pytest.raises(runner.PlanError, match="command"):
        runner.Plan.from_json(payload)


def test_blank_command_is_rejected() -> None:
    payload = _plan_payload(units=[{"unit_id": "u1", "commands": ["  "], "outputs": "out"}])
    with pytest.raises(runner.PlanError, match="command"):
        runner.Plan.from_json(payload)


@pytest.mark.parametrize("path", ["/absolute/path", "../escape", "a/../b", "..", ".", ""])
def test_an_escaping_input_path_is_rejected(path: str) -> None:
    payload = _plan_payload(inputs=[{"key": "k", "path": path}])
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(payload)


@pytest.mark.parametrize("path", ["/absolute/out", "../escape", "out/.."])
def test_an_escaping_unit_output_is_rejected(path: str) -> None:
    payload = _plan_payload(units=[{"unit_id": "u1", "commands": ["a"], "outputs": path}])
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(payload)


@pytest.mark.parametrize("value", [0, -1, "60"])
def test_non_positive_numbers_are_rejected(value: object) -> None:
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(_plan_payload(deadline_seconds=value))
    with pytest.raises(runner.PlanError):
        runner.Plan.from_json(_plan_payload(timeout_seconds=value))


def test_a_deadline_shorter_than_one_unit_timeout_is_rejected() -> None:
    assert _plan(deadline_seconds=600, timeout_seconds=600).deadline_seconds == 600
    with pytest.raises(runner.PlanError, match="unit 'u1' timeout_seconds"):
        runner.Plan.from_json(_plan_payload(deadline_seconds=2400, timeout_seconds=2700))


def test_a_plan_with_no_units_is_rejected() -> None:
    with pytest.raises(runner.PlanError, match="at least one unit"):
        runner.Plan.from_json(_plan_payload(units=[]))


def test_pending_units_reports_only_unpublished_ids() -> None:
    plan = _plan(
        units=[
            {"unit_id": "u1", "commands": ["a"], "outputs": "out1"},
            {"unit_id": "u2", "commands": ["b"], "outputs": "out2"},
        ]
    )
    published = {plan.units[0].output_key}

    pending = runner.pending_units(plan, exists=lambda key: key in published)

    assert pending == ["u2"]


def test_allocate_writes_a_fresh_entry_anchored_to_the_given_clock(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    clock = FakeClock(100.0)

    entry = ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=clock)

    assert entry.allocated_at == 100.0
    assert entry.deadline_seconds == 60.0
    assert ledger.read() == entry


def test_allocate_resuming_the_same_session_and_campaign_keeps_the_original_deadline(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    first = ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=FakeClock(100.0))

    resumed = ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=999.0, now=FakeClock(500.0))

    assert resumed == first


def test_allocate_refuses_a_new_allocation_while_a_prior_entry_is_unreconciled(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="stale-session", campaign_id="stale-camp", deadline_seconds=60.0, now=FakeClock())

    with pytest.raises(runner.LedgerError, match="not been reconciled"):
        ledger.allocate(session_name="new-session", campaign_id="new-camp", deadline_seconds=60.0, now=FakeClock())


def test_allocate_proceeds_once_the_prior_entry_is_reconciled(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="stale-session", campaign_id="stale-camp", deadline_seconds=60.0, now=FakeClock())
    ledger.bind_endpoint("gpu-stale")
    ledger.reconcile(stop_allocation=lambda entry: None)

    entry = ledger.allocate(session_name="new-session", campaign_id="new-camp", deadline_seconds=30.0, now=FakeClock(5.0))

    assert entry.session_name == "new-session"
    assert entry.allocated_at == 5.0


def test_endpointless_prior_allocation_cannot_be_auto_reconciled(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="ambiguous", campaign_id="old", deadline_seconds=60.0, now=FakeClock())

    with pytest.raises(runner.LedgerError, match="no endpoint"):
        ledger.reconcile(stop_allocation=lambda entry: None)

    assert ledger.read() is not None


def test_operator_reconcile_releases_an_endpointless_entry_by_its_resolved_name(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="canary", campaign_id="canary", deadline_seconds=60.0, now=FakeClock())
    stops: list[tuple[str, str]] = []
    listing = [SimpleNamespace(name="other", endpoint="gpu-other")]

    def in_flight() -> None:
        raise runner.session.CreationRefused("`colab new` for session 'canary' is still running")

    def attempt(stop, resolve_pending=lambda: None) -> None:
        runner.reconcile(
            "canary", ledger=ledger, stop=stop, resolve_pending=resolve_pending, list_sessions=lambda: listing
        )

    with pytest.raises(runner.LedgerError, match="still running"):
        attempt(lambda *args: stops.append(args), resolve_pending=in_flight)
    assert ledger.read().endpoint is None and stops == []

    listing.append(SimpleNamespace(name="canary", endpoint="gpu-c"))

    def failing_stop(*args) -> None:
        raise RuntimeError("unassign failed")

    with pytest.raises(runner.LedgerError, match="unassign failed"):
        attempt(failing_stop)
    assert ledger.read().endpoint == "gpu-c" and not ledger.read().reconciled

    listing.pop()
    attempt(lambda *args: stops.append(args))

    assert stops == [("canary", "gpu-c")]
    assert ledger.read().reconciled


def test_release_supervisor_never_binds_a_replacement_allocated_mid_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=0.0, now=FakeClock(0.0))
    replacements: list[runner.LedgerEntry] = []

    def sessions_while_operator_restarts():
        # Operator restarts between watchdog read and binding.
        ledger.clear()
        replacements.append(
            ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=60.0, now=FakeClock(5.0))
        )
        return [SimpleNamespace(name="sml-paid", endpoint="gpu-old")]

    monkeypatch.setattr(runner.session, "sessions", sessions_while_operator_restarts)
    stops: list[tuple[str, str]] = []

    runner._release_at_persisted_deadline(
        ledger.path,
        "sml-paid",
        "camp",
        0.0,
        None,
        clock=FakeClock(),
        sleep=lambda seconds: None,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == []
    assert ledger.read() == replacements[0]


def test_release_supervisor_releases_while_the_controller_still_owns_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=0.0, now=FakeClock())
    monkeypatch.setattr(runner.session, "sessions", lambda: [SimpleNamespace(name="sml-paid", endpoint="gpu-late")])
    stops: list[tuple[str, str]] = []

    with ledger.locked():
        runner._release_at_persisted_deadline(
            ledger.path,
            "sml-paid",
            "camp",
            0.0,
            None,
            clock=FakeClock(),
            sleep=lambda seconds: None,
            stop=lambda name, endpoint: stops.append((name, endpoint)),
        )

    assert stops == [("sml-paid", "gpu-late")]
    assert ledger.read() is None



def test_a_reconciled_entry_of_the_same_campaign_starts_a_fresh_allocation(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=FakeClock(1.0))
    ledger.bind_endpoint("gpu-old")
    runner.reconcile("c", ledger=ledger, stop=lambda name, endpoint: None)

    entry = ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=FakeClock(50.0))

    assert entry.endpoint is None and entry.allocated_at == 50.0


def test_reconcile_is_a_no_op_when_nothing_is_pending(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    calls: list[runner.LedgerEntry] = []

    ledger.reconcile(stop_allocation=calls.append)

    assert calls == []


def test_expired_endpointless_resume_retains_unresolved_ledger(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=10.0, now=FakeClock())
    stops: list[tuple[str, str]] = []

    with pytest.raises(TimeoutError, match="deadline elapsed"):
        runner.execute(
            _plan(),
            **_dependencies(
                tmp_path,
                ledger=ledger,
                now=FakeClock(20.0),
                stop=lambda name, endpoint: stops.append((name, endpoint)),
            ),
        )

    assert stops == []
    assert ledger.read() is not None


def test_cross_campaign_reconciliation_stops_only_recorded_endpoint(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="old-session", campaign_id="old-campaign", deadline_seconds=60.0, now=FakeClock())
    ledger.bind_endpoint("gpu-old")
    stops: list[tuple[str, str]] = []

    runner.execute(
        _plan(),
        **_dependencies(
            tmp_path,
            ledger=ledger,
            stop=lambda name, endpoint: stops.append((name, endpoint)),
        ),
    )

    assert stops[0] == ("old-session", "gpu-old")


def test_persisted_deadline_supervisor_releases_exact_endpoint(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    clock = FakeClock(100.0)
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=50.0, now=clock)
    ledger.bind_endpoint("gpu-paid-a100")
    stops: list[tuple[str, str]] = []

    runner._release_at_persisted_deadline(
        ledger.path,
        "sml-paid",
        "camp",
        100.0,
        "gpu-paid-a100",
        clock=clock,
        sleep=clock.advance,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == [("sml-paid", "gpu-paid-a100")]
    assert clock() == 150.0
    assert ledger.read() is None


@pytest.mark.parametrize("replace_entry", [False, True])
def test_release_supervisor_exits_before_deadline_when_allocation_is_released_or_replaced(
    tmp_path: Path, replace_entry: bool,
) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    clock = FakeClock(100.0)
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=3600.0, now=clock)
    ledger.bind_endpoint("gpu-old")
    stops: list[tuple[str, str]] = []
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock.advance(seconds)
        ledger.clear()
        if replace_entry:
            ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=3600.0, now=clock)
            ledger.bind_endpoint("gpu-new")

    runner._release_at_persisted_deadline(
        ledger.path,
        "sml-paid",
        "camp",
        100.0,
        "gpu-old",
        clock=clock,
        sleep=sleep,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == []
    assert sleeps == [runner._WATCHDOG_POLL_SECONDS]
    assert clock() == 100.0 + runner._WATCHDOG_POLL_SECONDS


def test_release_supervisor_retries_transient_stop_failure(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    clock = FakeClock(0.0)
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=0.0, now=clock)
    ledger.bind_endpoint("gpu-paid-a100")
    attempts = 0

    def stop(name: str, endpoint: str) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("transient API timeout")

    runner._release_at_persisted_deadline(
        ledger.path,
        "sml-paid",
        "camp",
        0.0,
        "gpu-paid-a100",
        clock=clock,
        sleep=clock.advance,
        stop=stop,
    )

    assert attempts == 2
    assert ledger.read() is None


def test_release_supervisor_discovers_endpoint_after_ambiguous_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=0.0, now=FakeClock())
    monkeypatch.setattr(
        runner.session,
        "sessions",
        lambda: [SimpleNamespace(name="sml-paid", endpoint="gpu-late")],
    )
    stops: list[tuple[str, str]] = []

    runner._release_at_persisted_deadline(
        ledger.path,
        "sml-paid",
        "camp",
        0.0,
        None,
        clock=FakeClock(),
        sleep=lambda seconds: None,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == [("sml-paid", "gpu-late")]
    assert ledger.read() is None


def test_release_supervisor_stops_its_ambiguous_creation_once_resolution_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-a", campaign_id="camp-a", deadline_seconds=0.0, now=FakeClock())
    runner.session._write_pending_creation("camp-a", ["gpu-old"])
    listing = [
        SimpleNamespace(name="?", endpoint="gpu-old"),
        SimpleNamespace(name="camp-b", endpoint="gpu-b"),
        SimpleNamespace(name="?", endpoint="gpu-a"),
    ]

    def bind(name, endpoint, *, script_runner=None):
        listing[listing.index(next(item for item in listing if item.endpoint == endpoint))] = SimpleNamespace(
            name=name, endpoint=endpoint
        )

    monkeypatch.setattr(runner.session, "sessions", lambda *, runner=None: list(listing))
    monkeypatch.setattr(runner.session, "creation_running", lambda name: False)
    monkeypatch.setattr(runner.session, "reconnect", bind)
    stops: list[tuple[str, str]] = []

    runner._release_at_persisted_deadline(
        ledger.path,
        "camp-a",
        "camp-a",
        0.0,
        None,
        clock=FakeClock(),
        sleep=lambda seconds: None,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == [("camp-a", "gpu-a")]
    assert not runner.session._PENDING_CREATION_PATH.exists()


def test_old_release_supervisor_cannot_stop_new_allocation_instance(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=0.0, now=FakeClock())
    ledger.clear()
    ledger.allocate(session_name="sml-paid", campaign_id="camp", deadline_seconds=60.0, now=FakeClock(1.0))
    ledger.bind_endpoint("gpu-new")
    stops: list[tuple[str, str]] = []

    runner._release_at_persisted_deadline(
        ledger.path,
        "sml-paid",
        "camp",
        0.0,
        None,
        clock=FakeClock(),
        sleep=lambda seconds: None,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == []
    assert ledger.read() is not None


def test_release_supervisor_releases_its_named_assignment_while_another_creation_is_unresolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-a", campaign_id="camp-a", deadline_seconds=0.0, now=FakeClock())
    runner.session._write_pending_creation("camp-b", [])
    monkeypatch.setattr(runner.session, "creation_running", lambda name: True)
    monkeypatch.setattr(runner.session, "sessions", lambda *, runner=None: [SimpleNamespace(name="camp-a", endpoint="gpu-a")])
    stops: list[tuple[str, str]] = []

    runner._release_at_persisted_deadline(
        ledger.path,
        "camp-a",
        "camp-a",
        0.0,
        None,
        clock=FakeClock(),
        sleep=lambda seconds: None,
        stop=lambda name, endpoint: stops.append((name, endpoint)),
    )

    assert stops == [("camp-a", "gpu-a")]
    assert runner.session._PENDING_CREATION_PATH.exists()


def test_release_supervisor_never_claims_an_unnamed_assignment_without_a_pending_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A allocated nothing; B failed before naming. A must not stop B’s orphan."""
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-a", campaign_id="camp-a", deadline_seconds=0.0, now=FakeClock())
    monkeypatch.setattr(runner.session, "sessions", lambda *, runner=None: [SimpleNamespace(name="?", endpoint="gpu-b")])
    stops: list[tuple[str, str]] = []
    polls: list[float] = []

    class Interrupted(Exception):
        pass

    def sleep(seconds: float) -> None:
        polls.append(seconds)
        if len(polls) > 3:
            raise Interrupted

    with pytest.raises(Interrupted):
        runner._release_at_persisted_deadline(
            ledger.path,
            "camp-a",
            "camp-a",
            0.0,
            None,
            clock=FakeClock(),
            sleep=sleep,
            stop=lambda name, endpoint: stops.append((name, endpoint)),
        )

    assert stops == []
    assert ledger.read().endpoint is None


def test_reconcile_records_a_failed_stop_and_leaves_the_entry_unreconciled(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=FakeClock())
    ledger.bind_endpoint("gpu-stale")

    def failing_stop_allocation(entry: runner.LedgerEntry) -> None:
        raise RuntimeError("stop failed")

    with pytest.raises(runner.LedgerError, match="stop failed"):
        ledger.reconcile(stop_allocation=failing_stop_allocation)

    entry = ledger.read()
    assert entry is not None
    assert entry.reconciled is False
    assert entry.reconciliation_error == "stop failed"

    with pytest.raises(runner.LedgerError):
        ledger.allocate(session_name="other", campaign_id="other", deadline_seconds=60.0, now=FakeClock())


def test_record_stop_failure_is_never_swallowed_into_a_clean_entry(tmp_path: Path) -> None:
    ledger = runner.Ledger(path=tmp_path / "ledger.json")
    ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=FakeClock())

    ledger.record_stop_failure("stop timed out")

    entry = ledger.read()
    assert entry is not None
    assert entry.stop_error == "stop timed out"


def test_release_supervisor_is_armed_before_remote_creation(tmp_path: Path) -> None:
    events: list[str] = []

    def ensure(name, gpu, high_mem, endpoint):
        events.append("ensure")
        return SimpleNamespace(endpoint="gpu-new")

    runner.execute(
        _plan(),
        **_dependencies(
            tmp_path,
            ensure=ensure,
            release_supervisor=lambda entry, ledger: events.append("supervisor"),
        ),
    )

    assert events[:2] == ["supervisor", "ensure"]


def test_write_is_atomic_and_read_rejects_a_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "ledger.json"
    ledger = runner.Ledger(path=path)
    ledger.allocate(session_name="s", campaign_id="c", deadline_seconds=60.0, now=FakeClock())

    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledger.json", "ledger.json.mutation.lock"]

    path.write_text("{not valid json")
    with pytest.raises(runner.LedgerError, match="corrupt"):
        ledger.read()


def _dependencies(tmp_path: Path, **overrides):
    values = {
        "ensure": lambda name, gpu, high_mem, endpoint: SimpleNamespace(
            name=name, endpoint=endpoint or "gpu-endpoint-1"
        ),
        "poll": lambda name, script, timeout, endpoint: SimpleNamespace(
            returncode=0, stdout='{"installed": true}'
        ),
        "stop": lambda name, endpoint: None,
        "grant_get": lambda key, duration: runner.transport.Capability(key, "GET", f"get://{key}", 600),
        "grant_put": lambda key, duration: runner.transport.Capability(key, "POST", f"put://{key}", 600),
        "exists": lambda key: True,
        "now": FakeClock(),
        "sleep": lambda seconds: None,
        "ledger": runner.Ledger(tmp_path / "ledger.json"),
    }
    values.update(overrides)
    return values


def test_control_cell_rehydrates_pipeline_after_kernel_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote_job = tmp_path / "job.py"
    remote_job.write_text((ROOT / "scripts/colab/job.py").read_text())
    monkeypatch.setattr(runner, "_VM_JOB_PATH", str(remote_job))
    campaign = object.__new__(runner._Campaign)
    cell = campaign._pipeline_cell("print(json.dumps({'booted': type(_sml_pipeline).__name__}))")

    for namespace in ({}, {}):  # Fresh namespace models kernel restart.
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            exec(cell, namespace)
        assert '"booted": "Pipeline"' in output.getvalue()


def test_limit_refusal_retires_only_a_fresh_endpointless_entry(tmp_path: Path) -> None:
    def refuse(name, gpu, high_mem, endpoint):
        raise runner.session.CreationRefused("limit reached")

    fresh = runner.Ledger(tmp_path / "fresh.json")
    with pytest.raises(runner.session.CreationRefused):
        runner.execute(_plan(), **_dependencies(tmp_path, ensure=refuse, ledger=fresh))
    assert fresh.read() is None

    # Refusing resume must preserve ownership: the unbound entry may own an orphan.
    resumed = runner.Ledger(tmp_path / "resumed.json")
    prior = resumed.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=FakeClock())
    with pytest.raises(runner.session.CreationRefused):
        runner.execute(_plan(), **_dependencies(tmp_path, ensure=refuse, ledger=resumed))
    assert resumed.read() == prior


def test_failed_unit_keeps_worker_error_log_tail_and_failure_key_after_drain(tmp_path: Path) -> None:
    submissions: list[str] = []

    def poll(name, script, timeout, endpoint):
        source = Path(script).read_text()
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        if ".submit(" in source:
            submissions.append(source)
            return SimpleNamespace(returncode=0, stdout='{"state": "running", "unit_id": "u1"}')
        if ".status(" in source:
            return SimpleNamespace(
                returncode=0,
                stdout='{"state": "failed", "unit_id": "u1", "error": "command exited 1"}',
            )
        if ".close()" in source:
            return SimpleNamespace(
                returncode=0,
                stdout='{"u1": {"state": "failed", "error": "command exited 1", "log_tail": "Traceback\\nImportError", '
                '"failure_key": "runs/camp-1/u1/failures/0.tar.gz"}}',
            )
        return SimpleNamespace(returncode=0, stdout="{}")

    result = runner.execute(
        _plan(),
        **_dependencies(tmp_path, poll=poll, exists=lambda _key: False),
    )

    assert len(submissions) == 1
    assert '"failure_url": "put://runs/camp-1/u1/failures/0.tar.gz"' in submissions[0]
    assert '"publish_url": "put://runs/camp-1/u1/outputs.tar.gz"' in submissions[0]
    assert result["units"]["u1"] == {
        "status": "failed",
        "error": "command exited 1",
        "log_tail": "Traceback\nImportError",
        "failure_key": "runs/camp-1/u1/failures/0.tar.gz",
    }


def test_controller_exception_with_a_live_unit_job_keeps_its_allocation(tmp_path: Path) -> None:
    stops: list[tuple[str, str]] = []
    submitted = False

    def poll(name, script, timeout, endpoint):
        nonlocal submitted
        source = Path(script).read_text()
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        if ".submit(" in source:
            submitted = True
        return SimpleNamespace(returncode=0, stdout='{"state": "running", "unit_id": "u1"}')

    def exists(key: str) -> bool:
        if submitted:
            raise runner.transport.TransportError("transient gcloud failure")
        return False

    ledger = runner.Ledger(tmp_path / "ledger.json")
    with pytest.raises(runner.transport.TransportError):
        runner.execute(
            _plan(),
            **_dependencies(
                tmp_path, poll=poll, exists=exists, ledger=ledger,
                stop=lambda name, endpoint: stops.append((name, endpoint)),
            ),
        )

    assert stops == []
    entry = ledger.read()
    assert entry is not None and entry.endpoint == "gpu-endpoint-1"


def test_resumed_allocation_failing_before_its_first_submission_keeps_the_allocation(tmp_path: Path) -> None:
    stops: list[tuple[str, str]] = []
    clock = FakeClock(10)
    ledger = runner.Ledger(tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=clock)
    ledger.bind_endpoint("gpu-original")

    def grant_get(key, duration):
        raise runner.transport.TransportError("signing failed")

    with pytest.raises(runner.transport.TransportError):
        runner.execute(
            _plan(),
            **_dependencies(
                tmp_path, grant_get=grant_get, exists=lambda key: False, now=clock, ledger=ledger,
                stop=lambda name, endpoint: stops.append((name, endpoint)),
            ),
        )

    assert stops == []
    entry = ledger.read()
    assert entry is not None and entry.endpoint == "gpu-original"


def test_resumed_allocation_whose_units_are_all_published_is_released(tmp_path: Path) -> None:
    stops: list[tuple[str, str]] = []
    clock = FakeClock(10)
    ledger = runner.Ledger(tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=clock)
    ledger.bind_endpoint("gpu-original")

    runner.execute(
        _plan(),
        **_dependencies(tmp_path, now=clock, ledger=ledger, stop=lambda name, endpoint: stops.append((name, endpoint))),
    )

    assert stops == [("camp-1", "gpu-original")]
    assert ledger.read() is None


def test_units_appended_while_the_campaign_runs_start_on_its_allocation(tmp_path: Path) -> None:
    """Before each unit the runner rereads its plan; it takes appended units and keeps the plan it
    runs when an edit rewrites an earlier unit."""
    u1 = {"unit_id": "u1", "commands": ["a"], "outputs": "out1"}
    u2 = {"unit_id": "u2", "commands": ["b"], "outputs": "out2", "timeout_seconds": 1200}
    reloads = iter([
        _plan(units=[{**u1, "commands": ["rewritten"]}]),
        _plan(units=[u1, u2]),
        _plan(units=[u1, u2]),
    ])
    published: set[str] = set()
    ensured: list[str | None] = []
    stops: list[str] = []
    events = io.StringIO()

    def poll(name, script, timeout, endpoint):
        source = Path(script).read_text()
        if ".submit(" in source:
            published.update(key for key in ("runs/camp-1/u1/outputs.tar.gz", "runs/camp-1/u2/outputs.tar.gz")
                             if key in source)
            return SimpleNamespace(returncode=0, stdout='{"state": "running"}')
        return SimpleNamespace(returncode=0, stdout='{"installed": true}')

    def ensure(name, gpu, high_mem, endpoint):
        ensured.append(endpoint)
        return SimpleNamespace(name=name, endpoint="gpu-endpoint-1")

    with contextlib.redirect_stderr(events):
        result = runner.execute(
            _plan(units=[u1]),
            reload=lambda: next(reloads),
            **_dependencies(tmp_path, ensure=ensure, poll=poll, exists=lambda key: key in published,
                            stop=lambda name, endpoint: stops.append(endpoint)),
        )

    assert result["units"] == {"u1": {"status": "published"}, "u2": {"status": "published"}}
    assert ensured == [None] and stops == ["gpu-endpoint-1"]
    assert '"event": "plan_extension_rejected"' in events.getvalue()


def test_resumed_allocation_reattaches_its_live_unit_when_less_than_a_unit_timeout_remains(tmp_path: Path) -> None:
    """A controller that lost control mid-unit must not refuse, and release, the job it resumes."""
    stops: list[tuple[str, str]] = []
    clock = FakeClock(10)
    ledger = runner.Ledger(tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=clock)
    ledger.bind_endpoint("gpu-original")
    clock.advance(3200)  # 400 s left of the allocation, below the 600 s unit timeout
    polled = []

    def poll(name, script, timeout, endpoint):
        source = Path(script).read_text()
        polled.append(endpoint)
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        return SimpleNamespace(returncode=0, stdout='{"state": "running", "unit_id": "u1"}')

    published = iter([False, True])
    result = runner.execute(
        _plan(),
        **_dependencies(tmp_path, poll=poll, exists=lambda key: next(published, True), now=clock, ledger=ledger,
                        stop=lambda name, endpoint: stops.append((name, endpoint))),
    )

    assert result["units"]["u1"]["status"] == "published"
    assert set(polled) == {"gpu-original"}


def test_resumed_allocation_without_a_live_unit_refuses_a_start_it_cannot_finish(tmp_path: Path) -> None:
    clock = FakeClock(10)
    ledger = runner.Ledger(tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=clock)
    ledger.bind_endpoint("gpu-original")
    clock.advance(3200)  # 400 s left of the allocation, below the 600 s unit timeout
    submitted = []

    def poll(name, script, timeout, endpoint):
        source = Path(script).read_text()
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        if "_sml_pipeline.submit" in source:
            submitted.append(source)
        return SimpleNamespace(returncode=0, stdout='{"state": "unknown"}')

    result = runner.execute(
        _plan(),
        **_dependencies(tmp_path, poll=poll, exists=lambda key: False, now=clock, ledger=ledger),
    )

    assert result["units"]["u1"]["status"] == "deadline"
    assert submitted == []


def test_controller_exception_before_any_submission_releases_the_allocation(tmp_path: Path) -> None:
    stops: list[tuple[str, str]] = []

    def grant_get(key, duration):
        raise runner.transport.TransportError("signing failed")

    ledger = runner.Ledger(tmp_path / "ledger.json")
    with pytest.raises(runner.transport.TransportError):
        runner.execute(
            _plan(),
            **_dependencies(
                tmp_path, grant_get=grant_get, exists=lambda key: False, ledger=ledger,
                stop=lambda name, endpoint: stops.append((name, endpoint)),
            ),
        )

    assert stops == [("camp-1", "gpu-endpoint-1")]
    assert ledger.read() is None


def test_ambiguous_submit_response_recovers_on_same_vm_without_duplicate_allocation(tmp_path: Path) -> None:
    clock = FakeClock()
    published = False
    submit_calls = 0
    status_calls = 0
    ensure_calls: list[str | None] = []
    stops: list[tuple[str, str]] = []

    def ensure(name, gpu, high_mem, endpoint):
        ensure_calls.append(endpoint)
        return SimpleNamespace(endpoint=endpoint or "gpu-paid-a100")

    def poll(name: str, script: str, timeout: float, endpoint: str):
        nonlocal submit_calls, status_calls
        source = Path(script).read_text()
        assert endpoint == "gpu-paid-a100"
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        if ".submit(" in source:
            submit_calls += 1
            if submit_calls == 1:
                raise TimeoutError("response lost after possible submission")
            return SimpleNamespace(returncode=0, stdout='{"state": "running", "unit_id": "u1"}')
        if ".status(" in source:
            status_calls += 1
            return SimpleNamespace(returncode=0, stdout='{"state": "running", "unit_id": "u1"}')
        return SimpleNamespace(returncode=0, stdout="{}")

    def sleep(seconds: float) -> None:
        nonlocal published
        clock.advance(seconds)
        if status_calls:
            published = True

    result = runner.execute(
        _plan(),
        **_dependencies(
            tmp_path,
            ensure=ensure,
            poll=poll,
            stop=lambda name, endpoint: stops.append((name, endpoint)),
            exists=lambda key: published,
            now=clock,
            sleep=sleep,
        ),
    )

    assert result["units"] == {"u1": {"status": "published"}}
    assert ensure_calls == [None]
    assert submit_calls == 2
    assert status_calls == 1
    assert stops == [("camp-1", "gpu-paid-a100")]


def test_execution_identity_conflict_cannot_be_overridden_by_existing_output(tmp_path: Path) -> None:
    existence_checks = 0

    def exists(key: str) -> bool:
        nonlocal existence_checks
        existence_checks += 1
        return existence_checks > 1

    def poll(name: str, script: str, timeout: float, endpoint: str):
        source = Path(script).read_text()
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        if ".submit(" in source:
            return SimpleNamespace(
                returncode=0,
                stdout='{"state": "control_error", "error_type": "PublishError", '
                '"error": "execution identity changed"}',
            )
        return SimpleNamespace(returncode=0, stdout="{}")

    result = runner.execute(
        _plan(),
        **_dependencies(tmp_path, poll=poll, exists=exists),
    )

    assert result["units"] == {"u1": {"status": "identity_conflict"}}


def test_compute_deadline_reconciles_new_snapshot_before_teardown(tmp_path: Path) -> None:
    clock = FakeClock()
    status_calls = 0
    published = False

    def poll(name: str, script: str, timeout: float, endpoint: str):
        nonlocal status_calls
        source = Path(script).read_text()
        if "installed" in source:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}')
        if ".submit(" in source:
            return SimpleNamespace(returncode=0, stdout='{"state": "running"}')
        if ".status(" in source:
            status_calls += 1
            if status_calls == 3:
                raise TimeoutError("final status response lost")
            states = {1: "running", 2: "running", 4: "snapshot_ready"}
            return SimpleNamespace(returncode=0, stdout=json.dumps({"state": states.get(status_calls, "uploading")}))
        return SimpleNamespace(returncode=0, stdout="{}")

    def sleep(seconds: float) -> None:
        nonlocal published
        clock.advance(seconds)
        if status_calls >= 5:
            published = True

    result = runner.execute(
        _plan(timeout_seconds=10, deadline_seconds=100),
        **_dependencies(
            tmp_path,
            poll=poll,
            exists=lambda key: published,
            now=clock,
            sleep=sleep,
        ),
    )

    assert status_calls >= 5
    assert result["units"] == {"u1": {"status": "published"}}


def test_authoritative_assignment_loss_is_not_replaced(tmp_path: Path) -> None:
    ensure_calls: list[str | None] = []
    stops: list[tuple[str, str]] = []
    calls = 0

    def ensure(name, gpu, high_mem, endpoint):
        ensure_calls.append(endpoint)
        return SimpleNamespace(endpoint="gpu-original")

    def poll(name, script, timeout, endpoint):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(returncode=0, stdout='{"installed": true}', outcome=runner.session.Outcome.OK)
        return SimpleNamespace(returncode=1, stdout="", outcome=runner.session.Outcome.LOST)

    result = runner.execute(
        _plan(),
        **_dependencies(
            tmp_path,
            ensure=ensure,
            poll=poll,
            stop=lambda name, endpoint: stops.append((name, endpoint)),
            exists=lambda key: False,
        ),
    )

    assert result["units"] == {"u1": {"status": "allocation_lost"}}
    assert ensure_calls == [None]
    assert stops == [("camp-1", "gpu-original")]


def test_resume_requires_the_ledger_endpoint_instead_of_allocating_replacement(tmp_path: Path) -> None:
    clock = FakeClock(10)
    ledger = runner.Ledger(tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=clock)
    ledger.bind_endpoint("gpu-original")
    expected: list[str | None] = []

    def ensure(name, gpu, high_mem, endpoint):
        expected.append(endpoint)
        return SimpleNamespace(endpoint=endpoint)

    runner.execute(_plan(), **_dependencies(tmp_path, ensure=ensure, now=clock, ledger=ledger))

    assert expected == ["gpu-original"]


def test_endpoint_substitution_fails_before_control_or_compute(tmp_path: Path) -> None:
    ledger = runner.Ledger(tmp_path / "ledger.json")
    ledger.allocate(session_name="camp-1", campaign_id="camp-1", deadline_seconds=3600, now=FakeClock())
    ledger.bind_endpoint("gpu-original")
    polled = False

    def poll(*args):
        nonlocal polled
        polled = True

    with pytest.raises(runner.LedgerError, match="endpoint changed"):
        runner.execute(
            _plan(),
            **_dependencies(
                tmp_path,
                ledger=ledger,
                ensure=lambda *args: SimpleNamespace(endpoint="gpu-replacement"),
                poll=poll,
            ),
        )
    assert not polled


def test_control_recovery_is_bounded_and_releases_the_same_endpoint(tmp_path: Path) -> None:
    clock = FakeClock()
    stops: list[tuple[str, str]] = []

    def poll(*args):
        raise TimeoutError("control channel unavailable")

    def sleep(seconds: float) -> None:
        clock.advance(seconds)

    with pytest.raises(RuntimeError, match="failed to deliver"):
        runner.execute(
            _plan(),
            **_dependencies(
                tmp_path,
                poll=poll,
                stop=lambda name, endpoint: stops.append((name, endpoint)),
                exists=lambda key: False,
                now=clock,
                sleep=sleep,
            ),
        )

    assert clock() == pytest.approx(runner._CONTROL_RECOVERY_SECONDS)
    assert stops == [("camp-1", "gpu-endpoint-1")]
