#!/usr/bin/env python3
"""Host controller for one paid Colab allocation and its campaign units.

The allocation ledger preserves endpoint identity and deadline across
controller failure. Detached VM workers make unit submission replayable;
durable output existence alone proves completion.

Each campaign owns one ledger, `~/.config/sml-colab/ledgers/<campaign_id>.json`
(`SML_COLAB_LEDGER` overrides the path), and one session named by its
campaign id, so distinct campaigns run concurrently up to the host-wide
allocation limit enforced by `session.ensure`.

`run` is a foreground controller that lives for the whole campaign. Launch it
detached from any shell with a command timeout (agent tools included), e.g.

    nohup uv run --group colab python scripts/colab/runner.py run plan.json \\
        > runner.log 2>&1 &

It writes one timestamped JSON line per lifecycle event (`allocated`,
`worker_installed`, `unit_started`, `unit_finished`, `released`, `held`) to
stderr as it happens, and the campaign result to stdout when it ends.

A killed controller leaves the VM to the ledger-deadline release watchdog, and
so does a controller exception while a unit's job may still run (`held`);
rerunning the same plan resumes that allocation. `reconcile <campaign_id>`
retires a campaign's prior allocation: it stops a bound endpoint, or, when
creation ended before an endpoint was recorded, resolves the pending creation
and stops the assignment listed under the campaign's name, if any.

A failed unit publishes its output directory to
`runs/<campaign>/<unit>/failures/<allocated_at>.tar.gz` before the VM is
released; the campaign result names it as the unit's `failure_key`.

Sibling modules are loaded by path to avoid shadowing `google-colab-cli`.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import fcntl
import importlib.util
import json
import math
import os
import re
import sys
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator

_HERE = Path(__file__).resolve().parent


def _load_sibling(name: str):
    module_name = f"_sml_colab_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


session = _load_sibling("session")
transport = _load_sibling("transport")

_VM_WORK_ROOT = "/content/campaign"
_VM_JOB_PATH = "/content/job.py"

_ID_PATTERN = re.compile(r"\A[A-Za-z0-9_-]+\Z")

_LEDGER_PATH_ENV = "SML_COLAB_LEDGER"
_DEFAULT_LEDGER_DIR = Path.home() / ".config/sml-colab/ledgers"
# Watchdogs outlive the launching shell, whose directory may be removed.
_REPO_ROOT = _HERE.parents[1]

# Slack beyond the strictly-remaining allocation, so exec/upload overhead
# cannot expire a capability mid-transfer.
_CAPABILITY_SLACK_SECONDS = 300

_STATUS_POLL_SECONDS = 5.0
_CONTROL_CELL_SECONDS = 30.0
_CONTROL_RECOVERY_SECONDS = 120.0


class PlanError(RuntimeError):
    """A plan document failed validation before any session was touched."""


class LedgerError(RuntimeError):
    """A prior allocation blocks a new one, or the ledger file is unreadable."""


@dataclass(frozen=True)
class SessionConfig:
    gpu: str | None
    high_mem: bool = False


@dataclass(frozen=True)
class StagedInput:
    """One staged object and the relative VM path a unit reads it from."""

    key: transport.ObjectKey
    path: str


@dataclass(frozen=True)
class Unit:
    """One unit of work and the object its archive publishes to."""

    unit_id: str
    commands: tuple[str, ...]
    outputs: str
    output_key: transport.ObjectKey


@dataclass(frozen=True)
class Plan:
    campaign_id: str
    session: SessionConfig
    deadline_seconds: float
    unit_timeout_seconds: float
    inputs: tuple[StagedInput, ...]
    units: tuple[Unit, ...]

    @classmethod
    def from_json(cls, payload: dict[str, object]) -> "Plan":
        campaign_id = _check_id(payload.get("campaign_id"), field="campaign_id")

        inputs = tuple(
            StagedInput(
                key=_check_object_key(item.get("key"), field="inputs[].key"),
                path=_check_relative_path(item.get("path"), field="inputs[].path"),
            )
            for item in (payload.get("inputs") or [])
        )
        _check_distinct([item.path for item in inputs], subject="input paths")

        units = tuple(_parse_unit(raw, campaign_id) for raw in (payload.get("units") or []))
        _check_distinct([unit.unit_id for unit in units], subject="unit ids")
        if not units:
            raise PlanError("plan must declare at least one unit")

        deadline_seconds = _check_positive(payload.get("deadline_seconds"), field="deadline_seconds")
        unit_timeout_seconds = _check_positive(payload.get("unit_timeout_seconds"), field="unit_timeout_seconds")
        # A unit starts only with a full timeout of allocation left; a smaller
        # deadline would pay for an allocation that can never run one.
        if deadline_seconds < unit_timeout_seconds:
            raise PlanError(
                f"deadline_seconds ({deadline_seconds:g}) must be at least "
                f"unit_timeout_seconds ({unit_timeout_seconds:g})"
            )
        if len(units) > 1 and deadline_seconds < 2 * unit_timeout_seconds:
            print(
                f"campaign {campaign_id}: only {deadline_seconds - unit_timeout_seconds:g}s "
                "available to start later units; each start requires "
                f"{unit_timeout_seconds:g}s remaining (including setup and publication)",
                file=sys.stderr,
            )

        return cls(
            campaign_id=campaign_id,
            session=_parse_session(payload.get("session")),
            deadline_seconds=deadline_seconds,
            unit_timeout_seconds=unit_timeout_seconds,
            inputs=inputs,
            units=units,
        )


def _parse_session(payload: object) -> SessionConfig:
    if not isinstance(payload, dict):
        raise PlanError("session must be an object")
    if "name" in payload:
        raise PlanError("session.name is not accepted: the session is named by campaign_id")
    if ("cpu" in payload) == ("gpu" in payload):
        raise PlanError("session must declare exactly one of cpu=true or gpu=<accelerator>")
    if "cpu" in payload:
        if payload["cpu"] is not True:
            raise PlanError("session.cpu must be true when CPU is selected")
        gpu = None
    else:
        gpu = payload["gpu"]
        if not isinstance(gpu, str) or not gpu.strip():
            raise PlanError("session.gpu must be a non-empty accelerator name")
        if session.is_disabled_gpu(gpu):
            raise PlanError("A100 is disabled due to cost; select L4 or another permitted host")
    return SessionConfig(
        gpu=gpu,
        high_mem=bool(payload.get("high_mem", False)),
    )


def _parse_unit(payload: dict[str, object], campaign_id: str) -> Unit:
    unit_id = _check_id(payload.get("unit_id"), field="unit.unit_id")
    commands = tuple(str(c) for c in (payload.get("commands") or []))
    if not commands or any(not c.strip() for c in commands):
        raise PlanError(f"unit {unit_id!r} must declare at least one non-empty command")
    return Unit(
        unit_id=unit_id,
        commands=commands,
        outputs=_check_relative_path(payload.get("outputs"), field=f"unit {unit_id!r} outputs"),
        output_key=_check_object_key(
            f"runs/{campaign_id}/{unit_id}/outputs.tar.gz",
            field=f"unit {unit_id!r} output key",
        ),
    )


def _check_distinct(values: list[str], *, subject: str) -> None:
    if len(set(values)) != len(values):
        raise PlanError(f"{subject} must be distinct")


def _check_id(value: object, *, field: str) -> str:
    # `transport.ObjectKey` validates the composed key, not each piece; a
    # `/` here would silently nest the object where the skip check never
    # looks.
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        raise PlanError(f"{field} must be a non-empty id in [A-Za-z0-9_-]: {value!r}")
    return value


def _check_object_key(value: object, *, field: str) -> transport.ObjectKey:
    if not isinstance(value, str):
        raise PlanError(f"{field} must be a string object key: {value!r}")
    try:
        return transport.ObjectKey(value)
    except transport.TransportError as error:
        raise PlanError(f"{field}: {error}") from error


def _check_positive(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise PlanError(f"{field} must be a positive number: {value!r}")
    return float(value)


def _check_relative_path(value: object, *, field: str) -> str:
    # `pathlib` silently drops `.` components (and collapses `""` the same
    # way), so an all-`.` value must be caught via empty `.parts`, not a
    # per-component scan.
    if not isinstance(value, str) or not value:
        raise PlanError(f"{field} must be a non-empty relative path: {value!r}")
    pure = PurePosixPath(value)
    if pure.is_absolute() or not pure.parts or any(part == ".." for part in pure.parts):
        raise PlanError(f"{field} must be relative with no '.', '..', or empty component: {value!r}")
    return value


def load_plan(path: str | Path) -> Plan:
    """The JSON file is a loader concern; the API below this point is `Plan`."""
    return Plan.from_json(json.loads(Path(path).read_text()))


@dataclass(frozen=True)
class LedgerEntry:
    session_name: str
    campaign_id: str
    allocated_at: float
    deadline_seconds: float
    endpoint: str | None = None
    reconciled: bool = False
    reconciliation_error: str | None = None
    stop_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> "LedgerEntry":
        return cls(
            session_name=str(payload["session_name"]),
            campaign_id=str(payload["campaign_id"]),
            allocated_at=float(payload["allocated_at"]),
            deadline_seconds=float(payload["deadline_seconds"]),
            endpoint=str(payload["endpoint"]) if payload.get("endpoint") is not None else None,
            reconciled=bool(payload.get("reconciled", False)),
            reconciliation_error=payload.get("reconciliation_error"),  # type: ignore[arg-type]
            stop_error=payload.get("stop_error"),  # type: ignore[arg-type]
        )


class Ledger:
    """Durable identity and release state for at most one allocation.

    `locked` is the controller's lifetime ownership; every read-modify-write
    additionally runs under a short mutation lock, so the release supervisor
    can bind and release while a controller is alive.
    """

    def __init__(self, path: str | Path) -> None:
        # Absolute: the release watchdog runs from the repository root.
        self._path = Path(path).expanduser().absolute()
        # Reentrant across this object's threads (the deadline timer mutates too).
        self._mutex = threading.RLock()
        self._mutation_depth = 0

    @classmethod
    def for_campaign(cls, campaign_id: str) -> "Ledger":
        override = os.environ.get(_LEDGER_PATH_ENV)
        return cls(override if override else _DEFAULT_LEDGER_DIR / f"{campaign_id}.json")

    def read(self) -> LedgerEntry | None:
        if not self._path.exists():
            return None
        try:
            return LedgerEntry.from_dict(json.loads(self._path.read_text()))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
            # Fail loud: treating a corrupt file as "nothing pending" could
            # start a second allocation against a session it was tracking.
            raise LedgerError(f"ledger file at {self._path} is corrupt: {error}") from error

    def _write(self, entry: LedgerEntry | None) -> None:
        if entry is None:
            self._path.unlink(missing_ok=True)
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self._path.parent), prefix=".allocation-ledger-", suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as stream:
                stream.write(json.dumps(entry.to_dict()))
            os.replace(tmp_name, self._path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise

    def reconcile(
        self,
        *,
        stop_allocation: Callable[[LedgerEntry], None],
        confirm_unbound: Callable[[LedgerEntry], None] | None = None,
    ) -> None:
        """Retire the prior allocation: stop a bound endpoint, or let
        `confirm_unbound` release its assignment or raise while it cannot."""
        entry = self.read()
        if entry is None or entry.reconciled:
            return
        try:
            if entry.endpoint is not None:
                stop_allocation(entry)
            elif confirm_unbound is not None:
                confirm_unbound(entry)
            else:
                raise LedgerError(
                    "prior allocation has no endpoint; automatic reconciliation cannot prove "
                    "that an in-flight creation did not become billable; run `runner.py reconcile` "
                    "once `colab sessions` lists no assignment"
                )
        except Exception as error:
            with self.instance(entry.allocated_at) as current:
                if current is not None:
                    self._write(replace(current, reconciliation_error=str(error)))
            raise LedgerError(f"reconciliation of a prior allocation failed: {error}") from error
        with self.instance(entry.allocated_at) as current:
            if current is not None:
                self._write(replace(current, reconciled=True, reconciliation_error=None))

    def allocate(
        self,
        *,
        session_name: str,
        campaign_id: str,
        deadline_seconds: float,
        now: Callable[[], float],
    ) -> LedgerEntry:
        with self._mutation():
            prior = self.read()
            if prior is not None:
                same_campaign = prior.session_name == session_name and prior.campaign_id == campaign_id
                if same_campaign and not prior.reconciled:
                    return prior  # resume: same allocation, same deadline anchor
                if not prior.reconciled:
                    raise LedgerError(
                        f"refusing a new allocation for {session_name!r}: the entry for "
                        f"{prior.session_name!r}/{prior.campaign_id!r} has not been reconciled"
                    )
            entry = LedgerEntry(
                session_name=session_name,
                campaign_id=campaign_id,
                allocated_at=now(),
                deadline_seconds=deadline_seconds,
            )
            self._write(entry)
            return entry

    def bind_endpoint(self, endpoint: str) -> LedgerEntry:
        with self._mutation():
            entry = self.read()
            if entry is None:
                raise LedgerError("cannot bind an endpoint without an allocation ledger entry")
            if entry.endpoint is not None and entry.endpoint != endpoint:
                raise LedgerError(
                    f"allocation endpoint changed from {entry.endpoint!r} to {endpoint!r}; refusing replacement"
                )
            bound = replace(entry, endpoint=endpoint)
            self._write(bound)
            return bound

    def record_stop_failure(self, error: str) -> None:
        """Persist release failure for reconciliation."""
        with self._mutation():
            entry = self.read()
            if entry is not None:
                self._write(replace(entry, stop_error=error))

    def clear(self) -> None:
        with self._mutation():
            self._write(None)

    @property
    def lock_path(self) -> Path:
        return self._path.with_name(self._path.name + ".lock")

    @property
    def path(self) -> Path:
        return self._path

    @contextlib.contextmanager
    def locked(self) -> Iterator[None]:
        """Fail fast when another runner owns the allocation ledger."""
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise LedgerError(f"another runner holds the allocation lock at {self.lock_path}") from error
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    @contextlib.contextmanager
    def _mutation(self) -> Iterator[None]:
        with self._mutex:
            if self._mutation_depth:
                self._mutation_depth += 1
                try:
                    yield
                finally:
                    self._mutation_depth -= 1
                return
            mutation_lock_path = self._path.with_name(self._path.name + ".mutation.lock")
            mutation_lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(mutation_lock_path, os.O_CREAT | os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                self._mutation_depth = 1
                try:
                    yield
                finally:
                    self._mutation_depth = 0
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
                os.close(fd)

    @contextlib.contextmanager
    def instance(self, allocated_at: float) -> Iterator[LedgerEntry | None]:
        """Mutate allocation `allocated_at` only: yields its entry under the
        mutation lock, or None once it was cleared or replaced."""
        with self._mutation():
            entry = self.read()
            yield entry if entry is not None and entry.allocated_at == allocated_at else None


Ensure = Callable[[str, str | None, bool, str | None], object]
Poll = Callable[[str, str, float, str], object]
Stop = Callable[[str, str], object]
GrantGet = Callable[[str, str], object]
GrantPut = Callable[[str, str], object]
Exists = Callable[[str], bool]
Now = Callable[[], float]
Sleep = Callable[[float], None]

ReleaseSupervisor = Callable[[LedgerEntry, Ledger], None]


def _named_assignment(session_name: str) -> object | None:
    return next((item for item in session.sessions() if item.name == session_name), None)


def _release_at_persisted_deadline(
    ledger_path: str | Path,
    session_name: str,
    campaign_id: str,
    allocated_at: float,
    endpoint: str | None,
    *,
    clock: Now = time.time,
    sleep: Sleep = time.sleep,
    stop: Stop | None = None,
) -> None:
    """Independent billing fence for a controller that exits or is killed."""
    ledger = Ledger(ledger_path)
    entry = ledger.read()
    if (
        entry is None
        or entry.session_name != session_name
        or entry.campaign_id != campaign_id
        or entry.allocated_at != allocated_at
    ):
        return
    if endpoint is not None and entry.endpoint not in (None, endpoint):
        return
    sleep(max(0.0, entry.allocated_at + entry.deadline_seconds - clock()))
    stop_exact = stop or (lambda name, allocation: session.stop_named(name, endpoint=allocation))
    while True:
        entry = ledger.read()
        if (
            entry is None
            or entry.session_name != session_name
            or entry.campaign_id != campaign_id
            or entry.allocated_at != allocated_at
        ):
            return
        target = entry.endpoint
        if target is None:
            # A named assignment is the campaign's own; resolution (under the
            # creation lock) runs only when it is not yet named.
            bound = False
            try:
                record = _named_assignment(session_name)
                if record is None:
                    with session.creation_lock():
                        session.resolve_pending_creation()
                        record = _named_assignment(session_name)
            except Exception as error:
                _record_watchdog_failure(ledger, allocated_at, str(error))
                record = None
            if record is not None:
                target = record.endpoint
                # One critical section: a replacement allocated between this
                # read and the write must never receive the old endpoint.
                with ledger.instance(allocated_at) as current:
                    if current is not None:
                        try:
                            ledger.bind_endpoint(target)
                            bound = True
                        except Exception as error:
                            ledger.record_stop_failure(str(error))
            if not bound:
                sleep(_STATUS_POLL_SECONDS)
                continue
        try:
            stop_exact(session_name, target)
        except Exception as error:
            _record_watchdog_failure(ledger, allocated_at, str(error))
            sleep(_STATUS_POLL_SECONDS)
            continue
        with ledger.instance(allocated_at) as current:
            if current is not None and current.endpoint == target:
                ledger.clear()
        return


def _record_watchdog_failure(ledger: Ledger, allocated_at: float, error: str) -> None:
    with ledger.instance(allocated_at) as current:
        if current is not None:
            ledger.record_stop_failure(error)


def _spawn_release_supervisor(entry: LedgerEntry, ledger: Ledger) -> None:
    subprocess.Popen(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "release-watchdog",
            str(ledger.path),
            entry.session_name,
            entry.campaign_id,
            repr(entry.allocated_at),
            entry.endpoint or "-",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        cwd=_REPO_ROOT,
        start_new_session=True,
        close_fds=True,
    )


def _capability_duration(remaining_seconds: float) -> str:
    # Never the 7-day maximum: capabilities land in the colab CLI's history
    # JSONL verbatim, so an over-long one is pure exposure.
    seconds = max(1, int(remaining_seconds)) + _CAPABILITY_SLACK_SECONDS
    return f"{seconds}s"


def _write_temp_script(source: str) -> str:
    """Owner-only: the manifest embedded in the script is a bearer secret."""
    fd, path = tempfile.mkstemp(prefix="sml-colab-", suffix=".py")
    os.chmod(path, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(source)
    return path


@dataclass(frozen=True)
class _Cell:
    """One control-channel outcome without collapsing allocation state."""

    returncode: int
    stdout: str
    outcome: str = "ok"

    @classmethod
    def of(cls, result: object) -> "_Cell":
        outcome = getattr(result, "outcome", "ok")
        outcome = getattr(outcome, "value", outcome)
        return cls(
            int(getattr(result, "returncode", 1)),
            str(getattr(result, "stdout", "") or ""),
            str(outcome),
        )

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    @property
    def allocation_gone(self) -> bool:
        return self.outcome == "lost"

    def receipt(self) -> dict[str, object]:
        for line in reversed(self.stdout.splitlines()):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line.strip())
            except json.JSONDecodeError:
                continue
            return parsed if isinstance(parsed, dict) else {}
        return {}


_LOST_CELL = _Cell(returncode=1, stdout="", outcome="unreachable")


def pending_units(plan: Plan, *, exists: Exists | None = None) -> list[str]:
    exists_ = exists or transport.exists
    return [unit.unit_id for unit in plan.units if not exists_(unit.output_key)]


class _Campaign:
    """One allocation and its replayable unit sequence."""

    def __init__(
        self,
        plan: Plan,
        *,
        ensure: Ensure,
        poll: Poll,
        stop: Stop,
        grant_get: GrantGet,
        grant_put: GrantPut,
        exists: Exists,
        clock: Now,
        sleep: Sleep,
        ledger: Ledger,
        release_supervisor: ReleaseSupervisor,
    ) -> None:
        self._plan = plan
        self._ensure = ensure
        self._poll = poll
        self._stop = stop
        self._grant_get = grant_get
        self._grant_put = grant_put
        self._exists = exists
        self._clock = clock
        self._sleep = sleep
        self._ledger = ledger
        self._release_supervisor = release_supervisor

        self._name = plan.campaign_id
        self._entry: LedgerEntry | None = None
        self._fresh_allocation = False
        self._timer: threading.Timer | None = None
        self._watchdog_fired = threading.Event()
        self._stop_lock = threading.Lock()
        self._stop_succeeded = False
        self._statuses: dict[str, dict[str, object]] = {}
        self._attempted: list[Unit] = []
        # The unit whose job may be running on the VM while its attempt is unfinished.
        self._live_unit: Unit | None = None
        # A resumed bound allocation may run a job its earlier controller submitted, until a
        # unit this controller submits finishes its attempt and so resolves the VM's state.
        self._inherited_job = False
        # Set when a controller exception escapes while either may hold a running job.
        self._held = False

    def run(self) -> dict[str, object]:
        with self._ledger.locked():
            try:
                self._allocate()
                self._inherited_job = not self._fresh_allocation and self._entry.endpoint is not None
                if self._remaining() <= 0:
                    assert self._entry is not None
                    if self._entry.endpoint is not None:
                        self._stop(self._name, self._entry.endpoint)
                        self._ledger.clear()
                    raise TimeoutError("allocation deadline elapsed before session recovery")
                self._release_supervisor(self._entry, self._ledger)
                self._arm_watchdog()
                assert self._entry is not None
                try:
                    record = self._ensure(
                        self._name,
                        self._plan.session.gpu,
                        self._plan.session.high_mem,
                        self._entry.endpoint,
                    )
                except session.CreationRefused:
                    # Refused before or by `colab new`; a fresh entry owns no assignment.
                    if self._fresh_allocation:
                        with self._ledger.instance(self._entry.allocated_at) as current:
                            if current is not None and current.endpoint is None:
                                self._ledger.clear()
                    raise
                endpoint_value = getattr(record, "endpoint", None)
                if not isinstance(endpoint_value, str) or not endpoint_value:
                    raise LedgerError("session ensure returned no allocation endpoint")
                self._entry = self._ledger.bind_endpoint(endpoint_value)
                self._progress("allocated", endpoint=endpoint_value, remaining_seconds=round(self._remaining()))
                self._deliver_job_source()
                self._progress("worker_installed")
                for unit in self._plan.units:
                    status = self._attempt_unit(unit)
                    if self._live_unit is not None:
                        self._live_unit, self._inherited_job = None, False
                    self._statuses.setdefault(unit.unit_id, {"status": status})
                    self._progress("unit_finished", unit_id=unit.unit_id, status=status)
                    if status in ("failed", "identity_conflict", "deadline", "allocation_lost"):
                        break
            except session.AllocationGone:
                raise  # nothing runs on a vanished allocation
            except BaseException:
                self._held = self._live_unit is not None or self._inherited_job
                raise
            finally:
                try:
                    self._drain()
                finally:
                    self._teardown()
        return {"campaign_id": self._plan.campaign_id, "session": self._name, "units": self._statuses}

    def _progress(self, event: str, **fields: object) -> None:
        """One flushed stderr JSON line per lifecycle event: a detached runner's log
        shows where the campaign stands while stdout keeps only the final result."""
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "campaign_id": self._plan.campaign_id,
            "event": event,
            **fields,
        }
        print(json.dumps(record), file=sys.stderr, flush=True)

    # --- allocation ---------------------------------------------------------

    def _allocate(self) -> None:
        prior = self._ledger.read()
        resuming = (
            prior is not None
            and prior.session_name == self._name
            and prior.campaign_id == self._plan.campaign_id
        )
        if not resuming:
            self._ledger.reconcile(
                stop_allocation=lambda entry: self._stop(entry.session_name, str(entry.endpoint))
            )
        self._entry = self._ledger.allocate(
            session_name=self._name,
            campaign_id=self._plan.campaign_id,
            deadline_seconds=self._plan.deadline_seconds,
            now=self._clock,
        )
        # A resumed entry may own an assignment from an earlier ambiguous creation.
        self._fresh_allocation = prior is None or self._entry.allocated_at != prior.allocated_at

    def _remaining(self) -> float:
        assert self._entry is not None
        return self._entry.deadline_seconds - (self._clock() - self._entry.allocated_at)

    def _arm_watchdog(self) -> None:
        # Armed before `ensure`: `session.ensure` runs `colab new` and then
        # re-lists sessions, and a listing miss raises after the VM may
        # already exist and be billing.
        self._timer = threading.Timer(max(0.0, self._remaining()), self._on_deadline)
        self._timer.daemon = True
        self._timer.start()

    def _on_deadline(self) -> None:
        # A stopped `colab exec` wait does not stop the VM's command (which
        # may still hold the GPU), so the deadline fires independently of
        # any poll in flight.
        self._watchdog_fired.set()
        try:
            self._stop_once()
        except Exception as error:
            self._ledger.record_stop_failure(str(error))

    def _stop_once(self) -> bool:
        with self._stop_lock:
            if self._stop_succeeded:
                return True
            if self._entry is None or self._entry.endpoint is None:
                return False
            self._stop(self._name, self._entry.endpoint)
            self._stop_succeeded = True
            return True

    # --- control channel ----------------------------------------------------

    def _exec(self, source: str, timeout: float) -> _Cell:
        assert self._entry is not None and self._entry.endpoint is not None
        script_path = _write_temp_script(source)
        try:
            return _Cell.of(self._poll(self._name, script_path, timeout, self._entry.endpoint))
        finally:
            os.unlink(script_path)

    def _exec_tolerant(self, source: str, timeout: float) -> _Cell:
        """Treat a missing response as inconclusive."""
        try:
            return self._exec(source, timeout)
        except Exception:
            return _LOST_CELL

    def _control_until(self, source: str, deadline: float) -> _Cell:
        """Replay one idempotent control cell while its exact allocation lives."""
        last = _LOST_CELL
        while not self._watchdog_fired.is_set() and self._clock() < deadline:
            timeout = min(_CONTROL_CELL_SECONDS, max(0.001, deadline - self._clock()))
            last = self._exec_tolerant(source, timeout)
            if last.ok or last.allocation_gone:
                return last
            self._sleep(min(_STATUS_POLL_SECONDS, max(0.0, deadline - self._clock())))
        return last

    def _pipeline_cell(self, body: str) -> str:
        indented_body = "".join(f"    {line}\n" for line in body.splitlines())
        return (
            "import json, pathlib, sys, types\n"
            "try:\n"
            "    if '_sml_pipeline' not in globals():\n"
            f"        _sml_source = pathlib.Path({_VM_JOB_PATH!r}).read_text()\n"
            "        _sml_job = types.ModuleType('_sml_job')\n"
            f"        _sml_job.__file__ = {_VM_JOB_PATH!r}\n"
            "        sys.modules['_sml_job'] = _sml_job\n"
            f"        exec(compile(_sml_source, {_VM_JOB_PATH!r}, 'exec'), _sml_job.__dict__)\n"
            f"        _sml_pipeline = _sml_job.Pipeline({_VM_JOB_PATH!r})\n"
            f"{indented_body}"
            "except BaseException as _sml_error:\n"
            "    print(json.dumps({'state': 'control_error', 'error_type': type(_sml_error).__name__, "
            "'error': f'{type(_sml_error).__name__}: {_sml_error}'}))\n"
        )

    def _transfer(self, source: str) -> _Cell:
        deadline = min(
            self._clock() + _CONTROL_RECOVERY_SECONDS,
            self._clock() + max(0.0, self._remaining()),
        )
        return self._control_until(source, deadline)

    def _deliver_job_source(self) -> None:
        """Install the detached worker and its short idempotent control object."""
        source = (_HERE / "job.py").read_text()
        cell = (
            "import pathlib\n"
            f"pathlib.Path({_VM_JOB_PATH!r}).write_text({source!r})\n"
            + self._pipeline_cell("print(json.dumps({'installed': True}))")
        )
        delivered = self._transfer(cell)
        if delivered.allocation_gone:
            raise session.AllocationGone(f"allocation {self._entry.endpoint!r} disappeared during worker delivery")
        if not delivered.ok or delivered.receipt().get("installed") is not True:
            raise RuntimeError(
                f"failed to deliver job.py to session {self._name!r}: {delivered.receipt().get('error', '')}"
            )

    # --- units --------------------------------------------------------------

    def _attempt_unit(self, unit: Unit) -> str:
        if self._exists(unit.output_key):
            return "published"
        if self._remaining() < self._plan.unit_timeout_seconds:
            remaining = max(0.0, self._remaining())
            unvisited = sum(candidate.unit_id not in self._statuses for candidate in self._plan.units)
            self._statuses[unit.unit_id] = {
                "status": "deadline", "remaining_seconds": remaining,
                "required_seconds": self._plan.unit_timeout_seconds,
            }
            print(
                f"campaign {self._name}: cannot start {unit.unit_id}; "
                f"{remaining:g}s remaining, {self._plan.unit_timeout_seconds:g}s required; "
                f"{unvisited} unvisited plan units remain",
                file=sys.stderr,
            )
            return "deadline"

        self._attempted.append(unit)
        self._progress("unit_started", unit_id=unit.unit_id)
        unit_deadline = min(
            self._clock() + self._plan.unit_timeout_seconds,
            self._clock() + max(0.0, self._remaining()),
        )
        submit_source = self._submit_cell(unit)
        self._live_unit = unit
        submitted = self._control_until(
            submit_source,
            min(unit_deadline, self._clock() + _CONTROL_RECOVERY_SECONDS),
        )
        if submitted.allocation_gone:
            return "allocation_lost"
        submission_receipt = submitted.receipt() if submitted.ok else {}
        if submission_receipt.get("state") == "control_error":
            if submission_receipt.get("error_type") == "PublishError":
                return "identity_conflict"
            self._deliver_job_source()
            submitted = self._control_until(
                submit_source,
                min(unit_deadline, self._clock() + _CONTROL_RECOVERY_SECONDS),
            )
            submission_receipt = submitted.receipt() if submitted.ok else {}
            if submission_receipt.get("state") == "control_error":
                if submission_receipt.get("error_type") == "PublishError":
                    return "identity_conflict"
                return "failed"

        status_source = self._pipeline_cell(
            f"print(json.dumps(_sml_pipeline.status({self._plan.campaign_id!r}, "
            f"{unit.unit_id!r}, {_VM_WORK_ROOT!r}, {self._execution_sha256(unit)!r})))"
        )
        if submission_receipt.get("state") in (
            "snapshot_ready",
            "uploading",
            "publication_starting",
            "publication_failed",
        ):
            return self._publication_until(unit, status_source)
        while not self._watchdog_fired.is_set() and self._clock() < unit_deadline:
            if self._exists(unit.output_key):
                return "published"
            status = self._exec_tolerant(
                status_source,
                min(_CONTROL_CELL_SECONDS, max(0.001, unit_deadline - self._clock())),
            )
            if status.allocation_gone:
                return "allocation_lost"
            receipt = status.receipt() if status.ok else {}
            state = receipt.get("state")
            if state == "control_error":
                if receipt.get("error_type") == "PublishError":
                    return "identity_conflict"
                self._deliver_job_source()
                continue
            if state == "failed":
                return "failed"
            if state in ("snapshot_ready", "uploading", "publication_starting", "publication_failed"):
                return self._publication_until(unit, status_source)
            if state == "unknown":
                self._exec_tolerant(
                    submit_source,
                    min(_CONTROL_CELL_SECONDS, max(0.001, unit_deadline - self._clock())),
                )
            self._sleep(min(_STATUS_POLL_SECONDS, max(0.0, unit_deadline - self._clock())))
        # Close the running→snapshot race with bounded replay: one lost final
        # response must not destroy an already sealed remote snapshot.
        if not self._watchdog_fired.is_set() and self._remaining() > 0:
            recovery_deadline = min(
                self._clock() + _CONTROL_RECOVERY_SECONDS,
                self._clock() + max(0.0, self._remaining()),
            )
            status = self._control_until(status_source, recovery_deadline)
            receipt = status.receipt() if status.ok else {}
            if receipt.get("state") == "control_error":
                if receipt.get("error_type") == "PublishError":
                    return "identity_conflict"
                self._deliver_job_source()
                status = self._control_until(status_source, recovery_deadline)
                receipt = status.receipt() if status.ok else {}
            if receipt.get("state") == "control_error" and receipt.get("error_type") == "PublishError":
                return "identity_conflict"
            if receipt.get("state") in (
                "snapshot_ready",
                "uploading",
                "publication_starting",
                "publication_failed",
            ):
                return self._publication_until(unit, status_source)
        return "deadline"

    def _publication_until(self, unit: Unit, status_source: str) -> str:
        deadline = self._clock() + max(0.0, self._remaining())
        while not self._watchdog_fired.is_set() and self._clock() < deadline:
            if self._exists(unit.output_key):
                return "published"
            status = self._exec_tolerant(
                status_source,
                min(_CONTROL_CELL_SECONDS, max(0.001, deadline - self._clock())),
            )
            if status.allocation_gone:
                return "allocation_lost"
            receipt = status.receipt() if status.ok else {}
            state = receipt.get("state")
            if state == "control_error":
                if receipt.get("error_type") == "PublishError":
                    return "identity_conflict"
                self._deliver_job_source()
            elif state == "failed":
                return "failed"
            elif state == "publication_failed":
                self._exec_tolerant(
                    self._publication_cell(unit),
                    min(_CONTROL_CELL_SECONDS, max(0.001, deadline - self._clock())),
                )
            self._sleep(min(_STATUS_POLL_SECONDS, max(0.0, deadline - self._clock())))
        return "deadline"

    def _execution_sha256(self, unit: Unit) -> str:
        payload = {
            "campaign_id": self._plan.campaign_id,
            "unit_id": unit.unit_id,
            "inputs": [{"key": str(item.key), "path": item.path} for item in self._plan.inputs],
            "commands": list(unit.commands),
            "outputs": unit.outputs,
            "output_key": str(unit.output_key),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def _failure_key(self, unit: Unit) -> transport.ObjectKey:
        """Failure evidence of `unit` on this allocation: apart from the completion key,
        and one per allocation, since a unit fails at most once on each."""
        assert self._entry is not None
        return transport.ObjectKey(
            f"runs/{self._plan.campaign_id}/{unit.unit_id}/failures/{int(self._entry.allocated_at)}.tar.gz"
        )

    def _submit_cell(self, unit: Unit) -> str:
        duration = _capability_duration(self._remaining())
        failure_key = self._failure_key(unit)
        manifest = {
            "campaign_id": self._plan.campaign_id,
            "execution_sha256": self._execution_sha256(unit),
            "work_root": _VM_WORK_ROOT,
            "unit_id": unit.unit_id,
            "inputs": {item.path: self._grant_get(item.key, duration).url for item in self._plan.inputs},  # type: ignore[attr-defined]
            "commands": list(unit.commands),
            "output_dir": unit.outputs,
            "publish_url": self._grant_put(unit.output_key, duration).url,  # type: ignore[attr-defined]
            "failure_key": str(failure_key),
            "failure_url": self._grant_put(failure_key, duration).url,  # type: ignore[attr-defined]
        }
        return self._pipeline_cell(
            f"print(json.dumps(_sml_pipeline.submit(json.loads({json.dumps(manifest)!r}))))"
        )

    def _publication_cell(self, unit: Unit) -> str:
        duration = _capability_duration(self._remaining())
        publish_url = self._grant_put(unit.output_key, duration).url  # type: ignore[attr-defined]
        return self._pipeline_cell(
            f"print(json.dumps(_sml_pipeline.retry_publication({self._plan.campaign_id!r}, "
            f"{unit.unit_id!r}, {_VM_WORK_ROOT!r}, {self._execution_sha256(unit)!r}, {publish_url!r})))"
        )

    # --- teardown -----------------------------------------------------------

    def _drain(self) -> None:
        """Capture terminal receipts without waiting on an unreachable kernel."""
        receipts: dict[str, object] = {}
        if self._attempted and not self._watchdog_fired.is_set() and self._remaining() > 0:
            drained = self._exec_tolerant(
                self._pipeline_cell("print(json.dumps(_sml_pipeline.close()))"),
                min(_CONTROL_CELL_SECONDS, self._remaining()),
            )
            receipts = drained.receipt()
        for unit in self._attempted:
            prior_status = self._statuses.get(unit.unit_id, {"status": "failed"})["status"]
            if prior_status == "identity_conflict":
                continue
            if not self._exists(unit.output_key):
                detail = receipts.get(unit.unit_id)
                status = "deadline" if self._watchdog_fired.is_set() else prior_status
                self._statuses[unit.unit_id] = {"status": status}
                if isinstance(detail, dict):
                    for key in ("error", "log_tail", "failure_key", "evidence_error"):
                        if isinstance(detail.get(key), str):
                            self._statuses[unit.unit_id][key] = detail[key]
                continue
            receipt = receipts.get(unit.unit_id)
            evidence = (
                {key: receipt[key] for key in ("sha256", "byte_count") if key in receipt}
                if isinstance(receipt, dict)
                else {}
            )
            self._statuses[unit.unit_id] = {"status": "published", **evidence}

    def _teardown(self) -> None:
        if self._timer is None:
            return  # no watchdog armed means no allocation to close out
        self._timer.cancel()
        # `cancel()` alone can race a watchdog already mid-`stop`: without
        # joining, this thread could see a failed stop even though it is about
        # to succeed, or tear down the daemon thread at interpreter exit before
        # `colab stop` is even spawned.
        self._timer.join()

        if self._held and not self._watchdog_fired.is_set():
            # A controller exception escaped while a job may run on the VM: releasing would
            # kill it. The bound ledger entry and its release watchdog keep the allocation for
            # a resumed controller until the deadline.
            unit_id = self._live_unit.unit_id if self._live_unit is not None else None
            self._progress("held", unit_id=unit_id, ledger=str(self._ledger.path))
            return

        cleanup_error: Exception | None = None
        try:
            stopped = self._stop_once()
        except Exception as error:
            self._ledger.record_stop_failure(str(error))
            cleanup_error = error
            stopped = False
        if stopped:
            self._ledger.clear()
            self._progress("released")
        if cleanup_error is not None:
            raise cleanup_error


def execute(
    plan: Plan,
    *,
    ensure: Ensure | None = None,
    poll: Poll | None = None,
    stop: Stop | None = None,
    grant_get: GrantGet | None = None,
    grant_put: GrantPut | None = None,
    exists: Exists | None = None,
    now: Now | None = None,
    sleep: Sleep | None = None,
    ledger: Ledger | None = None,
    release_supervisor: ReleaseSupervisor | None = None,
) -> dict[str, object]:
    """Run the campaign until completion or its allocation deadline."""
    use_real_supervisor = ensure is None and poll is None and stop is None
    return _Campaign(
        plan,
        ensure=ensure or (
            lambda name, gpu, high_mem, endpoint: session.ensure(
                name, gpu=gpu, high_mem=high_mem, endpoint=endpoint
            )
        ),
        poll=poll or (
            lambda name, script, timeout, endpoint: session.poll(
                name, script, timeout=timeout, endpoint=endpoint
            )
        ),
        stop=stop or (lambda name, endpoint: session.stop_named(name, endpoint=endpoint)),
        grant_get=grant_get or (lambda key, duration: transport.grant_get(key, duration=duration)),
        grant_put=grant_put or (lambda key, duration: transport.grant_put(key, duration=duration)),
        exists=exists or transport.exists,
        clock=now or time.time,
        sleep=sleep or time.sleep,
        ledger=ledger or Ledger.for_campaign(plan.campaign_id),
        release_supervisor=release_supervisor
        or (_spawn_release_supervisor if use_real_supervisor else (lambda _entry, _ledger: None)),
    ).run()


def reconcile(
    campaign_id: str,
    *,
    ledger: Ledger | None = None,
    stop: Stop | None = None,
    resolve_pending: Callable[[], None] | None = None,
    list_sessions: Callable[[], list[object]] | None = None,
) -> dict[str, object]:
    """Retire the prior allocation without starting another.

    A bound endpoint is stopped exactly. An unbound entry (creation ended
    before the endpoint was recorded) first resolves any pending creation,
    which names the campaign's own orphan; the assignment listed under the
    campaign's name is then stopped by endpoint, and none means none exists.
    """
    ledger_ = ledger or Ledger.for_campaign(campaign_id)
    stop_ = stop or (lambda name, endpoint: session.stop_named(name, endpoint=endpoint))
    resolve_ = resolve_pending or session.resolve_pending_creation
    list_ = list_sessions or session.sessions

    def named(entry: LedgerEntry) -> object | None:
        return next((item for item in list_() if getattr(item, "name", None) == entry.session_name), None)

    def release_unbound(entry: LedgerEntry) -> None:
        record = named(entry)
        if record is None:
            with session.creation_lock():
                resolve_()
                record = named(entry)
        if record is None:
            return
        endpoint = str(getattr(record, "endpoint"))
        # Bound first: a failed or interrupted stop keeps an exact release target.
        with ledger_.instance(entry.allocated_at) as current:
            if current is None:
                raise LedgerError("the ledger entry changed during reconciliation")
            ledger_.bind_endpoint(endpoint)
        stop_(entry.session_name, endpoint)

    with ledger_.locked():
        ledger_.reconcile(
            stop_allocation=lambda entry: stop_(entry.session_name, str(entry.endpoint)),
            confirm_unbound=release_unbound,
        )
        entry = ledger_.read()
    return {"ledger": str(ledger_.path), "entry": entry.to_dict() if entry is not None else None}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The metavar names only operator commands: `release-watchdog` is spawned
    # internally, and argparse would list a suppressed subparser as `==SUPPRESS==`.
    sub = parser.add_subparsers(dest="command", required=True, metavar="{check,pending,run,reconcile}")

    check_parser = sub.add_parser("check", help="validate a plan and print its derived keys")
    check_parser.add_argument("plan", help="path to the plan JSON document")

    pending_parser = sub.add_parser("pending", help="list unit ids not yet published")
    pending_parser.add_argument("plan")

    run_parser = sub.add_parser("run", help="run the campaign to completion")
    run_parser.add_argument("plan")

    reconcile_parser = sub.add_parser("reconcile", help="retire a campaign's prior allocation recorded in its ledger")
    reconcile_parser.add_argument("campaign_id")

    watchdog_parser = sub.add_parser("release-watchdog")
    watchdog_parser.add_argument("ledger")
    watchdog_parser.add_argument("session_name")
    watchdog_parser.add_argument("campaign_id")
    watchdog_parser.add_argument("allocated_at", type=float)
    watchdog_parser.add_argument("endpoint")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "release-watchdog":
        _release_at_persisted_deadline(
            args.ledger,
            args.session_name,
            args.campaign_id,
            args.allocated_at,
            None if args.endpoint == "-" else args.endpoint,
        )
        return 0
    if args.command == "reconcile":
        print(json.dumps(reconcile(args.campaign_id)))
        return 0
    plan = load_plan(args.plan)
    if args.command == "check":
        payload: dict[str, object] = {
            "campaign_id": plan.campaign_id,
            "input_keys": [item.key for item in plan.inputs],
            "output_keys": {unit.unit_id: unit.output_key for unit in plan.units},
            "unit_start_budget": {
                "deadline_seconds": plan.deadline_seconds,
                "required_remaining_seconds": plan.unit_timeout_seconds,
                "start_window_seconds": plan.deadline_seconds - plan.unit_timeout_seconds,
            },
        }
    elif args.command == "pending":
        payload = {"pending": pending_units(plan)}
    elif args.command == "run":
        payload = execute(plan)
    else:  # pragma: no cover - argparse enforces `choices` via subparsers
        raise AssertionError(f"unhandled command {args.command!r}")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
