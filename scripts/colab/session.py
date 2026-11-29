#!/usr/bin/env python3
"""Exact-endpoint lifecycle control for paid Colab allocations.

Command failure is inconclusive. Authoritative assignment state determines
allocation existence; reconnect and release always target the expected
server-issued endpoint.

`colab_cli` remains isolated in subprocesses because it is operator tooling,
not a project dependency.

Several allocations may be live at once, up to `SML_COLAB_MAX_ALLOCATIONS`
(default 2) server-listed assignments. Creations serialize on one host-wide
lock and leave a durable pending-creation record until their assignment is
named. A creation that ends without a named assignment (failure, timeout, or
a killed controller whose `colab new` lived on) is resolved by the next lock
holder once no `colab new` for it runs: the sole unnamed assignment absent
from its pre-creation listing is bound to its name. No other path claims an
unnamed assignment, so one campaign's orphan is never attributed to another.
"""

from __future__ import annotations

import argparse
import contextlib
import enum
import fcntl
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

# `--project` resolves the colab group from this checkout whatever the controller's cwd;
# relative paths in a command still resolve from that cwd.
_UV_COLAB = ("uv", "run", "--project", str(Path(__file__).resolve().parents[2]), "--group", "colab")
_CLI_PREFIX = (*_UV_COLAB, "colab")
_CONTROL_PROCESS_GRACE_SECONDS = 15.0
_METADATA_TIMEOUT_SECONDS = 60.0
_NEW_TIMEOUT_SECONDS = 300.0
_STOP_TIMEOUT_SECONDS = 180.0
# A reclaimed VM is noticed only when a cell returns. Keep control cells short and run
# long jobs detached, polling them as in `runner.py`; bootstrap fits inside this bound.
MAX_EXEC_SECONDS = 600.0
# Matches `.agents/hooks/colab-session-monitor.py`'s NO_ACTIVE_SESSIONS constant.
NO_ACTIVE_SESSIONS = "[colab] No active sessions found on server."

_ALLOCATION_LIMIT_ENV = "SML_COLAB_MAX_ALLOCATIONS"
_DEFAULT_ALLOCATION_LIMIT = 2
_CREATION_LOCK_PATH = Path.home() / ".config/sml-colab/creation.lock"
_PENDING_CREATION_PATH = Path.home() / ".config/sml-colab/pending-creation.json"

# The CLI's terminal-loss wording; on its own it is not proof the VM is gone.
_LOST_SIGNATURE_PATTERNS = (
    re.compile(r"session\s+'[^']*'\s+appears to be lost", re.IGNORECASE),
    re.compile(r"session\s+'[^']*'\s+not found\.", re.IGNORECASE),
    re.compile(r"\b40[14]\b"),
)

# `[name] endpoint | Hardware: A100 | ...`; an orphaned assignment with no
# local binding lists `?` as the name.
_SESSION_LINE = re.compile(r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*(?P<rest>.+)$")

# The server refusing `colab new` at the account's session limit; it allocates nothing.
_SESSION_LIMIT_REFUSAL = re.compile(r"too many active sessions", re.IGNORECASE)

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _invoke(argv: Sequence[str]) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        list(argv), capture_output=True, text=True, timeout=_METADATA_TIMEOUT_SECONDS
    )


def _cli_argv(args: Sequence[str]) -> list[str]:
    return [*_CLI_PREFIX, *args]


class CreationRefused(RuntimeError):
    """Creation was refused before or by `colab new`: nothing was allocated."""


def is_disabled_gpu(gpu: str | None) -> bool:
    return gpu is not None and gpu.strip().casefold() == "a100"


@contextlib.contextmanager
def creation_lock() -> Iterator[None]:
    """Host-wide: held across creation and pending-creation resolution."""
    _CREATION_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(_CREATION_LOCK_PATH, os.O_CREAT | os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def allocation_limit() -> int:
    raw = os.environ.get(_ALLOCATION_LIMIT_ENV)
    if raw is None:
        return _DEFAULT_ALLOCATION_LIMIT
    try:
        limit = int(raw)
    except ValueError:
        limit = 0
    if limit < 1:
        raise ValueError(f"{_ALLOCATION_LIMIT_ENV} must be a positive integer, got {raw!r}")
    return limit


def creation_running(name: str) -> bool:
    """A `colab new` can outlive the controller that started it."""
    listing = subprocess.run(["ps", "-e", "-o", "args="], capture_output=True, text=True, check=True)
    needle = f"colab new --session {name}"
    return any(
        line.endswith(needle) or f"{needle} " in line for line in (raw.strip() for raw in listing.stdout.splitlines())
    )


def _write_pending_creation(name: str, baseline: Sequence[str]) -> None:
    _PENDING_CREATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(_PENDING_CREATION_PATH.parent), prefix=".pending-creation-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps({"name": name, "baseline": sorted(baseline)}))
        os.replace(tmp_name, _PENDING_CREATION_PATH)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


# Adoption needs the installed package's own state/client wiring: the CLI's
# text output never carries a session's proxy token.
_ADOPT_PYTHON_ARGV = (*_UV_COLAB, "python", "-")

ScriptRunner = Callable[[Sequence[str], str], "subprocess.CompletedProcess[str]"]


def _invoke_script(argv: Sequence[str], script: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        list(argv),
        input=script,
        capture_output=True,
        text=True,
        timeout=_METADATA_TIMEOUT_SECONDS,
    )


class Outcome(enum.Enum):
    OK = "ok"
    REFRESHED = "refreshed"
    RETRY_FAILED = "retry_failed"
    LOST = "lost"


@dataclass(frozen=True)
class RunResult:
    outcome: Outcome
    returncode: int
    stdout: str
    stderr: str

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome.value,
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


@dataclass(frozen=True)
class SessionRecord:

    name: str
    endpoint: str
    fields: dict[str, str]

    @property
    def hardware(self) -> str | None:
        return self.fields.get("Hardware")

    @property
    def shape(self) -> str | None:
        return self.fields.get("Shape")

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "endpoint": self.endpoint, "fields": dict(self.fields)}


def _looks_lost(result: "subprocess.CompletedProcess[str]") -> bool:
    if result.returncode == 0:
        return False
    haystack = f"{result.stdout}\n{result.stderr}"
    return any(pattern.search(haystack) for pattern in _LOST_SIGNATURE_PATTERNS)


class AllocationGone(RuntimeError):
    """The expected endpoint is absent from an authoritative assignment list."""


def _parse_sessions_output(stdout: str) -> list[SessionRecord]:
    records = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or line == NO_ACTIVE_SESSIONS:
            continue
        match = _SESSION_LINE.match(line)
        if match is None:
            continue
        fields: dict[str, str] = {}
        for part in match.group("rest").split("|"):
            key, sep, value = part.strip().partition(":")
            if sep:
                fields[key.strip()] = value.strip()
        records.append(SessionRecord(name=match.group("name"), endpoint=match.group("endpoint"), fields=fields))
    return records


def _named(records: Sequence[SessionRecord], name: str) -> SessionRecord | None:
    return next((record for record in records if record.name == name), None)


def _try_list(invoke: Runner) -> list[SessionRecord] | None:
    """None when the listing itself failed: inconclusive, never proof of absence."""
    try:
        result = invoke(_cli_argv(["sessions"]))
    except Exception:
        return None
    return _parse_sessions_output(result.stdout) if result.returncode == 0 else None


@dataclass(frozen=True)
class ReconnectResult:
    """Authoritative state of one expected server-side assignment."""

    alive: bool
    name: str
    endpoint: str

    def to_dict(self) -> dict[str, object]:
        return {"alive": self.alive, "name": self.name, "endpoint": self.endpoint}


def _reconnect_script(name: str, endpoint: str) -> str:
    """Bind the server's current proxy credentials to the expected endpoint."""
    return (
        "import json\n"
        "from colab_cli.common import State\n"
        "from colab_cli.state import SessionState\n"
        "\n"
        "state = State()\n"
        f"target_endpoint = {endpoint!r}\n"
        f"target_name = {name!r}\n"
        "assignments = state.client.list_assignments()\n"
        "match = next((a for a in assignments if a.endpoint == target_endpoint), None)\n"
        "if match is None:\n"
        "    print(json.dumps({'status': 'gone', 'name': target_name, 'endpoint': target_endpoint}))\n"
        "else:\n"
        "    existing = state.store.get(target_name)\n"
        "    active_endpoints = {a.endpoint for a in assignments}\n"
        "    if existing is not None and existing.endpoint != target_endpoint and existing.endpoint in active_endpoints:\n"
        "        print(json.dumps({'status': 'name_conflict', 'name': target_name, "
        "'endpoint': target_endpoint, 'bound_endpoint': existing.endpoint}))\n"
        "    else:\n"
        "        rpi = match.runtime_proxy_info\n"
        "        proxy = dict(url=rpi.url, token=rpi.token, token_expires_at=rpi.expires_at())\n"
        "        if existing is not None and existing.endpoint == target_endpoint:\n"
        "            session_state = existing.model_copy(update=proxy)\n"
        "        else:\n"
        "            session_state = SessionState(\n"
        "                name=target_name, endpoint=match.endpoint, **proxy,\n"
        "                variant=match.variant.name, accelerator=match.accelerator.value,\n"
        "                machine_shape=match.machine_shape.name,\n"
        "            )\n"
        "        state.store.add(session_state)\n"
        "        print(json.dumps({'status': 'alive', 'name': target_name, 'endpoint': target_endpoint}))\n"
    )


def reconnect(
    name: str,
    endpoint: str,
    *,
    script_runner: ScriptRunner | None = None,
) -> ReconnectResult:
    """Refresh credentials and local state for one exact allocation endpoint."""
    invoke_script = script_runner or _invoke_script
    result = invoke_script(_ADOPT_PYTHON_ARGV, _reconnect_script(name, endpoint))
    if result.returncode != 0:
        raise RuntimeError(f"assignment refresh failed (exit {result.returncode}): {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    status = payload.get("status")
    if status == "name_conflict":
        raise RuntimeError(
            f"session name {name!r} is bound to live endpoint {payload.get('bound_endpoint')!r}, "
            f"not expected endpoint {endpoint!r}"
        )
    if status not in ("alive", "gone"):
        raise RuntimeError(f"unexpected assignment refresh response: {payload!r}")
    return ReconnectResult(alive=status == "alive", name=name, endpoint=endpoint)


def _probe_endpoint_script(endpoint: str) -> str:
    """Read assignment authority without mutating local bindings."""
    return (
        "import json\n"
        "from colab_cli.common import State\n"
        f"target_endpoint = {endpoint!r}\n"
        "alive = any(a.endpoint == target_endpoint for a in State().client.list_assignments())\n"
        "print(json.dumps({'alive': alive, 'endpoint': target_endpoint}))\n"
    )


def probe_endpoint(endpoint: str, *, script_runner: ScriptRunner | None = None) -> bool:
    invoke_script = script_runner or _invoke_script
    result = invoke_script(_ADOPT_PYTHON_ARGV, _probe_endpoint_script(endpoint))
    if result.returncode != 0:
        raise RuntimeError(f"assignment probe failed (exit {result.returncode}): {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    if payload.get("endpoint") != endpoint or not isinstance(payload.get("alive"), bool):
        raise RuntimeError(f"unexpected assignment probe response: {payload!r}")
    return bool(payload["alive"])


def run(
    args: Sequence[str],
    *,
    session: str | None = None,
    session_endpoint: str | None = None,
    retry: bool = False,
    runner: Runner | None = None,
    script_runner: ScriptRunner | None = None,
) -> RunResult:
    """Run one CLI command, replaying only when explicitly allowed.

    An expected endpoint is checked and rebound before replay.
    """
    invoke = runner or _invoke
    argv = _cli_argv(args)

    prior_endpoint = session_endpoint
    if retry and session is not None and prior_endpoint is None:
        listed = _named(_try_list(invoke) or (), session)
        prior_endpoint = None if listed is None else listed.endpoint

    result = invoke(argv)
    if not retry or session is None or not _looks_lost(result):
        return RunResult(Outcome.OK, result.returncode, result.stdout, result.stderr)

    if prior_endpoint is not None:
        refreshed = reconnect(session, prior_endpoint, script_runner=script_runner)
        if not refreshed.alive:
            return RunResult(Outcome.LOST, result.returncode, result.stdout, result.stderr)
    else:
        listed = _try_list(invoke)
        if listed is not None and _named(listed, session) is None:
            return RunResult(Outcome.LOST, result.returncode, result.stdout, result.stderr)

    retried = invoke(argv)
    if retried.returncode != 0:
        return RunResult(Outcome.RETRY_FAILED, retried.returncode, retried.stdout, retried.stderr)
    return RunResult(Outcome.REFRESHED, retried.returncode, retried.stdout, retried.stderr)


def sessions(*, runner: Runner | None = None) -> list[SessionRecord]:
    result = run(["sessions"], runner=runner)
    if result.returncode != 0:
        raise RuntimeError(f"colab sessions failed (exit {result.returncode}): {(result.stderr or result.stdout).strip()}")
    return _parse_sessions_output(result.stdout)


def ensure(
    name: str,
    *,
    gpu: str | None,
    high_mem: bool = False,
    endpoint: str | None = None,
    runner: Runner | None = None,
    script_runner: ScriptRunner | None = None,
) -> SessionRecord:
    """Reuse/create initially, but never replace an expected allocation."""
    if is_disabled_gpu(gpu):
        raise CreationRefused("A100 is disabled due to cost; select L4 or another permitted host")
    if endpoint is not None:
        refreshed = reconnect(name, endpoint, script_runner=script_runner)
        if not refreshed.alive:
            raise AllocationGone(f"allocation endpoint {endpoint!r} is gone")
        return SessionRecord(name=name, endpoint=endpoint, fields={})

    limit = allocation_limit()
    with creation_lock():
        resolve_pending_creation(runner=runner, script_runner=script_runner)
        current = sessions(runner=runner)
        existing = _named(current, name)
        if existing is not None:
            return existing
        if len(current) >= limit:
            listed = ", ".join(sorted(f"{record.name}@{record.endpoint}" for record in current))
            raise CreationRefused(
                f"refusing to create session {name!r}: {len(current)} assignments are live "
                f"({listed}); {_ALLOCATION_LIMIT_ENV} is {limit}"
            )
        new_args = ["new", "--session", name]
        if gpu is not None:
            new_args.extend(["--gpu", gpu])
        if high_mem:
            new_args.append("--high-mem")
        invoke = runner or (
            lambda argv: subprocess.run(
                list(argv), capture_output=True, text=True, timeout=_NEW_TIMEOUT_SECONDS
            )
        )
        # Any exit short of a named assignment leaves the record for resolution.
        _write_pending_creation(name, [record.endpoint for record in current])
        result = run(new_args, session=name, retry=False, runner=invoke)
        if result.returncode != 0:
            output = (result.stderr or result.stdout).strip()
            if _SESSION_LIMIT_REFUSAL.search(f"{result.stderr}\n{result.stdout}"):
                _PENDING_CREATION_PATH.unlink(missing_ok=True)
                raise CreationRefused(f"server refused session {name!r}: {output}")
            raise RuntimeError(f"colab new failed (exit {result.returncode}): {output}")
        created = _named(sessions(runner=runner), name)
        if created is None:
            raise RuntimeError(f"session {name!r} did not appear in `colab sessions` after creation")
        _PENDING_CREATION_PATH.unlink(missing_ok=True)
        return created


def resolve_pending_creation(
    *,
    runner: Runner | None = None,
    script_runner: ScriptRunner | None = None,
    creating: Callable[[str], bool] | None = None,
) -> None:
    """Attribute an ended creation's assignment to its name. Caller holds
    `creation_lock`; raises `CreationRefused` while it cannot be resolved."""
    if not _PENDING_CREATION_PATH.exists():
        return
    pending = json.loads(_PENDING_CREATION_PATH.read_text())
    name = str(pending["name"])
    baseline = {str(endpoint) for endpoint in pending["baseline"]}
    if (creating or creation_running)(name):
        raise CreationRefused(f"`colab new` for session {name!r} is still running; retry after it exits")
    records = sessions(runner=runner)
    if _named(records, name) is None:
        orphans = [record for record in records if record.name == "?" and record.endpoint not in baseline]
        if len(orphans) > 1:
            listed = ", ".join(sorted(record.endpoint for record in orphans))
            raise CreationRefused(
                f"the ended creation of session {name!r} cannot be attributed among {len(orphans)} "
                f"unnamed assignments ({listed}); stop the strays by endpoint with `session.py stop`"
            )
        if orphans:
            reconnect(name, orphans[0].endpoint, script_runner=script_runner)
    _PENDING_CREATION_PATH.unlink(missing_ok=True)


def _orphan_adoption_name(endpoint: str) -> str:
    """Create a temporary valid name for an unnamed assignment."""
    return f"sml-orphan-{endpoint}"


def stop_named(
    name: str,
    *,
    endpoint: str | None = None,
    runner: Runner | None = None,
    script_runner: ScriptRunner | None = None,
) -> None:
    release_name = name
    if endpoint is not None:
        release_name = _orphan_adoption_name(endpoint)
        bound = reconnect(release_name, endpoint, script_runner=script_runner)
        if not bound.alive:
            return
    invoke = runner or (
        lambda argv: subprocess.run(
            list(argv), capture_output=True, text=True, timeout=_STOP_TIMEOUT_SECONDS
        )
    )
    result = run(
        ["stop", "--session", release_name],
        session=release_name,
        session_endpoint=endpoint,
        retry=False,
        runner=invoke,
        script_runner=script_runner,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"colab stop failed for {release_name!r} (exit {result.returncode}): "
            f"{(result.stderr or result.stdout).strip()}"
        )
    if endpoint is not None and probe_endpoint(endpoint, script_runner=script_runner):
        raise RuntimeError(f"colab stop returned success but endpoint {endpoint!r} is still assigned")




def poll(
    name: str,
    script: str,
    *,
    timeout: float,
    endpoint: str | None = None,
    runner: Runner | None = None,
    script_runner: ScriptRunner | None = None,
) -> RunResult:
    """Execute once, retaining the exact endpoint across control-channel failures."""
    if not 0 < timeout <= MAX_EXEC_SECONDS:
        raise ValueError(
            f"exec timeout must be in (0, {MAX_EXEC_SECONDS:.0f}] seconds: run long work detached "
            "on the VM and poll it with short cells"
        )
    invoke = runner or (
        lambda argv: subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=timeout + _CONTROL_PROCESS_GRACE_SECONDS,
        )
    )
    if endpoint is None:
        record = _named(sessions(runner=runner), name)
        if record is None:
            raise RuntimeError(
                f"session {name!r} has no named live assignment; "
                f"run scripts/colab/session.py adopt {name} --endpoint ENDPOINT to recover an orphan"
            )
        endpoint = record.endpoint
    refreshed = reconnect(name, endpoint, script_runner=script_runner)
    if not refreshed.alive:
        return RunResult(Outcome.LOST, 1, "", f"expected endpoint {endpoint!r} is absent")
    try:
        result = run(
            ["exec", "--session", name, "--file", str(script), "--timeout", str(timeout)],
            session=name,
            session_endpoint=endpoint,
            retry=False,
            runner=invoke,
            script_runner=script_runner,
        )
    except subprocess.TimeoutExpired as error:
        refreshed = reconnect(name, endpoint, script_runner=script_runner)
        if not refreshed.alive:
            return RunResult(Outcome.LOST, 1, "", f"expected endpoint {endpoint!r} disappeared")
        # TimeoutExpired carries captured output as bytes even under text=True.
        stdout, stderr = (
            value.decode(errors="replace") if isinstance(value, bytes) else value or ""
            for value in (error.stdout, error.stderr)
        )
        return RunResult(Outcome.RETRY_FAILED, 124, stdout, stderr or "control process timed out")
    if result.returncode == 0:
        return result
    refreshed = reconnect(name, endpoint, script_runner=script_runner)
    if not refreshed.alive:
        return RunResult(Outcome.LOST, result.returncode, result.stdout, result.stderr)
    return RunResult(Outcome.RETRY_FAILED, result.returncode, result.stdout, result.stderr)


@dataclass(frozen=True)
class AdoptionResult:
    name: str
    endpoint: str

    def to_dict(self) -> dict[str, object]:
        return {"name": self.name, "endpoint": self.endpoint}




def adopt(
    name: str,
    *,
    endpoint: str | None = None,
    runner: Runner | None = None,
    script_runner: ScriptRunner | None = None,
) -> AdoptionResult | None:
    """Bind one unambiguous orphaned assignment to `name`."""
    with creation_lock():
        resolve_pending_creation(runner=runner, script_runner=script_runner)
        orphans = [record for record in sessions(runner=runner) if record.name == "?"]
        if endpoint is not None:
            candidates = [record for record in orphans if record.endpoint == endpoint]
            if not candidates:
                raise RuntimeError(f"no orphaned assignment at endpoint {endpoint!r} to adopt")
        elif not orphans:
            return None
        elif len(orphans) > 1:
            listed = ", ".join(sorted(record.endpoint for record in orphans))
            raise RuntimeError(f"{len(orphans)} orphaned assignments found ({listed}); pass endpoint= to disambiguate")
        else:
            candidates = orphans

        target = candidates[0]
        refreshed = reconnect(name, target.endpoint, script_runner=script_runner)
        if not refreshed.alive:
            raise RuntimeError(f"orphaned assignment at endpoint {target.endpoint!r} vanished before adoption")
        return AdoptionResult(name=name, endpoint=target.endpoint)


def _exec_timeout(text: str) -> float:
    value = float(text)
    if not 0 < value <= MAX_EXEC_SECONDS:
        raise argparse.ArgumentTypeError(
            f"must be in (0, {MAX_EXEC_SECONDS:.0f}]; run long work detached on the VM and poll it"
        )
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("sessions", help="list live sessions as JSON")

    ensure_parser = sub.add_parser("ensure", help="reuse or create a session")
    ensure_parser.add_argument("name")
    hardware = ensure_parser.add_mutually_exclusive_group(required=True)
    hardware.add_argument("--cpu", action="store_true")
    hardware.add_argument("--gpu")
    ensure_parser.add_argument("--high-mem", action="store_true")

    stop_parser = sub.add_parser("stop", help="stop one exact allocation endpoint")
    stop_parser.add_argument("name")
    stop_parser.add_argument("endpoint")

    exec_parser = sub.add_parser(
        "exec-file",
        help="run a script file in the session's persistent Jupyter kernel",
        description=(
            "Execute a script in the session's persistent Jupyter kernel. Environment changes, "
            "globals, and imported modules can affect later exec-file calls. Only what the "
            "script itself prints is returned: a child process writing to the inherited "
            "stdout/stderr (subprocess.run without capture) is not, so capture its output "
            "(capture_output=True) and print it."
        ),
    )
    exec_parser.add_argument("name")
    exec_parser.add_argument("script")
    exec_parser.add_argument(
        "--timeout", type=_exec_timeout, required=True,
        help=f"seconds, at most {MAX_EXEC_SECONDS:.0f}: a cell is a control step, never the job",
    )

    adopt_parser = sub.add_parser("adopt", help="re-register an orphaned live assignment under a name")
    adopt_parser.add_argument("name")
    adopt_parser.add_argument("--endpoint", default=None, help="disambiguate when several orphans are listed")

    reconnect_parser = sub.add_parser("reconnect", help="refresh and bind one exact live endpoint")
    reconnect_parser.add_argument("name")
    reconnect_parser.add_argument("endpoint")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "sessions":
        payload: dict[str, object] = {"sessions": [record.to_dict() for record in sessions()]}
    elif args.command == "ensure":
        gpu = None if args.cpu else args.gpu
        record = ensure(args.name, gpu=gpu, high_mem=args.high_mem)
        payload = {"session": record.to_dict()}
    elif args.command == "stop":
        stop_named(args.name, endpoint=args.endpoint)
        payload = {"stopped": {"name": args.name, "endpoint": args.endpoint}}
    elif args.command == "exec-file":
        payload = poll(args.name, args.script, timeout=args.timeout).to_dict()
    elif args.command == "adopt":
        adopted = adopt(args.name, endpoint=args.endpoint)
        payload = {"adopted": adopted.to_dict() if adopted is not None else None}
    elif args.command == "reconnect":
        payload = {"reconnected": reconnect(args.name, args.endpoint).to_dict()}
    else:  # pragma: no cover - argparse enforces `choices` via subparsers
        raise AssertionError(f"unhandled command {args.command!r}")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
