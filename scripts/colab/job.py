"""Atomic state and a cross-process launch fence allow detached submissions to be replayed after
control loss or kernel restart. Durable output determines completion; workers receive only
bounded bearer capabilities."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import closing, contextmanager
from email.message import Message
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator, Mapping, Protocol, Sequence

# Chunk size bounds retransmission, not service capacity; keep it a multiple of 256 KiB.
_CHUNK_SIZE = 64 * 1024 * 1024


class PublishError(RuntimeError):
    """Manifest, upload response, or protocol violation."""


class _Response(Protocol):
    @property
    def status(self) -> int: ...
    @property
    def headers(self) -> Message | Mapping[str, str]: ...
    def read(self) -> bytes: ...
    def close(self) -> None: ...


Opener = Callable[[urllib.request.Request], _Response]
Runner = Callable[[str, str], "subprocess.CompletedProcess[str]"]


def execution_sha256(
    campaign_id: str,
    unit_id: str,
    inputs: Sequence[tuple[str, str]],
    commands: Sequence[str],
    outputs: str,
    output_key: str,
) -> str:
    """All controllers derive execution_sha256 from campaign, unit, staged (key, path) pairs,
    commands, output directory, and completion key."""
    payload = {
        "campaign_id": campaign_id,
        "unit_id": unit_id,
        "inputs": [{"key": key, "path": path} for key, path in inputs],
        "commands": list(commands),
        "outputs": outputs,
        "output_key": output_key,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


WORK_ROOT = "/content/campaign"


def unit_manifest(
    campaign_id: str,
    unit_id: str,
    inputs: Sequence[tuple[str, str, str]],
    commands: Sequence[str],
    output_dir: str,
    output_key: str,
    publish_url: str,
    failure_key: str,
    failure_url: str,
) -> dict[str, object]:
    return {
        "campaign_id": campaign_id,
        "execution_sha256": execution_sha256(
            campaign_id, unit_id, [(key, path) for key, path, _url in inputs], commands, output_dir, output_key,
        ),
        "work_root": WORK_ROOT,
        "unit_id": unit_id,
        "inputs": {path: url for _key, path, url in inputs},
        "commands": list(commands),
        "output_dir": output_dir,
        "publish_url": publish_url,
        "failure_key": failure_key,
        "failure_url": failure_url,
    }


def _default_opener(request: urllib.request.Request) -> _Response:
    """Return HTTPError as a response: 308 is normal mid-upload."""
    try:
        return urllib.request.urlopen(request)
    except urllib.error.HTTPError as error:
        return error


def _default_runner(line: str, cwd: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(line, shell=True, cwd=cwd, check=True)


# A valid V4 URL can succeed unchanged after 403 SignatureDoesNotMatch.
_SIGNATURE_ATTEMPTS = 8


@contextmanager
def _signed_open(open_: Opener, request: Callable[[], urllib.request.Request]) -> Iterator[_Response]:
    for attempt in range(_SIGNATURE_ATTEMPTS):
        with closing(open_(request())) as response:
            if (response.status != 403 or attempt + 1 == _SIGNATURE_ATTEMPTS
                    or b"SignatureDoesNotMatch" not in response.read()):
                yield response
                return
        time.sleep(1.0 + attempt)


def fetch_if_absent(path: str | Path, url: str, *, opener: Opener | None = None) -> None:
    destination = Path(path)
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    open_ = opener or _default_opener
    with _signed_open(open_, lambda: urllib.request.Request(url, method="GET")) as response:
        status = response.status
        if status not in (200, 206):
            # Never expose bearer URLs in tracebacks: the CLI persists kernel stdout.
            raise PublishError(f"fetch to {destination} failed with status {status}")
        # Atomic rename keeps partial downloads out of the cache after interruption.
        fd, tmp_name = tempfile.mkstemp(dir=str(destination.parent), prefix=f".{destination.name}.", suffix=".part")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(response.read())
            os.replace(tmp_name, destination)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise


def _run_checked(command: str, cwd: str, runner: Runner | None, context: str) -> None:
    try:
        (runner or _default_runner)(command, cwd)
    except subprocess.CalledProcessError as error:
        raise PublishError(f"{context} (exit {error.returncode})") from error


def run_commands(commands: Sequence[str], cwd: str, *, runner: Runner | None = None) -> None:
    for line in commands:
        _run_checked(line, cwd, runner, f"command failed: {line}")


def make_archive(work_root: str, output_dir: str, archive_path: str) -> None:
    """Pack in-process because a packer may be absent; gzip matches runner.py’s object suffix."""
    try:
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(Path(work_root) / output_dir, arcname=output_dir, recursive=True)
    except (OSError, tarfile.TarError) as error:
        raise PublishError(f"archive step failed: {error}") from error


def open_resumable_session(publish_url: str, *, opener: Opener | None = None) -> str:
    """The session URI authorizes transfer beyond signed URL expiry. V4 requires both headers; a
    201 starts the session, but x-goog-if-generation-match: 0 rejects existing keys only at
    finalization (412)."""
    open_ = opener or _default_opener
    with _signed_open(
        open_,
        lambda: urllib.request.Request(
            publish_url,
            data=b"",
            method="POST",
            headers={
                "x-goog-resumable": "start",
                "x-goog-if-generation-match": "0",
                "Content-Length": "0",
            },
        ),
    ) as response:
        status = response.status
        location = response.headers.get("Location")
    if status not in (200, 201):
        raise PublishError(f"resumable session start failed with status {status}")
    if not location:
        raise PublishError(f"resumable session start returned no Location header (status {status})")
    return location


_RANGE_END = re.compile(r"bytes=0-(\d+)")
_SIGNED_URL = re.compile(r"(?i)(https?://[^\s\"'<>?]+)\?[^\s\"'<>]+")
_AUTH_HEADER = re.compile(
    r"""(?i)(authorization["']?\s*:\s*["']?(?:bearer|basic)\s+)[^\s,;"']+"""
)
_SECRET_FIELD = re.compile(
    r"""(?i)(\b(?:[\w-]+[_-])?(?:token|secret|password|credential|signature|api[_-]?key|"""
    r"""private[_-]?key|access[_-]?key)\b["']?\s*[=:]\s*)"""
    r"""(?:"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s,;"']+)"""
)
_LOG_TAIL_BYTES = 16 * 1024

_MAX_ZERO_PROGRESS_ROUNDS = 20


def resumable_upload(
    archive_path: str | Path,
    session_uri: str,
    *,
    opener: Opener | None = None,
    chunk_size: int = _CHUNK_SIZE,
) -> str:
    """Resume from the 308 Range, not bytes sent: commits can be partial. Missing Range means
    nothing persisted; retry the same offset."""
    open_ = opener or _default_opener
    path = Path(archive_path)
    total = path.stat().st_size
    digest = hashlib.sha256()
    offset = 0
    zero_progress_rounds = 0
    with path.open("rb") as stream:
        while offset < total:
            stream.seek(offset)
            chunk = stream.read(chunk_size)
            end = offset + len(chunk) - 1
            response = open_(
                urllib.request.Request(
                    session_uri,
                    data=chunk,
                    method="PUT",
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{total}",
                    },
                )
            )
            with closing(response):
                status = response.status
                range_header = response.headers.get("Range")
            if status in (200, 201):
                digest.update(chunk)
                offset += len(chunk)
                break
            if status != 308:
                raise PublishError(f"resumable upload PUT failed with status {status}")
            if range_header is None:
                committed_end = offset - 1
            else:
                match = _RANGE_END.match(range_header)
                if match is None:
                    raise PublishError(f"308 response has an unparseable Range header: {range_header!r}")
                committed_end = int(match.group(1))
            progress = committed_end + 1 - offset
            if progress <= 0:
                zero_progress_rounds += 1
                if zero_progress_rounds >= _MAX_ZERO_PROGRESS_ROUNDS:
                    raise PublishError("resumable upload made no progress after repeated 308 responses")
                continue
            zero_progress_rounds = 0
            digest.update(chunk[:progress])
            offset = committed_end + 1
    if offset != total:
        raise PublishError("resumable upload ended before the full archive committed")
    return digest.hexdigest()


def _check_relative(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise PublishError(f"{field} must be a non-empty relative path: {value!r}")
    pure = PurePosixPath(value)
    if pure.is_absolute() or not pure.parts or ".." in pure.parts:
        raise PublishError(f"{field} must be relative with no '..': {value!r}")
    return value


def _prepare(
    manifest: Mapping[str, object],
    *,
    opener: Opener | None = None,
    runner: Runner | None = None,
) -> Path:
    open_ = opener or _default_opener
    run_ = runner or _default_runner
    work_root = Path(str(manifest["work_root"]))
    output_dir = _check_relative(manifest["output_dir"], field="manifest output_dir")
    work_root.mkdir(parents=True, exist_ok=True)
    for relative_path, url in dict(manifest.get("inputs") or {}).items():
        checked = _check_relative(relative_path, field="manifest inputs[] path")
        fetch_if_absent(work_root / checked, str(url), opener=open_)
    run_commands([str(c) for c in manifest.get("commands") or []], str(work_root), runner=run_)
    # A separate immutable snapshot lets the next unit reuse its output directory.
    archive_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(manifest.get("unit_id") or "unit"))
    fd, archive = tempfile.mkstemp(prefix=f"{archive_name}-", suffix=".tar.gz", dir=work_root)
    os.close(fd)
    archive_path = Path(archive)
    try:
        make_archive(str(work_root), output_dir, str(archive_path))
    except BaseException:
        archive_path.unlink(missing_ok=True)
        raise
    return archive_path


def _upload(archive_path: Path, publish_url: str, *, opener: Opener | None = None) -> dict[str, object]:
    session_uri = open_resumable_session(publish_url, opener=opener)
    sha256 = resumable_upload(archive_path, session_uri, opener=opener)
    return {"sha256": sha256, "byte_count": archive_path.stat().st_size}


def _publish_archive(archive: Path, url: str, opener: Opener | None) -> dict[str, object]:
    try:
        return _upload(archive, url, opener=opener)
    finally:
        archive.unlink(missing_ok=True)


def _publish_failure_evidence(manifest: Mapping[str, object], *, opener: Opener | None = None) -> dict[str, object]:
    """Publish failed output to the failure key, never the completion key, before reporting
    failed: the host then releases the VM."""
    work_root = Path(str(manifest["work_root"]))
    output_dir = _check_relative(manifest["output_dir"], field="manifest output_dir")
    if not (work_root / output_dir).is_dir():
        return {}
    fd, archive = tempfile.mkstemp(prefix="failure-", suffix=".tar.gz", dir=work_root)
    os.close(fd)
    try:
        make_archive(str(work_root), output_dir, archive)
        receipt = _publish_archive(Path(archive), str(manifest["failure_url"]), opener)
    except Exception as error:
        Path(archive).unlink(missing_ok=True)
        return {"evidence_error": f"{type(error).__name__}: {error}"}
    return {"evidence": {"key": str(manifest["failure_key"]), **receipt}}


_ID_PATTERN = re.compile(r"\A[A-Za-z0-9_-]+\Z")


def _check_id(value: object, *, field: str) -> str:
    if not isinstance(value, str) or not _ID_PATTERN.match(value):
        raise PublishError(f"{field} must be an id in [A-Za-z0-9_-]: {value!r}")
    return value


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-", suffix=".tmp")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w") as stream:
            json.dump(dict(payload), stream, sort_keys=True)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _job_directory(manifest: Mapping[str, object]) -> Path:
    campaign_id = _check_id(manifest.get("campaign_id"), field="manifest campaign_id")
    unit_id = _check_id(manifest.get("unit_id"), field="manifest unit_id")
    return Path(str(manifest["work_root"])) / ".sml-jobs" / campaign_id / unit_id


def _read_state(job_directory: Path) -> dict[str, object]:
    path = job_directory / "state.json"
    if not path.exists():
        return {"state": "unknown"}
    try:
        payload = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError) as error:
        return {"state": "unreadable", "error": str(error)}
    return payload if isinstance(payload, dict) else {"state": "unreadable"}


def _diagnostic_receipt(directory: Path, state: Mapping[str, object]) -> dict[str, object]:
    receipt: dict[str, object] = {"state": state.get("state", "unknown")}
    error = state.get("error")
    if isinstance(error, str) and error:
        receipt["error"] = _bounded_diagnostic(error)
    evidence = state.get("evidence")
    if isinstance(evidence, dict) and isinstance(evidence.get("key"), str):
        receipt["failure_key"] = evidence["key"]
    evidence_error = state.get("evidence_error")
    if isinstance(evidence_error, str) and evidence_error:
        receipt["evidence_error"] = _bounded_diagnostic(evidence_error)
    try:
        with (directory / "worker.log").open("rb") as log:
            log.seek(0, os.SEEK_END)
            offset = max(0, log.tell() - _LOG_TAIL_BYTES)
            log.seek(offset)
            raw_tail = log.read()
            if offset:
                # A partial first line may have lost a secret's field name.
                raw_tail = raw_tail.partition(b"\n")[2]
            tail = raw_tail.decode("utf-8", errors="replace")
    except OSError:
        tail = ""
    if tail:
        receipt["log_tail"] = _bounded_diagnostic(tail)
    return receipt


def _bounded_diagnostic(text: str) -> str:
    return _redact(text).encode("utf-8")[-_LOG_TAIL_BYTES:].decode("utf-8", errors="ignore")


def _redact(text: str) -> str:
    text = _SIGNED_URL.sub(r"\1?[REDACTED]", text)
    text = _AUTH_HEADER.sub(r"\1[REDACTED]", text)
    return _SECRET_FIELD.sub(r"\1[REDACTED]", text)


def _process_identity(pid: int) -> str | None:
    """Linux PID plus process start tick; zombies count as exited."""
    try:
        suffix = Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()
        if suffix[0] == "Z":
            try:
                os.waitpid(pid, os.WNOHANG)
            except (ChildProcessError, OSError):
                pass
            return None
        return f"{pid}:{suffix[19]}"
    except (IndexError, OSError):
        return None


def _worker(manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text())
    job_directory = manifest_path.parent
    state_path = job_directory / "state.json"
    unit_id = _check_id(manifest.get("unit_id"), field="manifest unit_id")
    execution_sha256 = str(manifest["execution_sha256"])
    common = {"unit_id": unit_id, "execution_sha256": execution_sha256}
    _atomic_json(
        state_path,
        {
            "state": "running",
            **common,
            "pid": os.getpid(),
            "process_identity": _process_identity(os.getpid()),
        },
    )
    try:
        archive = _prepare(manifest)
    except BaseException as error:
        failure = {"state": "failed", **common, "error": f"{type(error).__name__}: {error}"}
        _atomic_json(state_path, {**failure, **_publish_failure_evidence(manifest)})
        manifest_path.unlink(missing_ok=True)
        return 1

    snapshot = {
        "archive_path": str(archive),
        "pid": os.getpid(),
        "process_identity": _process_identity(os.getpid()),
    }
    _atomic_json(state_path, {"state": "snapshot_ready", **common, **snapshot})
    try:
        _atomic_json(
            state_path,
            {
                "state": "uploading",
                **common,
                **snapshot,
                "pid": os.getpid(),
                "process_identity": _process_identity(os.getpid()),
            },
        )
        receipt = _upload(archive, str(manifest["publish_url"]))
    except BaseException as error:
        _atomic_json(
            state_path,
            {"state": "publication_failed", **common, **snapshot, "error": f"{type(error).__name__}: {error}"},
        )
        return 1
    finally:
        manifest_path.unlink(missing_ok=True)

    archive.unlink(missing_ok=True)
    _atomic_json(state_path, {"state": "published", **common, **receipt})
    return 0


def _publisher(manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text())
    job_directory = manifest_path.parent
    state_path = job_directory / "state.json"
    archive = Path(str(manifest["archive_path"]))
    common = {
        "unit_id": str(manifest["unit_id"]),
        "execution_sha256": str(manifest["execution_sha256"]),
        "archive_path": str(archive),
    }
    try:
        _atomic_json(
            state_path,
            {
                "state": "uploading",
                **common,
                "pid": os.getpid(),
                "process_identity": _process_identity(os.getpid()),
            },
        )
        receipt = _upload(archive, str(manifest["publish_url"]))
    except BaseException as error:
        _atomic_json(
            state_path,
            {"state": "publication_failed", **common, "error": f"{type(error).__name__}: {error}"},
        )
        return 1
    finally:
        manifest_path.unlink(missing_ok=True)
        (job_directory / "publication.lock").unlink(missing_ok=True)
    archive.unlink(missing_ok=True)
    _atomic_json(state_path, {"state": "published", **common, **receipt})
    return 0


class Pipeline:
    def __init__(self, source_path: str) -> None:
        self._source_path = source_path
        self._jobs: set[Path] = set()

    def _spawn(self, mode: str, manifest_path: Path, job_directory: Path, state: Mapping[str, object]) -> None:
        log = open(job_directory / "worker.log", "ab", buffering=0)
        try:
            process = subprocess.Popen(
                [sys.executable, self._source_path, mode, str(manifest_path)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            pid = getattr(process, "pid", None)
            current = _read_state(job_directory)
            if isinstance(pid, int) and current.get("state") == state.get("state"):
                _atomic_json(
                    job_directory / "state.json",
                    {**current, "pid": pid, "process_identity": _process_identity(pid)},
                )
        except BaseException as error:
            _atomic_json(
                job_directory / "state.json",
                {**state, "state": "failed", "error": f"launch failed: {error}"},
            )
            raise
        finally:
            log.close()

    def submit(self, manifest: Mapping[str, object]) -> dict[str, object]:
        job_directory = _job_directory(manifest)
        unit_id = _check_id(manifest.get("unit_id"), field="manifest unit_id")
        execution_sha256 = str(manifest["execution_sha256"])
        common = {"unit_id": unit_id, "execution_sha256": execution_sha256}
        job_directory.mkdir(parents=True, exist_ok=True)
        self._jobs.add(job_directory)
        with (job_directory / "launch.lock").open("a") as launch_lock:
            fcntl.flock(launch_lock, fcntl.LOCK_EX)
            state = _read_state(job_directory)
            if state.get("state") != "unknown":
                existing_identity = state.get("execution_sha256")
                if existing_identity != execution_sha256:
                    raise PublishError(
                        f"unit {unit_id!r} already exists with execution identity {existing_identity!r}"
                    )
                return {"unit_id": unit_id, **state}
            manifest_path = job_directory / "manifest.json"
            _atomic_json(manifest_path, manifest)
            state = {"state": "launching", **common}
            _atomic_json(job_directory / "state.json", state)
            self._spawn("worker", manifest_path, job_directory, state)
            return {"state": "accepted", **common}

    def retry_publication(
        self,
        campaign_id: str,
        unit_id: str,
        work_root: str,
        execution_sha256: str,
        publish_url: str,
    ) -> dict[str, object]:
        manifest = {"campaign_id": campaign_id, "unit_id": unit_id, "work_root": work_root}
        job_directory = _job_directory(manifest)
        state = _read_state(job_directory)
        if state.get("execution_sha256") != execution_sha256:
            raise PublishError(f"unit {unit_id!r} execution identity changed during publication recovery")
        if state.get("state") != "publication_failed":
            return {"unit_id": unit_id, **state}
        archive = Path(str(state["archive_path"]))
        if not archive.is_file():
            raise PublishError(f"unit {unit_id!r} has no retained snapshot to publish")
        publication_manifest = {
            "unit_id": unit_id,
            "execution_sha256": execution_sha256,
            "archive_path": str(archive),
            "publish_url": publish_url,
        }
        lock_path = job_directory / "publication.lock"
        try:
            lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return {"unit_id": unit_id, **state}
        os.close(lock_fd)
        manifest_path = job_directory / "publication.json"
        _atomic_json(manifest_path, publication_manifest)
        starting = {**state, "state": "publication_starting"}
        _atomic_json(job_directory / "state.json", starting)
        try:
            self._spawn("publisher", manifest_path, job_directory, starting)
        except BaseException as error:
            lock_path.unlink(missing_ok=True)
            _atomic_json(
                job_directory / "state.json",
                {**state, "state": "publication_failed", "error": f"publication launch failed: {error}"},
            )
            raise
        return {"unit_id": unit_id, **starting}

    def status(
        self,
        campaign_id: str,
        unit_id: str,
        work_root: str,
        execution_sha256: str,
    ) -> dict[str, object]:
        manifest = {"campaign_id": campaign_id, "unit_id": unit_id, "work_root": work_root}
        job_directory = _job_directory(manifest)
        self._jobs.add(job_directory)
        state = _read_state(job_directory)
        existing_identity = state.get("execution_sha256")
        if existing_identity is not None and existing_identity != execution_sha256:
            raise PublishError(f"unit {unit_id!r} execution identity changed")
        pid = state.get("pid")
        identity = state.get("process_identity")
        active_states = ("launching", "running", "snapshot_ready", "uploading", "publication_starting")
        if state.get("state") in active_states:
            if isinstance(pid, int) and identity is not None and _process_identity(pid) != identity:
                archive = Path(str(state.get("archive_path", "")))
                if state.get("state") in ("snapshot_ready", "uploading", "publication_starting") and archive.is_file():
                    state = {
                        **state,
                        "state": "publication_failed",
                        "error": "publisher process died; retained snapshot is recoverable",
                    }
                    (Path(work_root) / ".sml-jobs" / campaign_id / unit_id / "publication.lock").unlink(
                        missing_ok=True
                    )
                else:
                    state = {**state, "state": "failed", "error": "recorded worker process died"}
                _atomic_json(job_directory / "state.json", state)
        return {"unit_id": unit_id, **state}

    def close(self) -> dict[str, dict[str, object]]:
        receipts: dict[str, dict[str, object]] = {}
        for directory in self._jobs:
            state = _read_state(directory)
            if state.get("state") == "published":
                receipts[directory.name] = {
                    key: state[key] for key in ("sha256", "byte_count") if key in state
                }
            elif state.get("state") in ("failed", "publication_failed"):
                receipts[directory.name] = _diagnostic_receipt(directory, state)
        return receipts


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 2 or arguments[0] not in ("worker", "publisher"):
        raise SystemExit("usage: job.py {worker|publisher} MANIFEST")
    entrypoint = _worker if arguments[0] == "worker" else _publisher
    return entrypoint(Path(arguments[1]))


if __name__ == "__main__":
    raise SystemExit(main())
