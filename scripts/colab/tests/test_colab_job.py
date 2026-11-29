from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from typing import Sequence

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "scripts/colab/job.py"


def _module():
    spec = importlib.util.spec_from_file_location("colab_job", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


job = _module()


class FakeResponse:
    """Minimal urllib-response duck type: status, headers, and a body."""

    def __init__(self, status: int, headers: dict[str, str] | None = None, body: bytes = b"") -> None:
        self.status = status
        self.headers = headers or {}
        self._body = body
        self.closed = False

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        self.closed = True


class FakeOpener:
    """Records every request and answers from a queue of canned responses."""

    def __init__(self, responses: Sequence[FakeResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[object] = []

    def __call__(self, request: object) -> FakeResponse:
        self.requests.append(request)
        return self._responses.pop(0)


class RecordingRunner:
    """Runs nothing; records `(line, cwd)` and returns/raises canned outcomes."""

    def __init__(self, outcomes: Sequence[object] | None = None) -> None:
        self._outcomes = list(outcomes or [])
        self.calls: list[tuple[str, str]] = []

    def __call__(self, line: str, cwd: str) -> "subprocess.CompletedProcess[str]":
        self.calls.append((line, cwd))
        outcome = self._outcomes.pop(0) if self._outcomes else subprocess.CompletedProcess([line], 0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_fetch_if_absent_skips_an_existing_file(tmp_path: Path) -> None:
    destination = tmp_path / "input.bin"
    destination.write_bytes(b"already-here")
    opener = FakeOpener([])  # must never be called

    job.fetch_if_absent(destination, "https://example/input.bin", opener=opener)

    assert destination.read_bytes() == b"already-here"
    assert opener.requests == []


def test_fetch_if_absent_raises_on_a_non_success_status(tmp_path: Path) -> None:
    destination = tmp_path / "input.bin"
    url = "https://example/input.bin?x-goog-signature=deadbeef"
    opener = FakeOpener([FakeResponse(403, body=b"denied")])

    with pytest.raises(job.PublishError, match="403") as excinfo:
        job.fetch_if_absent(destination, url, opener=opener)

    assert not destination.exists()
    assert "x-goog-signature" not in str(excinfo.value)
    assert str(destination) in str(excinfo.value)


def test_fetch_if_absent_resends_a_request_whose_valid_signature_the_service_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service intermittently answers a valid capability with `SignatureDoesNotMatch`;
    the same URL is accepted later. Other refusals are not retried."""
    monkeypatch.setattr(job.time, "sleep", lambda seconds: None)
    rejected = b"<Error><Code>SignatureDoesNotMatch</Code></Error>"
    destination = tmp_path / "input.bin"
    opener = FakeOpener([
        FakeResponse(403, body=rejected), FakeResponse(403, body=rejected),
        FakeResponse(200, body=b"fresh-bytes"),
    ])
    job.fetch_if_absent(destination, "https://example/input.bin", opener=opener)
    assert destination.read_bytes() == b"fresh-bytes"
    assert len(opener.requests) == 3

    denied = FakeOpener([FakeResponse(403, body=b"<Error><Code>AccessDenied</Code></Error>")])
    with pytest.raises(job.PublishError, match="403"):
        job.fetch_if_absent(tmp_path / "other.bin", "https://example/other.bin", opener=denied)
    assert len(denied.requests) == 1



def test_fetch_if_absent_leaves_no_partial_file_on_a_write_failure(tmp_path: Path) -> None:
    destination = tmp_path / "input.bin"

    class _ExplodingResponse(FakeResponse):
        def read(self) -> bytes:
            raise OSError("connection reset")

    opener = FakeOpener([_ExplodingResponse(200)])

    with pytest.raises(OSError):
        job.fetch_if_absent(destination, "https://example/input.bin", opener=opener)

    assert not destination.exists()
    # No stray `.input.bin.*.part` left in the directory either.
    assert list(tmp_path.iterdir()) == []


def test_run_commands_stops_before_the_archive_on_a_failing_command(tmp_path: Path) -> None:
    runner = RecordingRunner([subprocess.CompletedProcess(["a"], 0), subprocess.CalledProcessError(1, "b")])

    with pytest.raises(job.PublishError, match="command failed"):
        job.run_commands(["a", "b", "c"], str(tmp_path), runner=runner)

    assert [call[0] for call in runner.calls] == ["a", "b"]


def test_make_archive_packs_the_output_directory_without_an_external_compressor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "out/nested").mkdir(parents=True)
    (tmp_path / "out/nested/value").write_bytes(b"payload")
    archive = tmp_path / "unit.tar.gz"

    def _no_subprocess(*args: object, **kwargs: object) -> None:
        raise AssertionError("archiving must not shell out")

    monkeypatch.setattr(job.subprocess, "run", _no_subprocess)
    job.make_archive(str(tmp_path), "out", str(archive))

    with tarfile.open(archive, "r:gz") as packed:
        assert packed.extractfile("out/nested/value").read() == b"payload"


def test_open_resumable_session_requires_a_location_header() -> None:
    opener = FakeOpener([FakeResponse(200, headers={})])

    with pytest.raises(job.PublishError, match="no Location header"):
        job.open_resumable_session("https://example/publish", opener=opener)


def test_open_resumable_session_rejects_a_non_success_status_even_with_a_location(tmp_path: Path) -> None:
    opener = FakeOpener([FakeResponse(302, headers={"Location": "https://evil.example/session"})])

    with pytest.raises(job.PublishError, match="status 302"):
        job.open_resumable_session("https://example/publish", opener=opener)


def test_resumable_upload_resumes_after_a_308_with_a_range_header(tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar.gz"
    payload = b"0123456789abcdef"  # 16 bytes
    archive.write_bytes(payload)
    opener = FakeOpener(
        [
            FakeResponse(308, headers={"Range": "bytes=0-9"}),
            FakeResponse(200),
        ]
    )

    sha256 = job.resumable_upload(archive, "https://upload.example/session-1", opener=opener, chunk_size=len(payload))

    assert sha256 == hashlib.sha256(payload).hexdigest()
    assert len(opener.requests) == 2
    second_request = opener.requests[1]
    assert second_request.data == payload[10:]
    assert second_request.get_header("Content-range") == f"bytes 10-{len(payload) - 1}/{len(payload)}"


def test_resumable_upload_treats_a_missing_range_on_308_as_zero_progress(tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar.gz"
    payload = b"unit-output-bytes"
    archive.write_bytes(payload)
    opener = FakeOpener(
        [
            FakeResponse(308, headers={}),
            FakeResponse(200),
        ]
    )

    sha256 = job.resumable_upload(archive, "https://upload.example/session-1", opener=opener)

    assert sha256 == hashlib.sha256(payload).hexdigest()
    assert len(opener.requests) == 2
    assert opener.requests[0].get_header("Content-range") == opener.requests[1].get_header("Content-range")


def test_resumable_upload_gives_up_after_repeated_zero_progress(tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar.gz"
    archive.write_bytes(b"unit-output-bytes")
    opener = FakeOpener([FakeResponse(308, headers={}) for _ in range(job._MAX_ZERO_PROGRESS_ROUNDS)])

    with pytest.raises(job.PublishError, match="no progress"):
        job.resumable_upload(archive, "https://upload.example/session-1", opener=opener)

    assert len(opener.requests) == job._MAX_ZERO_PROGRESS_ROUNDS


def test_resumable_upload_rejects_an_unexpected_status(tmp_path: Path) -> None:
    archive = tmp_path / "archive.tar.gz"
    archive.write_bytes(b"bytes")
    opener = FakeOpener([FakeResponse(500)])

    with pytest.raises(job.PublishError, match="status 500"):
        job.resumable_upload(archive, "https://upload.example/session-1", opener=opener)


def _manifest(tmp_path: Path) -> dict[str, object]:
    return {
        "campaign_id": "camp-1",
        "execution_sha256": "a" * 64,
        "work_root": str(tmp_path / "campaign"),
        "unit_id": "unit-a",
        "inputs": {},
        "commands": ["mkdir -p out"],
        "output_dir": "out",
        "publish_url": "https://example/publish",
        "failure_key": "runs/camp-1/unit-a/failures/100.tar.gz",
        "failure_url": "https://example/failure",
    }


def test_replayed_submit_and_new_kernel_spawn_exactly_one_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    spawns: list[list[str]] = []

    class FakeProcess:
        def __init__(self, argv, **kwargs):
            spawns.append(list(argv))

    monkeypatch.setattr(job.subprocess, "Popen", FakeProcess)
    manifest = _manifest(tmp_path)
    first = job.Pipeline(str(MODULE_PATH))

    assert first.submit(manifest) == {
        "state": "accepted",
        "unit_id": "unit-a",
        "execution_sha256": "a" * 64,
    }
    assert first.submit(manifest)["state"] == "launching"
    restarted_kernel = job.Pipeline(str(MODULE_PATH))
    assert restarted_kernel.submit(manifest)["state"] == "launching"

    assert len(spawns) == 1
    assert spawns[0][1] == str(MODULE_PATH)


def test_concurrent_kernel_submissions_are_fenced_to_one_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    entered_spawn = threading.Event()
    release_spawn = threading.Event()
    spawns: list[str] = []

    def spawn(self, mode, manifest_path, job_directory, state):
        spawns.append(mode)
        entered_spawn.set()
        assert release_spawn.wait(2)

    monkeypatch.setattr(job.Pipeline, "_spawn", spawn)
    results: list[dict[str, object]] = []
    first = threading.Thread(target=lambda: results.append(job.Pipeline(str(MODULE_PATH)).submit(manifest)))
    second = threading.Thread(target=lambda: results.append(job.Pipeline(str(MODULE_PATH)).submit(manifest)))
    first.start()
    assert entered_spawn.wait(2)
    second.start()
    release_spawn.set()
    first.join(2)
    second.join(2)

    assert spawns == ["worker"]
    assert sorted(result["state"] for result in results) == ["accepted", "launching"]


def test_same_unit_with_changed_execution_identity_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(job.subprocess, "Popen", lambda *args, **kwargs: object())
    manifest = _manifest(tmp_path)
    pipeline = job.Pipeline(str(MODULE_PATH))
    pipeline.submit(manifest)
    changed = {**manifest, "execution_sha256": "b" * 64}

    with pytest.raises(job.PublishError, match="execution identity"):
        pipeline.submit(changed)


def test_publication_failure_retains_snapshot_for_publication_only_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    job_directory = job._job_directory(manifest)
    manifest_path = job_directory / "manifest.json"
    job._atomic_json(manifest_path, manifest)

    def prepare(payload, **kwargs):
        archive = job_directory / "snapshot.tar.gz"
        archive.write_bytes(b"snapshot")
        return archive

    monkeypatch.setattr(job, "_prepare", prepare)
    monkeypatch.setattr(job, "_upload", lambda *args, **kwargs: (_ for _ in ()).throw(job.PublishError("drop")))
    assert job._worker(manifest_path) == 1
    failed = job._read_state(job_directory)
    assert failed["state"] == "publication_failed"
    assert Path(str(failed["archive_path"])).read_bytes() == b"snapshot"
    assert not manifest_path.exists()

    spawns: list[list[str]] = []
    monkeypatch.setattr(
        job.subprocess,
        "Popen",
        lambda argv, **kwargs: spawns.append(list(argv)) or object(),
    )
    pipeline = job.Pipeline(str(MODULE_PATH))
    first_retry = pipeline.retry_publication(
        "camp-1", "unit-a", str(tmp_path / "campaign"), "a" * 64, "https://example/new-capability"
    )
    second_retry = pipeline.retry_publication(
        "camp-1", "unit-a", str(tmp_path / "campaign"), "a" * 64, "https://example/new-capability"
    )
    assert first_retry["state"] == "publication_starting"
    assert second_retry["state"] == "publication_starting"
    assert len(spawns) == 1

    monkeypatch.setattr(job, "_upload", lambda *args, **kwargs: {"sha256": "ok", "byte_count": 8})
    assert job._publisher(job_directory / "publication.json") == 0
    assert job._read_state(job_directory)["state"] == "published"
    assert not Path(str(failed["archive_path"])).exists()


def test_dead_publisher_releases_lock_and_keeps_snapshot_retriable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    directory = job._job_directory(manifest)
    archive = directory / "snapshot.tar.gz"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"sealed")
    (directory / "publication.lock").touch()
    job._atomic_json(
        directory / "state.json",
        {
            "state": "uploading",
            "unit_id": "unit-a",
            "execution_sha256": "a" * 64,
            "archive_path": str(archive),
            "pid": 99999999,
            "process_identity": "99999999:1",
        },
    )
    pipeline = job.Pipeline(str(MODULE_PATH))

    status = pipeline.status("camp-1", "unit-a", str(tmp_path / "campaign"), "a" * 64)

    assert status["state"] == "publication_failed"
    assert archive.exists()
    assert not (directory / "publication.lock").exists()


def test_worker_publishes_failure_evidence_apart_from_the_completion_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    job_directory = job._job_directory(manifest)
    manifest_path = job_directory / "manifest.json"
    job._atomic_json(manifest_path, manifest)
    receipt = Path(str(manifest["work_root"])) / "out/receipts/1/execution.json"

    def failing_prepare(*args, **kwargs):
        receipt.parent.mkdir(parents=True)
        receipt.write_text('{"status": "failed"}')
        raise job.PublishError("boom")

    uploads: list[tuple[str, list[str], str]] = []

    def upload(archive: Path, url: str, *, opener=None) -> dict[str, object]:
        with tarfile.open(archive) as bundle:
            names = sorted(bundle.getnames())
        # Evidence is durable before the host can see the failure and release the VM.
        uploads.append((url, names, str(job._read_state(job_directory)["state"])))
        return {"sha256": "f" * 64, "byte_count": 7}

    monkeypatch.setattr(job, "_prepare", failing_prepare)
    monkeypatch.setattr(job, "_upload", upload)
    assert job._worker(manifest_path) == 1

    assert uploads == [(
        "https://example/failure",
        ["out", "out/receipts", "out/receipts/1", "out/receipts/1/execution.json"],
        "running",
    )]
    state = job._read_state(job_directory)
    assert state["state"] == "failed"
    assert "boom" in str(state["error"])
    assert state["evidence"] == {"key": manifest["failure_key"], "sha256": "f" * 64, "byte_count": 7}
    assert not manifest_path.exists()
    assert list(Path(str(manifest["work_root"])).glob("failure-*")) == []
    assert job._diagnostic_receipt(job_directory, state)["failure_key"] == manifest["failure_key"]


def test_failed_evidence_upload_still_records_the_unit_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    job_directory = job._job_directory(manifest)
    manifest_path = job_directory / "manifest.json"
    job._atomic_json(manifest_path, manifest)

    def failing_prepare(*args, **kwargs):
        (Path(str(manifest["work_root"])) / "out").mkdir(parents=True)
        raise job.PublishError("boom")

    monkeypatch.setattr(job, "_prepare", failing_prepare)
    monkeypatch.setattr(job, "_upload", lambda *args, **kwargs: (_ for _ in ()).throw(job.PublishError("drop")))
    assert job._worker(manifest_path) == 1

    state = job._read_state(job_directory)
    assert state["state"] == "failed"
    assert "boom" in str(state["error"])
    assert "drop" in str(state["evidence_error"])
    assert "evidence" not in state
    assert list(Path(str(manifest["work_root"])).glob("failure-*")) == []


def test_worker_failing_before_any_output_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _manifest(tmp_path)
    job_directory = job._job_directory(manifest)
    manifest_path = job_directory / "manifest.json"
    job._atomic_json(manifest_path, manifest)
    monkeypatch.setattr(job, "_prepare", lambda *args, **kwargs: (_ for _ in ()).throw(job.PublishError("boom")))
    monkeypatch.setattr(job, "_upload", lambda *args, **kwargs: pytest.fail("nothing to publish"))

    assert job._worker(manifest_path) == 1
    state = job._read_state(job_directory)
    assert state["state"] == "failed"
    assert "evidence" not in state and "evidence_error" not in state


def test_close_returns_bounded_redacted_failure_diagnostics(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    directory = job._job_directory(manifest)
    directory.mkdir(parents=True)
    job._atomic_json(
        directory / "state.json",
        {"state": "failed", "error": 'command failed: {"client_secret": "error-secret"}'},
    )
    (directory / "worker.log").write_text(
        "z" * 20000 + "\n"
        "x-goog-signature=bare-secret\n"
        "https://storage.example/object?token=url-secret\n"
        'Authorization: Bearer bearer-secret\n'
        '{"api_key": "quoted-json-secret", "password": "with spaces"}\n'
        "credential='quoted-single-secret'\n"
        "access_token=oauth-secret\n"
        "GOOGLE_API_KEY=google-secret\n"
        "traceback: command failed\n"
    )
    pipeline = job.Pipeline(str(MODULE_PATH))
    assert pipeline.status("camp-1", "unit-a", str(tmp_path / "campaign"), "a" * 64)["state"] == "failed"

    receipt = pipeline.close()["unit-a"]

    assert receipt["state"] == "failed"
    assert "error-secret" not in str(receipt["error"])
    assert "command failed" in str(receipt["error"])
    tail = str(receipt["log_tail"])
    assert len(tail.encode()) <= job._LOG_TAIL_BYTES
    assert "https://storage.example/object?[REDACTED]" in tail
    assert "Authorization: Bearer [REDACTED]" in tail
    assert '"api_key": [REDACTED]' in tail
    assert "credential=[REDACTED]" in tail
    assert "traceback: command failed" in tail
    for secret in ("bare-secret", "url-secret", "bearer-secret", "quoted-json-secret",
                   "with spaces", "quoted-single-secret", "oauth-secret", "google-secret"):
        assert secret not in tail


def test_failure_diagnostics_discard_partial_line_and_bound_utf8(tmp_path: Path) -> None:
    directory = tmp_path / "job"
    directory.mkdir()
    (directory / "worker.log").write_text(
        "token=" + "boundary-secret" * 2000 + "\nretained traceback\n"
    )
    receipt = job._diagnostic_receipt(
        directory, {"state": "failed", "error": "é" * 20000 + " password=error-secret"}
    )
    assert receipt["log_tail"] == "retained traceback\n"
    assert "boundary-secret" not in str(receipt)
    assert "error-secret" not in str(receipt)
    assert "password=[REDACTED]" in str(receipt["error"])
    assert len(str(receipt["error"]).encode()) <= job._LOG_TAIL_BYTES
