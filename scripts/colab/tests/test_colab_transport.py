from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Sequence

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "scripts/colab/transport.py"


def _module():
    spec = importlib.util.spec_from_file_location("colab_transport", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


transport = _module()


@pytest.fixture(autouse=True)
def configured_bucket(monkeypatch):
    monkeypatch.setattr(transport, "_BUCKET", "sml-example-bucket")


def test_storage_requires_explicit_bucket_configuration(monkeypatch):
    monkeypatch.setattr(transport, "_BUCKET", "")
    monkeypatch.setattr(transport.subprocess, "run", lambda *args, **kwargs: pytest.fail("network call"))
    with pytest.raises(transport.TransportError, match="SML_GCS_BUCKET"):
        transport._run(["storage", "ls"])
    with pytest.raises(transport.TransportError, match="SML_GCS_BUCKET"):
        transport.grant_get("inputs/payload", duration="60s")


class FakeGcloud:
    def __init__(self, responses: Sequence[str] | None = None) -> None:
        self._responses = list(responses or [])
        self.calls: list[list[str]] = []

    def __call__(self, args: Sequence[str]) -> str:
        self.calls.append(list(args))
        return self._responses.pop(0) if self._responses else ""


@pytest.mark.parametrize(
    "key",
    [
        "runs/2026-09-10-campaign/r00/C/outputs.tar.zst",
        "repo/63e9e19b-abc.tar.gz",
        "_probe/x.bin",
    ],
)
def test_valid_keys_are_accepted(key: str) -> None:
    assert transport.ObjectKey(key) == key


@pytest.mark.parametrize(
    "key",
    [
        "/runs/r00/outputs.tar.zst",
        "runs//outputs.tar.zst",
        "runs/../../etc/passwd",
        "runs/r00/",
        "-runs/r00",  # would be read as a gcloud flag
        "runs/r00 C/outputs",
        "",
    ],
)
def test_invalid_keys_are_rejected(key: str) -> None:
    with pytest.raises(transport.TransportError):
        transport.ObjectKey(key)


def test_a_validated_key_serializes_as_its_raw_string() -> None:
    raw = "runs/r00/C/outputs.tar.zst"
    validated = transport.ObjectKey(raw)

    assert json.dumps({"key": validated}) == json.dumps({"key": raw})
    assert f"gs://bucket/{validated}" == f"gs://bucket/{raw}"


@pytest.fixture
def signing_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    path = tmp_path / "account.json"
    path.write_text(json.dumps({
        "type": "service_account", "project_id": "offline",
        "private_key_id": "test",
        "private_key": private.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
        "client_email": "offline@example.iam.gserviceaccount.com",
        "token_uri": "https://oauth2.googleapis.com/token",
    }))
    monkeypatch.setattr(transport, "_KEY_FILE", str(path))
    return private.public_key()


@pytest.mark.parametrize("verb", ["GET", "POST"])
def test_capability_signature_binds_unpublished_object_method_and_headers(signing_key, verb):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from urllib.parse import parse_qsl, urlencode, urlsplit

    capability = (
        transport.grant_get("runs/not-published/output.tar.gz", duration="600s")
        if verb == "GET" else transport.grant_put("runs/not-published/output.tar.gz", duration="600s")
    )
    url = urlsplit(capability.url)
    query = dict(parse_qsl(url.query))
    signature = bytes.fromhex(query.pop("X-Goog-Signature"))
    header_values = {"host": url.netloc, "x-goog-resumable": "start", "x-goog-if-generation-match": "0"}
    signed_headers = query["X-Goog-SignedHeaders"]
    canonical_headers = "".join(f"{name}:{header_values[name]}\n" for name in signed_headers.split(";"))
    request = "\n".join((
        verb, "/sml-example-bucket/runs/not-published/output.tar.gz",
        urlencode(sorted(query.items())), canonical_headers, signed_headers, "UNSIGNED-PAYLOAD",
    ))
    scope = query["X-Goog-Credential"].split("/", 1)[1]
    signed = "\n".join((
        "GOOG4-RSA-SHA256", query["X-Goog-Date"], scope,
        hashlib.sha256(request.encode()).hexdigest(),
    ))
    signing_key.verify(signature, signed.encode(), padding.PKCS1v15(), hashes.SHA256())
    assert capability.expires_seconds == 600
    assert query["X-Goog-Expires"] == "600"
    assert signed_headers == (
        "host" if verb == "GET" else "host;x-goog-if-generation-match;x-goog-resumable"
    )


@pytest.mark.parametrize("duration", ["0s", "8d", "-1s", "forever"])
def test_capability_rejects_invalid_expiry_before_reading_credentials(duration):
    with pytest.raises(transport.TransportError, match="duration"):
        transport.grant_get("runs/not-published/output.tar.gz", duration=duration)


def test_stage_rejects_appledouble_members_before_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tarfile

    source = tmp_path / "payload.tar.gz"
    extra = tmp_path / "._payload"
    extra.write_bytes(b"AppleDouble metadata")
    with tarfile.open(source, "w:gz") as archive:
        archive.add(extra, arcname="bundle/._payload")
    fake = FakeGcloud()
    monkeypatch.setattr(transport, "_run", fake)

    with pytest.raises(transport.TransportError, match="COPYFILE_DISABLE=1"):
        transport.stage(source, "inputs/payload.tar.gz")

    assert fake.calls == []


def test_stage_verifies_uploaded_object_presence_and_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "payload.bin"
    source.write_bytes(b"archive-bytes")
    digest = hashlib.sha256(b"archive-bytes").hexdigest()

    def ok_run(args: Sequence[str]) -> str:
        if args[1] == "objects":
            return json.dumps({"size": len(b"archive-bytes"), "custom_fields": {"sha256": digest}})
        return ""

    monkeypatch.setattr(transport, "_run", ok_run)
    staged = transport.stage(source, "inputs/payload.bin")
    assert staged.sha256 == digest

    def missing_after_cp(args: Sequence[str]) -> str:
        if args[1] == "objects":
            raise transport.TransportError("not found", output="not found: 404")
        return ""

    monkeypatch.setattr(transport, "_run", missing_after_cp)
    with pytest.raises(transport.TransportError, match="not verified after upload"):
        transport.stage(source, "inputs/payload.bin")


def test_fetch_rejects_a_declared_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "out" / "payload.bin"

    def run(args: Sequence[str]) -> str:
        if args[1] == "objects":
            return json.dumps({"size": 5, "custom_fields": {"sha256": "0" * 64}})
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"other")
        return ""

    monkeypatch.setattr(transport, "_run", run)

    with pytest.raises(transport.TransportError, match="digest mismatch"):
        transport.fetch("inputs/payload.bin", destination)
    assert not destination.exists()


def test_fetch_accepts_an_object_that_declares_no_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "outputs.tar.zst"

    def run(args: Sequence[str]) -> str:
        if args[1] == "objects":
            return json.dumps({"size": 5, "custom_fields": {}})
        destination.write_bytes(b"unit-")
        return ""

    monkeypatch.setattr(transport, "_run", run)

    fetched = transport.fetch("runs/r00/C/outputs.tar.zst", destination)

    assert fetched.sha256 == hashlib.sha256(b"unit-").hexdigest()


def test_exists_is_false_when_the_object_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(args: Sequence[str]) -> str:
        raise transport.TransportError(
            "gcloud storage objects failed (exit 1): not found",
            output="ERROR: (gcloud.storage.objects.describe) gs://sml-example-bucket/runs/r00/C/outputs.tar.zst not found: 404.\n",
        )

    monkeypatch.setattr(transport, "_run", run)

    assert transport.describe("runs/r00/C/outputs.tar.zst") == {}
    assert transport.exists("runs/r00/C/outputs.tar.zst") is False


def test_describe_propagates_a_non_not_found_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    # False absence triggers paid reruns of published units.
    def run(args: Sequence[str]) -> str:
        raise transport.TransportError(
            "gcloud storage objects failed (exit 1): billing",
            output="ERROR: (gcloud.storage.objects.describe) HTTPError 403: The billing account for the owning project is disabled.\n",
        )

    monkeypatch.setattr(transport, "_run", run)

    with pytest.raises(transport.TransportError):
        transport.describe("runs/r00/C/outputs.tar.zst")
    with pytest.raises(transport.TransportError):
        transport.exists("runs/r00/C/outputs.tar.zst")


@pytest.mark.parametrize("configured", [False, True])
def test_gcloud_transfer_uses_path_or_configuration(tmp_path, monkeypatch, configured):
    executable = tmp_path / ("alternate-gcloud" if configured else "gcloud")
    executable.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path) if not configured else "")
    monkeypatch.delenv("SML_GCLOUD", raising=False)
    if configured:
        monkeypatch.setenv("SML_GCLOUD", str(executable))
    assert transport._run(["storage", "objects", "describe", "gs://bucket/x"]).splitlines() == [
        "--quiet", "storage", "objects", "describe", "gs://bucket/x",
    ]


@pytest.mark.parametrize("configured", [False, True])
def test_gcloud_missing_executable_has_actionable_error(tmp_path, monkeypatch, configured):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("SML_GCLOUD", raising=False)
    if configured:
        monkeypatch.setenv("SML_GCLOUD", str(tmp_path / "absent"))
    with pytest.raises(transport.TransportError, match="not executable" if configured else "add it to PATH"):
        transport._run(["storage", "objects", "describe", "gs://bucket/x"])


def test_run_attaches_the_raw_failure_output_to_the_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_subprocess_run(args: list[str], **kwargs: object) -> object:
        return type(
            "Result",
            (),
            {"returncode": 1, "stdout": "", "stderr": "ERROR: (gcloud.storage.objects.describe) not found: 404.\n"},
        )()

    monkeypatch.setattr(transport, "_gcloud", lambda: "gcloud")
    monkeypatch.setattr(transport.subprocess, "run", fake_subprocess_run)

    with pytest.raises(transport.TransportError) as excinfo:
        transport._run(["storage", "objects", "describe", "gs://bucket/x"])

    assert "not found: 404" in excinfo.value.output


def test_run_retries_a_lapsed_account_and_nothing_else(monkeypatch: pytest.MonkeyPatch) -> None:
    lapse = "ERROR: (gcloud.storage.objects.describe) ... to select an already authenticated account to use.\n"
    answers: list[tuple[int, str]] = []

    def fake_subprocess_run(args: list[str], **kwargs: object) -> object:
        code, stderr = answers.pop(0)
        return type("Result", (), {"returncode": code, "stdout": "ok" if code == 0 else "",
                                   "stderr": stderr})()

    monkeypatch.setattr(transport, "_gcloud", lambda: "gcloud")
    monkeypatch.setattr(transport.subprocess, "run", fake_subprocess_run)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)

    answers[:] = [(1, lapse), (1, lapse), (0, "")]
    assert transport._run(["storage", "objects", "describe", "gs://bucket/x"]) == "ok"
    answers[:] = [(1, lapse)] * (len(transport._LAPSE_DELAYS) + 1)
    with pytest.raises(transport.TransportError):
        transport._run(["storage", "objects", "describe", "gs://bucket/x"])
    assert not answers
    answers[:] = [(1, "ERROR: HTTPError 403: billing disabled.\n"), (0, "")]
    with pytest.raises(transport.TransportError):
        transport._run(["storage", "objects", "describe", "gs://bucket/x"])
    assert len(answers) == 1
