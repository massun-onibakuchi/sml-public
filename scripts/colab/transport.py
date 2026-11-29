#!/usr/bin/env python3
"""Cloud Storage staging for Colab campaign inputs and evidence.

Bulk bytes never traverse the Colab contents API. That path rides the same
runtime proxy token as `colab exec` and the same in-VM `colab-fileshim.py`
process, so a transfer error is reported as terminal session loss and prunes
the binding of a still-billing VM (`scripts/colab/session.py`), and a stateful
fileshim can answer 500 for every upload until it is restarted. It also caps
single transfers near 64 MiB, which turns bulk movement into an N-of-N
application protocol with no server-side notion of completeness.

Here the VM talks to `storage.googleapis.com` with a capability minted by this
module, so transfers share no failure domain with the CLI, and a unit's bytes
reach durable storage before the next unit starts.

Staging and fetching use gcloud with the bucket-scoped service account. Capability
signing uses the account's private key through the Cloud Storage library, entirely
locally: neither object existence nor bucket metadata access is required. V4 URLs
can remain valid for up to 7 days without an IAM Credentials signing call.

Capability URIs printed by `grant-get`/`grant-put` are bearer secrets: anyone
holding one can read or write that object until it expires. Callers keep them
out of logs and off argv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tarfile
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Sequence

_GCLOUD = os.environ.get("SML_GCLOUD", "/opt/homebrew/share/google-cloud-sdk/bin/gcloud")
_BUCKET = os.environ.get("SML_GCS_BUCKET", "")
_MAX_DURATION_SECONDS = 7 * 24 * 3600
_KEY_FILE = os.environ.get(
    "SML_GCS_KEY_FILE", str(Path.home() / ".config/sml/sml-example-bucket-gcs.json")
)

# V4 signed URLs expire after at most 7 days; the service rejects more.
MAX_DURATION = "7d"

# Object keys are the coordination contract between this module and the VM:
# a capability can only be minted for a key known in advance, so keys are
# derived, never discovered.
_KEY_PATTERN = re.compile(r"\A[A-Za-z0-9_][A-Za-z0-9._/-]*\Z")

_SHA256_METADATA = "sha256"
_HASH_CHUNK = 1 << 20


class TransportError(RuntimeError):
    """A gcloud invocation failed, or a transfer did not verify."""

    def __init__(self, message: str, *, output: str = "") -> None:
        super().__init__(message)
        self.output = output  # raw stderr/stdout, for callers that must classify the failure


class ObjectKey(str):
    """An object key that has passed validation.

    Constructing one is the only way a key enters this module, so the
    functions below sign, store, and report it without re-deriving the
    guarantee. It is a `str` subclass so a validated key still reaches
    gcloud argv and the JSON printed below byte-identical to the string it
    parsed from.
    """

    __slots__ = ()

    def __new__(cls, key: str) -> "ObjectKey":
        if isinstance(key, ObjectKey):
            return key
        components = key.split("/")
        if not _KEY_PATTERN.match(key) or "" in components or ".." in components:
            raise TransportError(f"invalid object key {key!r}")
        return super().__new__(cls, key)


@dataclass(frozen=True)
class StagedObject:
    """An object in the bucket and the digest of the bytes that produced it."""

    key: ObjectKey
    byte_count: int
    sha256: str

    def to_dict(self) -> dict[str, object]:
        return {
            "uri": f"gs://{_BUCKET}/{self.key}",
            "key": self.key,
            "byte_count": str(self.byte_count),
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class Capability:
    """A time-bounded bearer URL for exactly one object and one method."""

    key: ObjectKey
    verb: str
    url: str
    expires_seconds: int

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "verb": self.verb,
            "url": self.url,
            "expires_seconds": self.expires_seconds,
        }


# gcloud may transiently lose the active service account; retry the specific diagnostic
# so an authentication lapse does not release a live allocation.
_ACCOUNT_LAPSE = "to select an already authenticated account to use"
_LAPSE_DELAYS = (2.0, 5.0, 15.0, 30.0)


def _run(args: Sequence[str]) -> str:
    for delay in (*_LAPSE_DELAYS, None):
        result = subprocess.run(
            [_GCLOUD, "--quiet", *args],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
        if result.returncode == 0:
            return result.stdout
        output = result.stderr or result.stdout
        if delay is None or _ACCOUNT_LAPSE not in output:
            detail = output.strip().splitlines()
            raise TransportError(
                f"gcloud {' '.join(args[:2])} failed (exit {result.returncode}): "
                + (detail[-1] if detail else "no output"),
                output=output,
            )
        time.sleep(delay)
    raise AssertionError("the retry loop always returns or raises")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sign(key: ObjectKey, verb: str, duration: str, headers: Sequence[str] = ()) -> Capability:
    """Sign an exact object locally, including objects not published yet."""
    from google.cloud.storage import Client
    from google.oauth2 import service_account

    match = re.fullmatch(r"([0-9]+)([smhd])", duration)
    if match is None:
        raise TransportError("duration must be an integer followed by s, m, h or d")
    seconds = int(match[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[match[2]]
    if not 0 < seconds <= _MAX_DURATION_SECONDS:
        raise TransportError("capability duration must be positive and at most 7 days")
    credentials = service_account.Credentials.from_service_account_file(_KEY_FILE)
    client = Client(project=credentials.project_id, credentials=credentials)
    url = client.bucket(_BUCKET).blob(key).generate_signed_url(
        version="v4",
        api_access_endpoint="https://storage.googleapis.com",
        credentials=credentials,
        expiration=timedelta(seconds=seconds),
        method=verb,
        headers=dict(header.split("=", 1) for header in headers),
    )
    return Capability(key=key, verb=verb, url=url, expires_seconds=seconds)


def stage(local_path: str | Path, key: str) -> StagedObject:
    """Upload one file and bind its digest to the object as metadata.

    The digest travels with the bytes so `fetch` can verify against the
    producer's claim rather than against a value carried out of band.
    """
    source = Path(local_path)
    if not source.is_file():
        raise TransportError(f"{source} is not a file")
    if source.name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        try:
            with tarfile.open(source, "r:*") as archive:
                apple_double = next(
                    (member.name for member in archive if Path(member.name).name.startswith("._")),
                    None,
                )
        except (OSError, tarfile.TarError) as error:
            raise TransportError(f"{source} is not a readable tar archive: {error}") from error
        if apple_double is not None:
            raise TransportError(
                f"{source} contains macOS AppleDouble member {apple_double!r}; "
                "rebuild the archive with COPYFILE_DISABLE=1 (or remove the ._ files) before staging"
            )
    validated = ObjectKey(key)
    digest = _sha256(source)
    _run(
        [
            "storage",
            "cp",
            str(source),
            f"gs://{_BUCKET}/{validated}",
            f"--custom-metadata={_SHA256_METADATA}={digest}",
        ]
    )
    return StagedObject(key=validated, byte_count=source.stat().st_size, sha256=digest)


def fetch(key: str, local_path: str | Path) -> StagedObject:
    """Download one object, verifying whatever identity it carries.

    `gcloud storage` already validates the download against the object's own
    checksum; the producer's declared SHA-256 (from `stage`) is checked here
    too because it binds the bytes to an artifact identity, not just a
    successful transfer. A unit's own archive carries no such metadata (a
    resumable capability cannot attach it — see its receipt from `job.py`
    instead), so the absence is not an error.
    """
    validated = ObjectKey(key)
    destination = Path(local_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    declared = _describe(validated).get(_SHA256_METADATA)
    _run(["storage", "cp", f"gs://{_BUCKET}/{validated}", str(destination)])
    observed = _sha256(destination)
    if declared is not None and observed != declared:
        destination.unlink(missing_ok=True)
        raise TransportError(
            f"gs://{_BUCKET}/{validated} digest mismatch: declared {declared}, got {observed}"
        )
    return StagedObject(key=validated, byte_count=destination.stat().st_size, sha256=observed)


def _describe(key: ObjectKey) -> dict[str, str]:
    try:
        payload = _run(
            [
                "storage",
                "objects",
                "describe",
                f"gs://{_BUCKET}/{key}",
                "--format=json(size,custom_fields)",
            ]
        )
    except TransportError as error:
        if "not found: 404" in error.output:
            return {}
        raise
    parsed = json.loads(payload or "{}")
    fields = {str(k): str(v) for k, v in (parsed.get("custom_fields") or {}).items()}
    if parsed.get("size") is not None:
        fields["byte_count"] = str(parsed["size"])
    return fields


def describe(key: str) -> dict[str, str]:
    """Object size and custom metadata, or an empty mapping only for a
    confirmed not-found; any other failure (auth, billing, network)
    propagates, since `exists()`/`fetch()` would otherwise treat it as
    absence and re-run an already-published unit on paid hardware."""
    return _describe(ObjectKey(key))


def exists(key: str) -> bool:
    """Whether the object is complete and readable.

    A resumable upload publishes nothing until its final range commits, so
    presence is proof of a finished transfer and is what makes a unit's work
    skippable on resume.
    """
    return bool(describe(key))


def grant_get(key: str, *, duration: str = MAX_DURATION) -> Capability:
    """Capability to read one object."""
    return _sign(ObjectKey(key), "GET", duration)


def grant_put(key: str, *, duration: str = MAX_DURATION) -> Capability:
    """Capability to start one create-only resumable upload of one object.

    `x-goog-if-generation-match: 0` is signed alongside `x-goog-resumable:
    start`, which makes create-only a service-enforced property rather than
    a runner convention: the service starts the session, then refuses the
    finalizing range with `412` when the object already exists, leaving the
    published bytes untouched. Both headers must be sent by the client,
    because both are part of the signature.
    """
    return _sign(
        ObjectKey(key),
        "POST",
        duration,
        headers=("x-goog-resumable=start", "x-goog-if-generation-match=0"),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    stage_parser = sub.add_parser("stage", help="upload a file and record its digest")
    stage_parser.add_argument("local_path")
    stage_parser.add_argument("key")

    fetch_parser = sub.add_parser("fetch", help="download an object and verify its digest")
    fetch_parser.add_argument("key")
    fetch_parser.add_argument("local_path")

    exists_parser = sub.add_parser("exists", help="report whether an object is published")
    exists_parser.add_argument("key")

    describe_parser = sub.add_parser("describe", help="object size and custom metadata")
    describe_parser.add_argument("key")

    for name, help_text in (
        ("grant-get", "mint a read capability (stdout is a secret)"),
        ("grant-put", "mint a resumable-upload capability (stdout is a secret)"),
    ):
        grant_parser = sub.add_parser(name, help=help_text)
        grant_parser.add_argument("key")
        grant_parser.add_argument("--duration", default=MAX_DURATION,
                                  help="positive integer followed by s, m, h or d; at most 7d")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "stage":
        payload: dict[str, object] = {"staged": stage(args.local_path, args.key).to_dict()}
    elif args.command == "fetch":
        payload = {"fetched": fetch(args.key, args.local_path).to_dict()}
    elif args.command == "exists":
        payload = {"key": args.key, "exists": exists(args.key)}
    elif args.command == "describe":
        payload = {"key": args.key, "object": describe(args.key)}
    elif args.command == "grant-get":
        payload = {"capability": grant_get(args.key, duration=args.duration).to_dict()}
    elif args.command == "grant-put":
        payload = {"capability": grant_put(args.key, duration=args.duration).to_dict()}
    else:  # pragma: no cover - argparse enforces `choices` via subparsers
        raise AssertionError(f"unhandled command {args.command!r}")
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
