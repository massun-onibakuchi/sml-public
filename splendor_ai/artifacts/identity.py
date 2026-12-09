"""Canonical JSON and payload identities."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import rfc8785


@dataclass(frozen=True)
class ManifestArtifact:
    """Identified by its verified manifest, not its locator."""

    root: Path
    manifest: Mapping[str, Any]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": self.manifest["artifact_contract"],
            "payload_sha256": self.manifest["payload_sha256"],
        }


def canonical_json_bytes(value: Any) -> bytes:
    return rfc8785.dumps(value)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json_sha256(value: Any) -> str:
    """RFC 8785; no fields omitted."""
    return sha256_bytes(canonical_json_bytes(value))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_payload_sha256(manifest: Mapping[str, Any]) -> str:
    unsigned = dict(manifest)
    unsigned.pop("payload_sha256", None)
    return canonical_json_sha256(unsigned)


def locate(reference: Mapping[str, str], locations: Mapping[str, str | Path]) -> Path:
    """Keyed by payload digest."""
    try:
        return Path(locations[reference["payload_sha256"]])
    except KeyError as error:
        raise ValueError(
            f"no artifact locator was supplied for {reference['payload_sha256']}"
        ) from error


__all__ = [
    "ManifestArtifact",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "locate",
    "manifest_payload_sha256",
    "sha256_bytes",
    "sha256_file",
]
