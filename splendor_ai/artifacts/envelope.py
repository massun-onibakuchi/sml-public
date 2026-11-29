"""Opening a published artifact's envelope: its root and manifest, each named payload, and
the inventory that holds exactly those files (docs/specs/experiment-system.md#artifact-
identity-and-publication). Owners keep their schemas, identities and compatibility."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from splendor_ai.artifacts.identity import sha256_file
from splendor_ai.artifacts.scalars import decimal_uint

# A checkout that never fetched its LFS objects holds this text in place of a payload.
_LFS_POINTER = b"version https://git-lfs.github.com/spec/v1\n"


def open_manifest(
    path: str | Path, label: str, *, parse_constant: Callable[[str], Any] | None = None
) -> tuple[Path, Any]:
    """The absolute artifact root and its parsed `manifest.json`; neither may be a symlink."""
    root = Path(path).absolute()
    manifest_path = root / "manifest.json"
    if root.is_symlink() or manifest_path.is_symlink():
        raise ValueError(f"{label} paths must not be symlinks")
    return root, json.loads(manifest_path.read_bytes(), parse_constant=parse_constant)


def payload_path(root: Path, relative: str, label: str) -> Path:
    """The named payload `relative` below `root`: a relative path without empty, `.` or `..`
    components, none of whose prefixes is a symlink."""
    parts = relative.split("/") if isinstance(relative, str) else []
    if not parts or any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"{label} payload path is invalid")
    if any(root.joinpath(*parts[:count]).is_symlink() for count in range(1, len(parts) + 1)):
        raise ValueError(f"{label} payload paths must not contain symlinks")
    return root.joinpath(*parts)


def verify_payload(
    root: Path, relative: str, byte_count: int, sha256: str, label: str
) -> Path:
    """`payload_path`, holding exactly `byte_count` bytes whose SHA-256 is `sha256`. A
    payload a checkout never fetched from Git LFS is named as such."""
    path = payload_path(root, relative, label)
    if (
        not path.is_file()
        or path.stat().st_size != byte_count
        or sha256_file(path) != sha256
    ):
        if path.is_file():
            with path.open("rb") as stream:
                if stream.read(len(_LFS_POINTER)) == _LFS_POINTER:
                    raise ValueError(
                        f"{label} payload {path} is an unfetched Git LFS pointer; "
                        "run `git lfs pull` in its checkout"
                    )
        raise ValueError(f"{label} payload is invalid")
    return path


def payload_descriptor(root: Path, relative: str) -> dict[str, str]:
    """The closed `{path, byte_count, sha256}` descriptor `verify_descriptor` checks, of
    the payload `relative` below `root`."""
    path = root / relative
    return {"path": relative, "byte_count": str(path.stat().st_size), "sha256": sha256_file(path)}


def verify_descriptor(root: Path, descriptor: Any, relative: str, label: str) -> Path:
    """`verify_payload` of the one payload a closed `{path, byte_count, sha256}` descriptor
    names, which must be `relative`; `byte_count` is a canonical uint64 decimal string."""
    if (
        not isinstance(descriptor, Mapping)
        or set(descriptor) != {"path", "byte_count", "sha256"}
        or descriptor["path"] != relative
    ):
        raise ValueError(f"{label} descriptor is invalid")
    byte_count = decimal_uint(descriptor["byte_count"], 64, f"{label} byte_count")
    return verify_payload(root, relative, byte_count, descriptor["sha256"], label)


def verify_inventory(root: Path, named: Collection[str], label: str) -> None:
    """`root` holds exactly the `named` files (relative POSIX paths) and the directories
    that contain them: no unnamed file or directory, and no named file missing."""
    files = set(named)
    expected = files | {
        parent.as_posix()
        for name in files
        for parent in PurePosixPath(name).parents
        if parent != PurePosixPath(".")
    }
    entries = {item.relative_to(root).as_posix(): item for item in root.rglob("*")}
    if set(entries) != expected or any(
        not (entries[name].is_file() or entries[name].is_symlink()) for name in files
    ):
        raise ValueError(f"{label} contains unnamed or missing files")


__all__ = [
    "open_manifest", "payload_descriptor", "payload_path", "verify_descriptor",
    "verify_inventory", "verify_payload",
]
