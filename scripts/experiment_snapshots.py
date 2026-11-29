"""Durable experiment unit snapshots, independent of provider and study recipe."""
from __future__ import annotations

import filecmp
import hashlib
from pathlib import Path
import shutil
import tarfile

_LOCAL_PARTS = {"cache", "bank-cache", "comparator", "checkpoints", "smoke", "runtime-qualification"}

__all__ = ["merge_units", "restore_archive", "snapshot_delta"]


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def durable_files(work: Path) -> dict[Path, str]:
    """Content identity of durable outputs, excluding rebuildable host-local data and hidden
    scratch paths (an interrupted atomic publication's temporary directory or file)."""
    result = {}
    for path in work.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(work)
        if _LOCAL_PARTS.intersection(relative.parts) or any(
            part.startswith(".") for part in relative.parts
        ):
            continue
        if len(relative.parts) >= 4 and relative.parts[0] == "loop" and relative.parts[2] == "logs":
            continue
        if any(a == "logs" and b == "loop" for a, b in zip(relative.parts, relative.parts[1:])):
            continue
        result[relative] = _digest(path)
    return result


def merge_units(units: Path, work: Path) -> dict[Path, str]:
    """Restore published bytes idempotently; return the baseline for a retry's delta.

    Failed attempts carry evidence in receipts/partial, never restorable work.
    No merge marker travels with a snapshot. Conflicting published bytes fail closed.
    """
    published = {}
    for snapshot in sorted(units.glob("*/work")):
        for source in sorted(p for p in snapshot.rglob("*") if p.is_file()):
            relative = source.relative_to(snapshot)
            if any(part.startswith("._") for part in relative.parts):
                continue
            published[relative] = _digest(source)
            destination = work / relative
            if destination.exists():
                if not filecmp.cmp(source, destination, shallow=False):
                    raise ValueError(f"published snapshots disagree: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return published


def snapshot_delta(work: Path, target: Path, published: dict[Path, str]) -> None:
    """Copy added or content-changed outputs, including progress left by a local retry."""
    for relative, digest in sorted(durable_files(work).items()):
        if published.get(relative) != digest:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work / relative, destination)


def restore_archive(archive: Path, base: Path) -> None:
    """Reject conflicting unit work bytes before a tar overlay can erase evidence."""
    def filter_member(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo | None:
        member = tarfile.data_filter(member, destination)
        if member is not None:
            parts = Path(member.name).parts
            if len(parts) >= 4 and parts[0] == "units" and parts[2] == "work":
                if any(part.startswith("._") for part in parts[3:]):
                    return None
        return member

    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            member = filter_member(member, str(base))
            if member is None:
                continue
            parts = Path(member.name).parts
            if not member.isfile() or len(parts) < 4 or parts[0] != "units" or parts[2] != "work":
                continue
            destination = base / member.name
            if destination.exists():
                with bundle.extractfile(member) as stream:
                    digest = hashlib.sha256()
                    for chunk in iter(lambda: stream.read(1 << 20), b""):
                        digest.update(chunk)
                if digest.hexdigest() != _digest(destination):
                    raise ValueError(f"published snapshots disagree: {destination}")
        bundle.extractall(base, filter=filter_member)
