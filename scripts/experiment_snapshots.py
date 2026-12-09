from __future__ import annotations

import hashlib
import re
from pathlib import Path
import shutil
import tarfile
from typing import BinaryIO

_LOCAL_PARTS = {"cache", "bank-cache", "comparator", "smoke", "runtime-qualification"}
# Interval resume states written by training under its checkpoint root; latest and selected
# checkpoints have their own paths and stay durable.
_INTERVAL_CHECKPOINT = re.compile(r"checkpoint-\d{12}")

__all__ = ["merge_units", "restore_archive", "snapshot_delta"]


def _stream_digest(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return _stream_digest(stream)


def durable_files(work: Path) -> dict[Path, str]:
    """Exclude rebuildable host-local data and hidden publication scratch from content identity."""
    result = {}
    for path in work.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(work)
        if (_LOCAL_PARTS.intersection(relative.parts)
                or any(part.startswith(".") for part in relative.parts)
                or any(_INTERVAL_CHECKPOINT.fullmatch(part) for part in relative.parts[:-1])):
            continue
        if len(relative.parts) >= 4 and relative.parts[0] == "loop" and relative.parts[2] == "logs":
            continue
        if any(a == "logs" and b == "loop" for a, b in zip(relative.parts, relative.parts[1:])):
            continue
        result[relative] = _digest(path)
    return result


def merge_units(units: Path, work: Path) -> dict[Path, str]:
    """Restore idempotently, rejecting byte conflicts; return the retry baseline. Snapshots carry
    no merge marker; failed attempts supply receipts/partial evidence only."""
    published = {}
    for snapshot in sorted(units.glob("*/work")):
        for source in sorted(p for p in snapshot.rglob("*") if p.is_file()):
            relative = source.relative_to(snapshot)
            if any(part.startswith("._") for part in relative.parts):
                continue
            published[relative] = _digest(source)
            destination = work / relative
            if destination.exists():
                if published[relative] != _digest(destination):
                    raise ValueError(f"published snapshots disagree: {destination}")
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    return published


def snapshot_delta(work: Path, target: Path, published: dict[Path, str]) -> None:
    for relative, digest in sorted(durable_files(work).items()):
        if published.get(relative) != digest:
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work / relative, destination)


def restore_archive(archive: Path, base: Path) -> None:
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
                    digest = _stream_digest(stream)
                if digest != _digest(destination):
                    raise ValueError(f"published snapshots disagree: {destination}")
        bundle.extractall(base, filter=filter_member)
