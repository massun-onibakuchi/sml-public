"""Atomic publication of stage outputs: whole directories and replaceable files."""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_output(path: str | Path, label: str) -> Iterator[Path]:
    """Yield a scratch directory renamed onto ``path`` only once the body succeeds."""
    destination = Path(path).absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"{label} destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.", dir=destination.parent)
    )
    try:
        yield temporary
        os.rename(temporary, destination)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise


def replace_file(path: str | Path, data: bytes) -> None:
    """Write ``data`` to a hidden sibling and rename it onto ``path``: a reader sees the
    previous file or the new one, never a partial write."""
    destination = Path(path)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        temporary.write_bytes(data)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = ["atomic_output", "replace_file"]
