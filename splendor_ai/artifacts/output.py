"""Atomic publication of stage outputs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def atomic_output(path: str | Path, label: str) -> Iterator[Path]:
    """Scratch directory renamed onto ``path`` only on success."""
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


@contextmanager
def replacement_path(path: str | Path) -> Iterator[Path]:
    """Stage a file on its destination filesystem; only a successful writer replaces it."""
    destination = Path(path)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=f".{destination.name}.") as scratch:
        temporary = Path(scratch) / destination.name
        yield temporary
        os.replace(temporary, destination)


def replace_file(path: str | Path, data: bytes) -> None:
    with replacement_path(path) as temporary:
        temporary.write_bytes(data)


def replace_json(
    path: str | Path,
    value: Any,
    *,
    indent: int | None = 2,
    sort_keys: bool = False,
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=indent, sort_keys=sort_keys, allow_nan=False) + "\n"
    replace_file(destination, text.encode("utf-8"))


__all__ = ["atomic_output", "replace_file", "replace_json", "replacement_path"]
