"""Tracked source files of a checkout at a git revision, for staging remote hosts.

`git archive` leaves a submodule empty; the game submodule is added at the commit the
revision pins, so a staged tree builds without GitHub access.
"""
from __future__ import annotations

import io
from pathlib import Path
import subprocess
import tarfile
from typing import Callable, NamedTuple, Sequence

GAME = "extern/splendor-game"


class SourceFile(NamedTuple):
    mode: int  # 0o755 for git executables, else 0o644
    data: bytes


def revision_files(
    root: Path,
    revision: str,
    paths: Sequence[str] = (),
    *,
    keep: Callable[[str], bool] = lambda name: True,
) -> dict[str, SourceFile]:
    """Tracked files of the checkout at `root` under `paths` (all, when empty) at `revision`
    that `keep` accepts, plus every file of the game submodule at its pinned commit when
    `paths` covers it."""
    def git(*args: str, cwd: Path = root) -> bytes:
        return subprocess.check_output(["git", *args], cwd=cwd)

    names = [
        name
        for name in git("ls-tree", "-r", "-z", "--name-only", revision, "--", *paths).decode().split("\0")
        if name and name != GAME and keep(name)
    ]
    if not names:
        raise ValueError(f"revision {revision} has no project sources")
    files = _archive_files(git("archive", "--format=tar", revision, "--", *names))
    pinned = git("ls-tree", "-z", revision, "--", GAME).decode().rstrip("\0")
    if pinned and (not paths or GAME in paths):
        _mode, kind, rest = pinned.split(" ", 2)
        if kind != "commit":
            raise ValueError(f"{GAME} is not a submodule at {revision}")
        commit = rest.split("\t", 1)[0]
        game = _archive_files(git("archive", "--format=tar", commit, cwd=root / GAME))
        files.update({f"{GAME}/{name}": source for name, source in game.items()})
    return files


def _archive_files(archive: bytes) -> dict[str, SourceFile]:
    files = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        for member in bundle.getmembers():
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"source must be a regular file: {member.name}")
            mode = 0o755 if member.mode & 0o111 else 0o644  # git archive applies tar.umask
            files[member.name] = SourceFile(mode, bundle.extractfile(member).read())
    return files
