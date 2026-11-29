"""Stage source trees, input artifacts and an experiment entry for a private Kaggle saved run.

Each `--tree NAME=REV` bundles the project's tracked files at a git revision, or with
`REV` = `WORKTREE` as they are on disk now. WORKTREE refuses untracked source files;
ignored local builds and credentials never leave the checkout. Each `--input NAME=PATH`
bundles a local file or directory (for example a published ONNX model) that the entry reads.
Reuse existing mounts with `--kaggle-dataset` or `--kernel-output`. The workload builds
Python extensions before `--entry`; `--native-entry` skips Python setup so the entry
can build its own native targets. Staging uploads and allocates nothing: push the staged
dataset, then the kernel, with the Kaggle CLI.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from source_trees import GAME, revision_files  # noqa: E402

TREE_PATHS = (
    "cppsml",
    GAME,
    "splendor_ai",
    "examples",
    "pyproject.toml",
    "uv.lock",
    "setup.py",
    "MANIFEST.in",
    "README.md",
)
WORKTREE = "WORKTREE"
_SLUG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_LFS_HEADER = b"version https://git-lfs.github.com/spec/v1\n"
_NAME = re.compile(r"[a-z][a-z0-9_-]{0,31}")


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def _tree_files(revision: str) -> dict[str, bytes]:
    """Tracked files of the tree paths at `revision`, or on disk for `WORKTREE`."""
    if revision == WORKTREE:
        untracked = [
            name
            for name in _git("ls-files", "--others", "--exclude-standard", "-z", "--", *TREE_PATHS)
            .decode()
            .split("\0")
            if name
        ]
        if not (ROOT / GAME / ".git").exists():
            raise ValueError(f"{GAME} is not checked out: run `git submodule update --init`")
        # The superproject does not look inside the submodule's own checkout.
        untracked += [
            f"{GAME}/{name}"
            for name in subprocess.check_output(
                ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT / GAME
            )
            .decode()
            .split("\0")
            if name
        ]
        if untracked:
            raise ValueError(
                "WORKTREE has untracked source files; git add them before staging: "
                + ", ".join(untracked)
            )
        names = [
            name
            for name in _git("ls-files", "--recurse-submodules", "-z", "--", *TREE_PATHS)
            .decode()
            .split("\0")
            if name
        ]
        files = {}
        for name in names:
            path = ROOT / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"source must be a regular file: {name}")
            files[name] = path.read_bytes()
        return files
    return {name: source.data for name, source in revision_files(ROOT, revision, TREE_PATHS).items()}


def _input_files(path: Path) -> dict[str, Path]:
    """A regular file under its own name, or every file below a directory by relative path."""
    if path.is_symlink():
        raise ValueError(f"input must not be a symlink: {path}")
    if path.is_file():
        return {path.name: path}
    if not path.is_dir():
        raise ValueError(f"input must be a file or directory: {path}")
    files = {}
    for member in sorted(path.rglob("*")):
        if member.is_symlink() or not (member.is_file() or member.is_dir()):
            raise ValueError(f"input must hold only regular files: {member}")
        if member.is_file():
            files[member.relative_to(path).as_posix()] = member
    if not files:
        raise ValueError(f"input directory is empty: {path}")
    return files


def _add(archive: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def _add_file(archive: tarfile.TarFile, name: str, path: Path) -> None:
    """Stream `path` in, with no host ownership or timestamps, as `_add` does."""
    info = tarfile.TarInfo(name)
    info.size = path.stat().st_size
    with path.open("rb") as data:
        archive.addfile(info, data)


def _attachment(value: str) -> tuple[str, str]:
    """Parse OWNER/SLUG[:PATH] into a source ID and an optional path inside its mount."""
    source, colon, path = value.partition(":")
    owner, slash, slug = source.partition("/")
    if (
        not slash or not _SLUG.fullmatch(owner) or not _SLUG.fullmatch(slug)
        or (colon and any(part in {"", ".", ".."} for part in path.split("/")))
    ):
        raise ValueError(f"expected OWNER/SLUG[:PATH] with PATH relative to the mount: {value}")
    return source, path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, help="Kaggle username, not display name")
    parser.add_argument("--slug", required=True)
    parser.add_argument(
        "--tree",
        action="append",
        required=True,
        metavar="NAME=REV",
        help=f"a source tree: a git revision, or {WORKTREE} for tracked checkout files",
    )
    parser.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="a local file or directory the entry reads, found through SML_INPUTS",
    )
    for flag, kind in (("--kaggle-dataset", "dataset"), ("--kernel-output", "saved kernel output")):
        parser.add_argument(
            flag, action="append", default=[], metavar="NAME=OWNER/SLUG[:PATH]",
            help=f"attach a Kaggle {kind}, found through SML_INPUTS",
        )
    entries = parser.add_mutually_exclusive_group(required=True)
    entries.add_argument("--entry", type=Path, help="script to run after building the Python extensions")
    entries.add_argument("--native-entry", type=Path, help="script to run with Kaggle's Python, without building extensions")
    parser.add_argument("--entry-arg", action="append", default=[], help="argument to the entry")
    parser.add_argument("--device", choices=("tensorrt", "cuda", "cuda-fp16", "cpu"), default="tensorrt")
    parser.add_argument("--output", type=Path, required=True, help="new staging directory")
    args = parser.parse_args()
    for name, value in (("owner", args.owner), ("slug", args.slug)):
        if not _SLUG.fullmatch(value):
            parser.error(f"{name} must be a lowercase Kaggle URL slug")
    if not 6 <= len(args.slug) <= 43:
        parser.error("slug must be 6-43 characters (dataset adds '-source')")
    trees: dict[str, str] = {}
    for spec in args.tree:
        name, separator, revision = spec.partition("=")
        if not separator or not _NAME.fullmatch(name) or not revision or name in trees:
            parser.error(f"--tree must be a unique NAME=REV: {spec}")
        trees[name] = revision
    entry = ROOT / (args.native_entry if args.native_entry is not None else args.entry)
    if entry.is_symlink() or not entry.is_file():
        parser.error(f"entry must be a regular file: {entry}")
    inputs: dict[str, Path] = {}
    for spec in args.input:
        name, separator, path = spec.partition("=")
        if not separator or not _NAME.fullmatch(name) or not path or name in inputs:
            parser.error(f"--input must be a unique NAME=PATH: {spec}")
        inputs[name] = ROOT / path  # Relative to the checkout, like --entry.
    dataset_id = f"{args.owner}/{args.slug}-source"
    dataset_sources, kernel_sources = [dataset_id], []
    attached_inputs: dict[str, str] = {}
    for flag, specs, sources, category in (
        ("--kaggle-dataset", args.kaggle_dataset, dataset_sources, "datasets"),
        ("--kernel-output", args.kernel_output, kernel_sources, "notebooks"),
    ):
        for spec in specs:
            name, separator, value = spec.partition("=")
            if not separator or not _NAME.fullmatch(name) or name in inputs or name in attached_inputs:
                parser.error(f"{flag} must use a unique input NAME: {spec}")
            try:
                source, path = _attachment(value)
            except ValueError as error:
                parser.error(f"{flag}: {error}")
            if source not in sources:
                sources.append(source)
            attached_inputs[name] = f"{category}/{source}" + (f"/{path}" if path else "")
    try:
        staged = {name: _tree_files(revision) for name, revision in trees.items()}
        staged_inputs = {name: _input_files(path) for name, path in inputs.items()}
        for files in staged_inputs.values():
            for path in files.values():
                with path.open("rb") as stream:
                    if stream.read(len(_LFS_HEADER)) == _LFS_HEADER:
                        raise ValueError(f"input is a Git LFS pointer: {path}; run `git lfs pull` in its checkout")
    except (ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))

    args.output.mkdir(parents=True, exist_ok=False)
    dataset = args.output / "dataset"
    kernel = args.output / "kernel"
    dataset.mkdir()
    kernel.mkdir()
    run = {
        "trees": list(trees),
        "revisions": trees,
        # Bundle path of each input: its file, or its directory.
        "inputs": {
            name: f"inputs/{name}/{inputs[name].name}" if inputs[name].is_file() else f"inputs/{name}"
            for name in inputs
        },
        "attached_inputs": attached_inputs,
        "entry_args": args.entry_arg,
        "build_python": args.native_entry is None,
        "device": args.device,
    }
    # A non-archive suffix prevents Kaggle's upload-time archive expansion, of the inputs too.
    with tarfile.open(dataset / "source.bundle", "w:gz") as archive:
        for name, files in staged.items():
            for path, data in sorted(files.items()):
                _add(archive, f"trees/{name}/{path}", data)
        for name, files in staged_inputs.items():
            for path, source in files.items():
                _add_file(archive, f"inputs/{name}/{path}", source)
        _add(archive, "entry.py", entry.read_bytes())
        _add(archive, "run.json", (json.dumps(run, indent=2) + "\n").encode())
    (dataset / "dataset-metadata.json").write_text(
        json.dumps(
            {"id": dataset_id, "title": f"{args.slug} source", "licenses": [{"name": "other"}]},
            indent=2,
        )
        + "\n"
    )
    # Kaggle uploads one script. Bind its source dataset before any attachments are read.
    workload = Path(__file__).with_name("workload.py").read_text()
    (kernel / "workload.py").write_text(
        workload + f"\n\nif __name__ == '__main__':\n    main({dataset_id!r})\n"
    )
    gpu = args.device != "cpu"
    metadata = {
        "id": f"{args.owner}/{args.slug}",
        "title": args.slug.replace("-", " "),
        "code_file": "workload.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": gpu,
        "enable_internet": True,
        "dataset_sources": dataset_sources,
        "competition_sources": [],
        "kernel_sources": kernel_sources,
        "model_sources": [],
    }
    if gpu:
        metadata["machine_shape"] = "NvidiaTeslaT4"
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Staged private dataset {dataset_id} and kernel {args.owner}/{args.slug} in {args.output}")
    print("No upload or GPU allocation performed.")


if __name__ == "__main__":
    main()
