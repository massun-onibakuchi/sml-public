"""Snapshot a clean, built package before editing; its native extension builds in place. Python
arms share the installed game engine unless given separate environments. Changing PYTHONPATH in
child processes defeats isolation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from source_trees import GAME, revision_files

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / "build" / "baseline"
WORKTREE = "WORKTREE"
_BUILD_INPUTS = ("splendor_ai", "cppsml", "setup.py", "pyproject.toml", "extern/splendor-game")
_PROBE = "import json, splendor_ai.bindings._cppsml as m, splendor_ai as p; print(json.dumps([p.__file__, m.__file__]))"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout


def snapshot() -> str:
    dirty = _git("status", "--porcelain", "--", *_BUILD_INPUTS)
    if dirty:
        raise SystemExit(f"build inputs differ from HEAD; snapshot before editing:\n{dirty}")
    if not list((ROOT / "splendor_ai/bindings").glob("_cppsml*.so")):
        raise SystemExit("splendor_ai has no built extension: run `uv sync` first")
    commit = _git("rev-parse", "--short=12", "HEAD").strip()
    target = BASELINES / commit
    if target.exists():
        raise SystemExit(f"{target} exists")
    shutil.copytree(ROOT / "splendor_ai", target / "splendor_ai",
                    ignore=shutil.ignore_patterns("__pycache__"))
    return commit


def _build_native(revision: str, target: str) -> Path:
    commit = _git("rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").strip()
    destination = BASELINES / commit
    source, build = destination / "native-source", destination / "cppsml"
    if not source.is_dir():
        destination.mkdir(parents=True, exist_ok=True)
        files = revision_files(ROOT, commit, ("cppsml", GAME))
        with tempfile.TemporaryDirectory(dir=destination) as scratch:
            tree = Path(scratch) / "source"
            for name, file in files.items():
                path = tree / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(file.data)
                path.chmod(file.mode)
            tree.rename(source)
    subprocess.run(["cmake", "-S", str(source / "cppsml"), "-B", str(build),
                    "-DCMAKE_BUILD_TYPE=Release"], check=True, stdout=sys.stderr)
    subprocess.run(["cmake", "--build", str(build), "--target", target], check=True, stdout=sys.stderr)
    return build


def arm_environment(revision: str) -> tuple[dict[str, str], Path]:
    environment = {**os.environ, "PYTHONSAFEPATH": "1"}
    environment.pop("PYTHONPATH", None)
    if revision == WORKTREE:
        return environment, ROOT / "splendor_ai"
    root = BASELINES / revision
    if not (root / "splendor_ai").is_dir():
        raise SystemExit(f"no baseline {revision}; run `snapshot` first")
    environment["PYTHONPATH"] = str(root)
    return environment, root / "splendor_ai"


def run(revision: str, command: list[str]) -> int:
    environment, package = arm_environment(revision)
    imported = json.loads(subprocess.run([sys.executable, "-c", _PROBE], env=environment, check=True,
                                         capture_output=True, text=True).stdout)
    for path in imported:
        if not Path(path).resolve().is_relative_to(package.resolve()):
            raise SystemExit(f"arm {revision} imports {path}, not {package}")
    return subprocess.run(command, env=environment).returncode


def main() -> int:
    if sys.version_info < (3, 11):
        raise SystemExit("PYTHONSAFEPATH needs Python 3.11 or newer")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("snapshot", help="copy the built package at HEAD aside")
    native = sub.add_parser("native", help="build a CMake target at a pinned revision")
    native.add_argument("revision", metavar="REV")
    native.add_argument("target", metavar="TARGET")
    arm = sub.add_parser("run", help="run a command against a baseline or the working tree")
    arm.add_argument("revision", metavar="REV", help=f"a snapshot commit, or {WORKTREE}")
    arm.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "snapshot":
        print(snapshot())
        return 0
    if args.action == "native":
        print(_build_native(args.revision, args.target))
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command follows --")
    return run(args.revision, command)


if __name__ == "__main__":
    raise SystemExit(main())
