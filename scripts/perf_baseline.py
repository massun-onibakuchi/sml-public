"""Interleaved performance A/B between a built baseline of `splendor_ai` and the working tree.

The extension builds in place, so a baseline is a copy of the built package taken before
editing. Every arm runs with `PYTHONSAFEPATH`, so neither the script's directory nor the
working directory shadows the arm's package, and a probe proves which package the arm
imports before its command runs.

    uv run --no-sync python scripts/perf_baseline.py snapshot          # clean checkout, built
    uv run --no-sync python scripts/perf_baseline.py run REV -- python bench.py ARGS
    uv run --no-sync python scripts/perf_baseline.py run WORKTREE -- python bench.py ARGS

`snapshot` copies the package to `build/baseline/<commit>/` and prints the commit to pass as
`REV`. The installed `splendor_game` engine is shared by both arms: an A/B across engine
changes needs two environments. The probe checks the arm's own interpreter; a command that
sets `PYTHONPATH` for its children (some study launchers prepend the checkout) defeats it.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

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


def arm_environment(revision: str) -> tuple[dict[str, str], Path]:
    """The environment of one arm and the package root it must import."""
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
    arm = sub.add_parser("run", help="run a command against a baseline or the working tree")
    arm.add_argument("revision", metavar="REV", help=f"a snapshot commit, or {WORKTREE}")
    arm.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "snapshot":
        print(snapshot())
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command follows --")
    return run(args.revision, command)


if __name__ == "__main__":
    raise SystemExit(main())
