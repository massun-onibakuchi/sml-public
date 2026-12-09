"""Stage sources, plan resumable units, drive a plan to completion and fetch work deltas. The units
file is an array of {unit_id, provider, partial_ok, command[, hours]}; command arguments may use
{python}, {repo}, and {work}, and `hours` overrides `--unit-hours`. `plan --unit ID=SCRIPT` writes a
unit that runs a bash script instead. `plan --extend` appends units to the plan at `--output`; a
controller driving that plan starts them on the allocation it holds, if it has not yet finished."""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import shlex
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts/colab"))
from experiment_snapshots import merge_units, restore_archive  # noqa: E402
from job import WORK_ROOT  # noqa: E402
from source_trees import revision_files  # noqa: E402
import transport  # noqa: E402

_PROVIDERS = {"cuda", "cuda-fp16", "tensorrt", "cpu"}
_UNIT_KEYS = {"unit_id", "provider", "partial_ok", "command"}


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    temporary.replace(path)


def _staged_source(name: str) -> bool:
    return not name.startswith(("artifacts/experiments/", "."))


def stage_repo(key: str, include: list[str], revision: str | None) -> None:
    """Stage tracked checkout or revision, including game submodule but excluding experiments and
    dotfiles. Explicit includes come from disk, including uncommitted edits."""
    os.environ["COPYFILE_DISABLE"] = "1"
    with tempfile.TemporaryDirectory() as directory:
        archive = Path(directory) / "repo.tar.gz"
        with tarfile.open(archive, "w:gz") as bundle:
            if revision is None:
                files = subprocess.run(["git", "ls-files", "--recurse-submodules", "-z"], cwd=REPO,
                                       check=True, capture_output=True).stdout.split(b"\0")
                for name in (f.decode() for f in files if f):
                    path = REPO / name
                    if path.is_file() and not path.is_symlink() and _staged_source(name):
                        bundle.add(path, arcname=name, recursive=False)
            else:
                for name, source in sorted(revision_files(REPO, revision, keep=_staged_source).items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = len(source.data), source.mode
                    bundle.addfile(info, io.BytesIO(source.data))
            for root in include:
                for path in sorted((REPO / root).rglob("*")):
                    relative = path.relative_to(REPO)
                    if path.is_file() and "__pycache__" not in relative.parts:
                        bundle.add(path, arcname=relative.as_posix(), recursive=False)
        transport.stage(archive, key)
    print(json.dumps({"key": key, **({"revision": revision} if revision else {})}))


def stage_dir(directory: Path, key: str) -> None:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    if transport.exists(key):
        raise ValueError(f"staged inputs key {key!r} already exists; choose a new key")
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "inputs.tar.gz"
        with tarfile.open(archive, "w:gz", dereference=True) as bundle:
            bundle.add(directory, arcname="work/inputs")
        transport.stage(archive, key, create_only=True)
    print(json.dumps({"key": key, "staged": "now"}))


def plan(*, campaign_id: str, repo_key: str, inputs_key: str | None, restore: list[str],
         units: list[dict], unit_hours: float | None, hours: float | None = None, extend: dict | None = None,
         cpu: bool = False, high_mem: bool = False) -> dict:
    """Each unit repeats idempotent bootstrap and reserves five minutes of its timeout for
    publication. `extend`, the campaign's current plan, keeps its inputs, session and deadline."""
    inputs = [{"key": repo_key, "path": "inputs/repo.tar.gz"}]
    if inputs_key is not None:
        inputs.append({"key": inputs_key, "path": "inputs/inputs.tar.gz"})
    for index, key in enumerate(restore):
        if not transport.exists(key):
            raise ValueError(f"restore archive {key} is not published")
        inputs.append({"key": key, "path": f"restore/{index:03d}.tar.gz"})
    session = {**({"cpu": True} if cpu else {"gpu": "L4"}), "high_mem": high_mem}
    if extend is None:
        base = {"campaign_id": campaign_id, "session": session, "deadline_seconds": int(hours * 3600),
                "inputs": inputs, "units": []}
    elif (extend["campaign_id"], extend["session"], extend["inputs"]) != (campaign_id, session, inputs):
        raise ValueError("an extension keeps the campaign id, session and inputs of the plan it extends")
    else:
        base = extend
    planned = {unit["unit_id"] for unit in base["units"]}
    plan_units = []
    for unit in units:
        if not _UNIT_KEYS <= set(unit) <= _UNIT_KEYS | {"hours"} or unit["provider"] not in _PROVIDERS:
            raise ValueError(f"invalid unit {unit}")
        if cpu and unit["provider"] != "cpu":
            raise ValueError(f"CPU session cannot run {unit['provider']} unit {unit['unit_id']!r}")
        if unit["unit_id"] in planned:
            raise ValueError(f"{unit['unit_id']} is already planned in {campaign_id}")
        if transport.exists(transport.unit_output_key(campaign_id, unit["unit_id"])):
            raise ValueError(f"{unit['unit_id']} is already published in {campaign_id}")
        unit_timeout = unit.get("hours", unit_hours)
        if unit_timeout is None:
            raise ValueError(f"unit {unit['unit_id']!r} needs `hours` or --unit-hours")
        timeout = int(unit_timeout * 3600)
        if base["deadline_seconds"] < timeout:
            raise ValueError(f"deadline shorter than the timeout of unit {unit['unit_id']!r}")
        input_flags = "".join(f" --input-key {shlex.quote(item['key'])}" for item in inputs)
        wrapper = (f'"$PY" repo/scripts/colab/unit.py --base {WORK_ROOT} --unit-id {unit["unit_id"]} '
                   f"--seconds {timeout - 300} --provider {unit['provider']}"
                   f"{' --partial-ok' if unit['partial_ok'] else ''}{input_flags} -- "
                   + " ".join(shlex.quote(part) for part in unit["command"]))
        command = (f"cd {WORK_ROOT} && (test -d repo || "
                   "(mkdir -p repo && tar -xzf inputs/repo.tar.gz -C repo)) && "
                   f"PY=$(python3 repo/scripts/colab/host.py {WORK_ROOT}{' --cpu' if cpu else ''}) "
                   f"&& {wrapper}")
        plan_units.append({"unit_id": unit["unit_id"], "outputs": f"units/{unit['unit_id']}",
                           "timeout_seconds": timeout, "commands": [command]})
        planned.add(unit["unit_id"])
    return {**base, "units": [*base["units"], *plan_units]}


def fetch(campaigns: list[str], unit_ids: list[str], work: Path) -> None:
    fetched = []
    for campaign in campaigns:
        for unit_id in unit_ids:
            key = transport.unit_output_key(campaign, unit_id)
            archive = work.parent / "downloads" / campaign / f"{unit_id}.tar.gz"
            if not archive.exists():
                if not transport.exists(key):
                    continue
                transport.fetch(key, archive)
            restore_archive(archive, work.parent / "campaigns" / campaign)
            fetched.append(key)
        merge_units(work.parent / "campaigns" / campaign / "units", work)
    print(json.dumps({"fetched": fetched, "work": str(work)}))


def script_units(items: list[str], provider: str, partial_ok: bool) -> list[dict]:
    """`ID=SCRIPT` shorthands as units running the bash script strictly."""
    units = []
    for item in items:
        unit_id, separator, script = item.partition("=")
        if not separator or not unit_id or not script:
            raise ValueError(f"--unit needs ID=SCRIPT, got {item!r}")
        units.append({"unit_id": unit_id, "provider": provider, "partial_ok": partial_ok,
                      "command": ["bash", "-c", "set -euo pipefail; export NVIDIA_TF32_OVERRIDE=0; " + script]})
    return units


def drive(plan_path: Path, attempts: int, wait_seconds: int) -> int:
    """Run a plan until its campaign completes. A failure before any unit started (allocation) is
    reconciled and retried; once a unit started, a controller failure resumes by rerunning the plan."""
    campaign = json.loads(plan_path.read_text())["campaign_id"]
    runner = [sys.executable, str(REPO / "scripts/colab/runner.py")]
    started = False
    for attempt in range(1, attempts + 1):
        print(json.dumps({"campaign_id": campaign, "event": "drive_attempt", "attempt": attempt}),
              file=sys.stderr, flush=True)
        process = subprocess.Popen([*runner, "run", str(plan_path), "--wait-seconds", str(wait_seconds)],
                                   stderr=subprocess.PIPE, text=True)
        for line in process.stderr:
            sys.stderr.write(line)
            sys.stderr.flush()
            started = started or '"event": "unit_started"' in line
        if process.wait() == 0:
            return 0
        if not started:
            subprocess.run([*runner, "reconcile", campaign], stdout=subprocess.DEVNULL, check=False)
        time.sleep(45 if started else 120)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    repo = sub.add_parser("stage-repo")
    repo.add_argument("--key", required=True)
    repo.add_argument("--revision", metavar="REV",
                      help="stage tracked sources at this git revision instead of the checkout")
    repo.add_argument("--include", action="append", default=[], metavar="DIRECTORY")
    directory = sub.add_parser("stage-dir")
    directory.add_argument("--dir", type=Path, required=True)
    directory.add_argument("--key", required=True)
    planned = sub.add_parser("plan")
    planned.add_argument("--campaign-id", required=True)
    planned.add_argument("--repo-key", required=True)
    planned.add_argument("--inputs-key")
    planned.add_argument("--cpu", action="store_true", help="allocate a CPU host for CPU-only units")
    planned.add_argument("--high-mem", action="store_true", help="request a high-memory host")
    planned.add_argument("--restore", action="append", default=[], metavar="KEY")
    planned.add_argument("--units", type=Path, help="units file")
    planned.add_argument("--unit", action="append", default=[], metavar="ID=SCRIPT",
                         help="a unit running this bash script; repeatable, instead of --units")
    planned.add_argument("--provider", choices=sorted(_PROVIDERS), default="cuda-fp16", help="of --unit units")
    planned.add_argument("--strict", action="store_true", help="--unit units publish nothing unless they succeed")
    planned.add_argument("--hours", type=float, help="campaign deadline; an extension keeps its plan's")
    planned.add_argument("--unit-hours", type=float, help="timeout of units without their own `hours`")
    planned.add_argument("--output", type=Path, required=True)
    planned.add_argument("--extend", action="store_true",
                         help="append the units to the plan at --output, which may be running")
    driven = sub.add_parser("drive")
    driven.add_argument("plan", type=Path)
    driven.add_argument("--attempts", type=int, default=60)
    driven.add_argument("--wait-seconds", type=int, default=3600, help="capacity wait of each attempt")
    fetched = sub.add_parser("fetch")
    fetched.add_argument("--campaign", action="append", required=True)
    fetched.add_argument("--unit", action="append", required=True, metavar="ID", help="repeatable")
    fetched.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "stage-repo":
        stage_repo(args.key, args.include, args.revision)
    elif args.action == "stage-dir":
        stage_dir(args.dir.expanduser(), args.key)
    elif args.action == "plan":
        if (args.units is None) == (not args.unit):
            parser.error("plan needs exactly one of --units and --unit")
        if args.extend == (args.hours is not None):
            parser.error("plan needs exactly one of --hours and --extend")
        units = (json.loads(args.units.read_text()) if args.units is not None
                 else script_units(args.unit, args.provider, not args.strict))
        value = plan(campaign_id=args.campaign_id, repo_key=args.repo_key, inputs_key=args.inputs_key,
                     restore=args.restore, units=units, unit_hours=args.unit_hours, hours=args.hours,
                     extend=json.loads(args.output.read_text()) if args.extend else None,
                     cpu=args.cpu, high_mem=args.high_mem)
        _save(args.output, value)
        print(json.dumps({"plan": str(args.output), "units": [u["unit_id"] for u in value["units"]]}))
    elif args.action == "drive":
        raise SystemExit(drive(args.plan, args.attempts, args.wait_seconds))
    else:
        fetch(args.campaign, args.unit, args.work.expanduser())


if __name__ == "__main__":
    main()
