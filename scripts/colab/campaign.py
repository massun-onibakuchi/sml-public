"""Stage sources and inputs, plan unit campaigns for `runner.py`, fetch published units.

A unit is one resumable command run on a bootstrapped Colab GPU host (`host.py`) by
`unit.py`, which publishes the files it adds under `work/` as
`runs/<campaign>/<unit_id>/outputs.tar.gz`. Studies decide their units; this tool only
stages, plans and fetches. A units file is a JSON array of

    {"unit_id": str, "provider": "cuda"|"cuda-fp16"|"tensorrt"|"cpu", "partial_ok": bool, "command": [str, ...]}

where `command` may name `{python}`, `{repo}` and `{work}` (see `unit.py`).

usage (repository root):
  uv run --group colab python scripts/colab/campaign.py stage-repo --key inputs/<study>/repo-<rev>.tar.gz \\
      [--revision REV] [--include artifacts/experiments/<study>]
  uv run --group colab python scripts/colab/campaign.py stage-dir --dir LOCAL_WORK/inputs --key inputs/<study>/inputs.tar.gz
  uv run --group colab python scripts/colab/campaign.py plan --campaign-id C --repo-key K [--inputs-key K] \\
      [--restore runs/<campaign>/<unit>/outputs.tar.gz ...] --units UNITS.json --hours H --unit-hours U --output PLAN
  nohup uv run --group colab python scripts/colab/runner.py run PLAN > runner.log 2>&1 &
  uv run --group colab python scripts/colab/campaign.py fetch --campaign C --units a,b --work LOCAL_WORK
"""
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
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
from experiment_snapshots import merge_units, restore_archive  # noqa: E402
from source_trees import revision_files  # noqa: E402

COLAB_BASE = "/content/campaign"
_PROVIDERS = {"cuda", "cuda-fp16", "tensorrt", "cpu"}


def _transport():
    sys.path.insert(0, str(REPO / "scripts/colab"))
    import transport

    return transport


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    temporary.replace(path)


def _staged_source(name: str) -> bool:
    return not name.startswith(("artifacts/experiments/", "."))


def stage_repo(key: str, include: list[str], revision: str | None) -> None:
    """Tracked sources, the game submodule's included (no experiment directories, no
    dotfiles), as checked out or at `revision`, plus every `include`d directory as it is on
    disk, uncommitted edits included."""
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
        _transport().stage(archive, key)
    print(json.dumps({"key": key, **({"revision": revision} if revision else {})}))


def stage_dir(directory: Path, key: str) -> None:
    """A local inputs directory as `work/inputs` of every unit's host."""
    transport = _transport()
    if transport.exists(key):
        print(json.dumps({"key": key, "staged": "already"}))
        return
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    with tempfile.TemporaryDirectory() as scratch:
        archive = Path(scratch) / "inputs.tar.gz"
        with tarfile.open(archive, "w:gz", dereference=True) as bundle:
            bundle.add(directory, arcname="work/inputs")
        transport.stage(archive, key)
    print(json.dumps({"key": key, "staged": "now"}))


def plan(*, campaign_id: str, repo_key: str, inputs_key: str | None, restore: list[str],
         units: list[dict], hours: float, unit_hours: float) -> dict:
    """A `runner.py` plan: each unit re-enters the idempotent host bootstrap, then runs its
    command under `unit.py` with five minutes of its timeout left for publication."""
    transport = _transport()
    inputs = [{"key": repo_key, "path": "inputs/repo.tar.gz"}]
    if inputs_key is not None:
        inputs.append({"key": inputs_key, "path": "inputs/inputs.tar.gz"})
    for index, key in enumerate(restore):
        if not transport.exists(key):
            raise ValueError(f"restore archive {key} is not published")
        inputs.append({"key": key, "path": f"restore/{index:03d}.tar.gz"})
    timeout = int(unit_hours * 3600)
    deadline = int(hours * 3600)
    if deadline < timeout:
        raise ValueError("deadline shorter than one unit timeout")
    plan_units = []
    for unit in units:
        if set(unit) != {"unit_id", "provider", "partial_ok", "command"} or unit["provider"] not in _PROVIDERS:
            raise ValueError(f"invalid unit {unit}")
        if transport.exists(f"runs/{campaign_id}/{unit['unit_id']}/outputs.tar.gz"):
            raise ValueError(f"{unit['unit_id']} is already published in {campaign_id}")
        wrapper = (f"$PY repo/scripts/colab/unit.py --base {COLAB_BASE} --unit-id {unit['unit_id']} "
                   f"--seconds {timeout - 300} --provider {unit['provider']}"
                   f"{' --partial-ok' if unit['partial_ok'] else ''} -- "
                   + " ".join(shlex.quote(part) for part in unit["command"]))
        command = (f"cd {COLAB_BASE} && test -d repo || (mkdir -p repo && tar -xzf inputs/repo.tar.gz -C repo); "
                   f"cd {COLAB_BASE} && PY=$(python3 repo/scripts/colab/host.py {COLAB_BASE} | tail -n 1) && {wrapper}")
        plan_units.append({"unit_id": unit["unit_id"], "outputs": f"units/{unit['unit_id']}", "commands": [command]})
    return {"campaign_id": campaign_id, "session": {"gpu": "L4", "high_mem": False},
            "deadline_seconds": deadline, "unit_timeout_seconds": timeout, "inputs": inputs,
            "units": plan_units}


def fetch(campaigns: list[str], unit_ids: list[str], work: Path) -> None:
    """Download published units of named campaigns and merge their work trees into `work`."""
    transport = _transport()
    fetched = []
    for campaign in campaigns:
        for unit_id in unit_ids:
            key = f"runs/{campaign}/{unit_id}/outputs.tar.gz"
            archive = work.parent / "downloads" / campaign / f"{unit_id}.tar.gz"
            if not archive.exists():
                if not transport.exists(key):
                    continue
                transport.fetch(key, archive)
            restore_archive(archive, work.parent / "campaigns" / campaign)
            fetched.append(key)
        merge_units(work.parent / "campaigns" / campaign / "units", work)
    print(json.dumps({"fetched": fetched, "work": str(work)}))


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
    planned.add_argument("--restore", action="append", default=[], metavar="KEY")
    planned.add_argument("--units", type=Path, required=True)
    planned.add_argument("--hours", type=float, required=True)
    planned.add_argument("--unit-hours", type=float, required=True)
    planned.add_argument("--output", type=Path, required=True)
    fetched = sub.add_parser("fetch")
    fetched.add_argument("--campaign", action="append", required=True)
    fetched.add_argument("--units", required=True, help="comma-separated unit ids")
    fetched.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "stage-repo":
        stage_repo(args.key, args.include, args.revision)
    elif args.action == "stage-dir":
        stage_dir(args.dir.expanduser(), args.key)
    elif args.action == "plan":
        value = plan(campaign_id=args.campaign_id, repo_key=args.repo_key, inputs_key=args.inputs_key,
                     restore=args.restore, units=json.loads(args.units.read_text()), hours=args.hours,
                     unit_hours=args.unit_hours)
        _save(args.output, value)
        print(json.dumps({"plan": str(args.output), "units": [u["unit_id"] for u in value["units"]]}))
    else:
        fetch(args.campaign, [u for u in args.units.split(",") if u], args.work.expanduser())


if __name__ == "__main__":
    main()
