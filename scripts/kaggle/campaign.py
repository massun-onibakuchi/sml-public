"""Run Kaggle campaign units against Colab-compatible GCS keys. Keep signing credentials on the
controller. Grant per-object reads and create-only uploads; skip receipted archives on resume."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
# Keep restored inputs and scratch work outside saved /kaggle/working.
BASE = Path("/tmp/campaign")


def plan(campaign_id: str, units: list[dict], restore: list[str], unit_hours: float,
         inputs_key: str | None = None) -> dict:
    """`inputs_key`: a staged inputs archive (`scripts/colab/campaign.py stage-dir`), unpacked as on a
    Colab host so unit commands read `{work}/inputs` on either."""
    sys.path.insert(0, str(SCRIPTS / "colab"))
    import transport

    for key in (*restore, *(() if inputs_key is None else (inputs_key,))):
        if not transport.exists(key):
            raise ValueError(f"archive {key} is not published")
    planned = []
    for unit in units:
        if set(unit) != {"unit_id", "provider", "partial_ok", "command"}:
            raise ValueError(f"invalid unit {unit}")
        key = transport.unit_output_key(campaign_id, unit["unit_id"])
        if transport.exists(key):
            raise ValueError(f"{key} is already published")
        planned.append({**unit, "key": key, "seconds": int(unit_hours * 3600),
                        "publish": transport.grant_put(key).url})
    return {"campaign_id": campaign_id, "restore": [{"key": k, "url": transport.grant_get(k).url} for k in restore],
            **({} if inputs_key is None else {"inputs": {"key": inputs_key, "url": transport.grant_get(inputs_key).url}}),
            "units": planned}


def run(plan_path: Path, repo: Path, studies: list[str], output: Path, base: Path) -> None:
    sys.path.insert(0, str(SCRIPTS / "colab"))
    sys.path.insert(0, str(SCRIPTS))
    from experiment_snapshots import restore_archive
    from job import fetch_if_absent, open_resumable_session, resumable_upload

    value = json.loads(plan_path.read_text())
    base.mkdir(parents=True, exist_ok=True)
    if not (base / "repo").exists():
        (base / "repo").symlink_to(repo.resolve())
    for item in studies:
        relative, _, source = item.partition("=")
        shutil.copytree(source, repo / relative, dirs_exist_ok=True)
    receipts = output / "campaign"
    receipts.mkdir(parents=True, exist_ok=True)
    restored = receipts / "restored.json"
    done = set(json.loads(restored.read_text())) if restored.exists() else set()
    staged = value.get("inputs")
    if staged is not None and staged["key"] not in done:
        archive = base / "inputs.tar.gz"
        fetch_if_absent(archive, staged["url"])
        with tarfile.open(archive) as bundle:
            bundle.extractall(base, filter="data")
        archive.unlink()
        done.add(staged["key"])
        restored.write_text(json.dumps(sorted(done)) + "\n")
    for index, item in enumerate(value["restore"]):
        if item["key"] in done:
            continue
        started = time.monotonic()
        archive = base / "restore" / f"{index:03d}.tar.gz"
        fetch_if_absent(archive, item["url"])
        restore_archive(archive, base)
        archive.unlink()
        done.add(item["key"])
        restored.write_text(json.dumps(sorted(done)) + "\n")
        print(json.dumps({"restored": item["key"], "seconds": time.monotonic() - started}), flush=True)
    for unit in value["units"]:
        receipt = receipts / f"{unit['unit_id']}.json"
        if receipt.exists():
            continue
        input_flags = [arg for item in (*([staged] if staged else []), *value["restore"])
                       for arg in ("--input-key", item["key"])]
        command = [sys.executable, str(SCRIPTS / "colab" / "unit.py"), "--base", str(base),
                   "--unit-id", unit["unit_id"], "--seconds", str(unit["seconds"] - 300),
                   "--provider", unit["provider"], *(["--partial-ok"] if unit["partial_ok"] else []),
                   *input_flags, "--", *unit["command"]]
        status = subprocess.run(command).returncode
        snapshot = base / "units" / unit["unit_id"]
        executions = sorted(snapshot.glob("receipts/*/execution.json"))
        record = json.loads(executions[-1].read_text()) if executions else {"status": "missing"}
        if record["status"] in ("succeeded", "partial"):
            archive = base / f"{unit['unit_id']}.tar.gz"
            with tarfile.open(archive, "w:gz") as bundle:
                bundle.add(snapshot, arcname=f"units/{unit['unit_id']}")
            sha256 = resumable_upload(archive, open_resumable_session(unit["publish"]))
            receipt.write_text(json.dumps({"key": unit["key"], "status": record["status"], "sha256": sha256,
                                           "bytes": archive.stat().st_size, "execution": record}, indent=1) + "\n")
            archive.unlink()
            print(json.dumps({"published": unit["key"], "status": record["status"]}), flush=True)
        shutil.copytree(snapshot / "receipts", receipts / "attempts" / unit["unit_id"], dirs_exist_ok=True)
        if status != 0 and record["status"] not in ("succeeded", "partial"):
            print(json.dumps({"failed": unit["unit_id"], "status": record["status"]}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    planned = sub.add_parser("plan")
    planned.add_argument("--campaign-id", required=True)
    planned.add_argument("--units", type=Path, required=True)
    planned.add_argument("--restore", action="append", default=[])
    planned.add_argument("--inputs-key", help="staged inputs archive unpacked under the campaign base")
    planned.add_argument("--unit-hours", type=float, required=True)
    planned.add_argument("--output", type=Path, required=True)
    running = sub.add_parser("run")
    running.add_argument("--plan", type=Path, required=True)
    running.add_argument("--repo", type=Path, required=True)
    running.add_argument("--study", action="append", default=[], metavar="RELATIVE=DIRECTORY")
    running.add_argument("--output", type=Path, required=True)
    running.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    if args.action == "plan":
        value = plan(args.campaign_id, json.loads(args.units.read_text()), args.restore, args.unit_hours,
                     args.inputs_key)
        args.output.write_text(json.dumps(value, indent=1) + "\n")
        args.output.chmod(0o600)
        print(json.dumps({"plan": str(args.output), "units": [u["unit_id"] for u in value["units"]]}))
    else:
        run(args.plan, args.repo, args.study, args.output, args.base)


if __name__ == "__main__":
    main()
