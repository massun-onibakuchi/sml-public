#!/usr/bin/env python3
"""Run one campaign unit's command on a bootstrapped host and publish its durable outputs.

    python unit.py --base BASE --unit-id ID --seconds S [--provider cuda|cuda-fp16|tensorrt|cpu]
        [--partial-ok] -- PROGRAM ARGS...

``BASE`` holds ``repo/`` (``host.py``), ``work/`` and ``units/<unit>/work`` snapshots of
already published units. The command runs from ``repo/`` with ``{python}``, ``{repo}`` and
``{work}`` in its arguments replaced by the venv interpreter, the source tree and the work
tree; every published unit is merged into ``work/`` first. On success the unit's snapshot
``units/<ID>/work`` receives the files the command added or changed (``scripts/
experiment_snapshots.py``), which the runner archives and publishes. A command killed at its
deadline fails the unit, unless ``--partial-ok`` declares that whatever it committed is
recoverable progress (a resumable run committing atomically): the unit then publishes that
as ``partial``. A failed attempt keeps its outputs as attempt evidence, never as work.
Controlled-timeout publication does not survive sudden loss of the host; resumable commands
bound that loss to the work since their last commit of an earlier published unit.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment_snapshots import durable_files, merge_units, snapshot_delta  # noqa: E402


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    temporary.replace(path)


def _stop(process: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_unit(base: Path, unit_id: str, seconds: float, command: list[str], *,
             provider: str, partial_ok: bool, python: str) -> str:
    """Run the unit and publish its snapshot; returns the unit status."""
    repo, work, published = base / "repo", base / "work", base / "units"
    snapshot = published / unit_id
    attempt = snapshot / "receipts" / str(time.time_ns())
    receipt = attempt / "execution.json"
    places = {"{python}": python, "{repo}": str(repo), "{work}": str(work)}
    argv = []
    for part in command:
        for placeholder, value in places.items():
            part = part.replace(placeholder, value)
        argv.append(part)
    record = {"unit_id": unit_id, "argv": argv, "provider": provider, "status": "running",
              "returncode": None, "wall_seconds": None}
    _save(receipt, record)
    started = time.monotonic()
    deadline = started + seconds  # restoration time counts against the unit's allowance
    before: dict = {}
    monitor = gpu_log = None
    try:
        work.mkdir(parents=True, exist_ok=True)
        before = merge_units(published, work)
        # The first unit has no published snapshot, but the host may already have
        # unpacked several GB of staged inputs. They are not new unit outputs.
        before.update({Path('inputs') / rel: digest
                       for rel, digest in durable_files(work / 'inputs').items()})
        if shutil.which("nvidia-smi"):
            gpu_log = (attempt / "gpu.csv").open("w")
            monitor = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits", "--loop-ms=5000"],
                stdout=gpu_log, stderr=subprocess.STDOUT, start_new_session=True)
        env = dict(os.environ, PYTHONPATH=str(repo), CUBLAS_WORKSPACE_CONFIG=":4096:8",
                   NVIDIA_TF32_OVERRIDE="0", SML_ONNX_PROVIDER=provider,
                   SML_ONNX_CACHE_DIR=str(base / "onnx-cache"))
        with (attempt / "command.log").open("w") as log:
            process = subprocess.Popen(argv, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                record["returncode"] = process.wait(timeout=max(0.1, deadline - time.monotonic()))
                record["status"] = "succeeded" if record["returncode"] == 0 else "failed"
            except subprocess.TimeoutExpired:
                _stop(process)
                record["returncode"] = process.returncode
                record["status"] = "partial" if partial_ok else "timed_out"
    except BaseException as error:
        record.update(status="failed", error=repr(error))
    finally:
        if monitor is not None:
            _stop(monitor)
        if gpu_log is not None:
            gpu_log.close()
        durable = record["status"] in ("succeeded", "partial")
        snapshot_delta(work, snapshot / "work" if durable else attempt / "partial", before)
        record["wall_seconds"] = time.monotonic() - started
        _save(receipt, record)
        if (base / "environment.json").exists():
            shutil.copy2(base / "environment.json", snapshot / "environment.json")
    if record["status"] not in ("succeeded", "partial"):
        log = attempt / "command.log"
        if log.exists():
            print(log.read_bytes()[-12_000:].decode("utf-8", errors="replace"), flush=True)
    print(json.dumps({"receipt": str(receipt), "status": record["status"]}), flush=True)
    return record["status"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--unit-id", required=True)
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--provider", choices=("cuda", "cuda-fp16", "tensorrt", "cpu"), default="tensorrt")
    parser.add_argument("--partial-ok", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command follows --")
    status = run_unit(args.base.resolve(), args.unit_id, args.seconds, command,
                      provider=args.provider, partial_ok=args.partial_ok, python=sys.executable)
    if status not in ("succeeded", "partial"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
