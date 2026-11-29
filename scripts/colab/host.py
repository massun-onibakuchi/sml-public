#!/usr/bin/env python3
"""Idempotent Colab GPU host bootstrap for campaign units: unpack, build, probe.

Run with the host's system Python from the campaign base (``/content/campaign``) once the
plan's inputs are fetched: ``inputs/repo.tar.gz`` (``campaign.py stage-repo``), optionally
``inputs/inputs.tar.gz`` (``campaign.py stage-dir``, unpacked into the base) and every
``restore/*.tar.gz`` published unit, restored in name order. It syncs the locked environment
with the native, export, CUDA 12 and TensorRT extras (docs/remote-compute.md) into ``venv``,
builds the native extension in place and records the stack, physical RAM and free disk in
``environment.json``. Prints the venv interpreter path as the last stdout line.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def run(argv, **kwargs):
    subprocess.run(argv, check=True, **kwargs)


def unpack(base: Path) -> None:
    repo = base / "repo"
    if not repo.exists():
        repo.mkdir(parents=True)
        with tarfile.open(base / "inputs/repo.tar.gz") as bundle:
            bundle.extractall(repo, filter="data")
    inputs = base / "inputs/inputs.tar.gz"
    marker = base / "restored.json"
    done = set(json.loads(marker.read_text())) if marker.exists() else set()
    if inputs.exists() and "inputs" not in done:
        with tarfile.open(inputs) as bundle:
            bundle.extractall(base, filter="data")
        done.add("inputs")
    sys.path.insert(0, str(repo / "scripts"))
    from experiment_snapshots import restore_archive

    for archive in sorted((base / "restore").glob("*.tar.gz")):
        if archive.name not in done:
            restore_archive(archive, base)
            done.add(archive.name)
    marker.write_text(json.dumps(sorted(done)) + "\n")


def environment(base: Path) -> Path:
    venv, marker = base / "venv", base / "bootstrap.json"
    python = venv / "bin/python"
    if marker.exists():
        return python
    started = time.monotonic()
    run([sys.executable, "-m", "pip", "install", "-q", "uv==0.12.9"])
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)}
    run([sys.executable, "-m", "uv", "sync", "--locked", "--python", "3.12", "--group", "native",
         "--extra", "export", "--extra", "cuda12", "--extra", "tensorrt", "--no-install-project"],
        cwd=base / "repo", env=env)
    run([str(python), "setup.py", "build_ext", "--inplace", "-j", str(os.cpu_count())],
        cwd=base / "repo", stdout=subprocess.DEVNULL)
    probe = ("import json, os, onnxruntime as ort, torch; "
             "assert torch.cuda.is_available(); "
             "assert 'TensorrtExecutionProvider' in ort.get_available_providers(); "
             "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
             "'onnxruntime': ort.__version__, 'providers': ort.get_available_providers(), "
             "'device': torch.cuda.get_device_name(), 'cpus': os.cpu_count()}))")
    described = json.loads(subprocess.run([str(python), "-c", probe], check=True, capture_output=True,
                                          text=True, cwd=base / "repo").stdout)
    described["platform"] = platform.platform()
    described["mem_total_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    described["disk_free_bytes"] = shutil.disk_usage(base).free
    (base / "environment.json").write_text(json.dumps(described, indent=2) + "\n")
    marker.write_text(json.dumps({"environment": described, "wall_seconds": time.monotonic() - started}) + "\n")
    return python


def main() -> None:
    base = Path(sys.argv[1]).resolve()
    unpack(base)
    print(environment(base), flush=True)


if __name__ == "__main__":
    main()
