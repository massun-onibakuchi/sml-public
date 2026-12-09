#!/usr/bin/env python3
"""From /content/campaign, unpack staged inputs, restore units in order, build the locked
environment and print only its interpreter path."""
import argparse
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
    subprocess.run(argv, check=True, stdout=sys.stderr, **kwargs)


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


def environment(base: Path, *, cpu: bool) -> Path:
    venv, marker = base / "venv", base / "bootstrap.json"
    python = venv / "bin/python"
    if marker.exists():
        return python
    started = time.monotonic()
    run([sys.executable, "-m", "pip", "install", "-q", "uv==0.12.9"])
    env = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)}
    runtime_extras = ["--extra", "onnxruntime"] if cpu else ["--extra", "cuda12", "--extra", "tensorrt"]
    run([sys.executable, "-m", "uv", "sync", "--locked", "--python", "3.12", "--group", "native",
         "--extra", "export", *runtime_extras, "--no-install-project"], cwd=base / "repo", env=env)
    run([str(python), "setup.py", "build_ext", "--inplace", "-j", str(os.cpu_count())], cwd=base / "repo")
    checks = ("assert 'CPUExecutionProvider' in ort.get_available_providers(); " if cpu else
              "assert torch.cuda.is_available(); "
              "assert 'TensorrtExecutionProvider' in ort.get_available_providers(); ")
    probe = ("import json, os, onnxruntime as ort, torch; " + checks +
             "print(json.dumps({'torch': torch.__version__, 'cuda': torch.version.cuda, "
             "'onnxruntime': ort.__version__, 'providers': ort.get_available_providers(), "
             f"'device': {'None' if cpu else 'torch.cuda.get_device_name()'}, 'cpus': os.cpu_count()}}))")
    described = json.loads(subprocess.check_output([str(python), "-c", probe], text=True, cwd=base / "repo"))
    described["platform"] = platform.platform()
    described["mem_total_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    described["disk_free_bytes"] = shutil.disk_usage(base).free
    (base / "environment.json").write_text(json.dumps(described, indent=2) + "\n")
    marker.write_text(json.dumps({"environment": described, "wall_seconds": time.monotonic() - started}) + "\n")
    return python


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    base = args.base.resolve()
    unpack(base)
    print(environment(base, cpu=args.cpu), flush=True)


if __name__ == "__main__":
    main()
