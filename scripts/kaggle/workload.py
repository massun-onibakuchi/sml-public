"""Kaggle saved-run entrypoint: build the bundled source trees, then run the bundled entry.

The attached dataset's `source.bundle` holds `trees/<name>/` source trees, `inputs/<name>/`
input artifacts, `entry.py` and `run.json` (see `prepare.py`). The entry runs in the first
tree with `SML_TREES` (JSON name -> tree), `SML_INPUTS` (JSON name -> bundled or attached
input path) and `SML_OUTPUT` (a directory under /kaggle/working, saved with the run) set.
For a Python entry, one environment is synced from the first tree's lock, every tree's
extension is built in place, and a runtime probe verifies the provider. The first tree is
on `PYTHONPATH`; an entry comparing revisions runs each tree's work in a child process
with that tree as its working directory and `PYTHONPATH`. A native entry runs with the
host Python and owns its toolchain and builds.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


# The seed-law tag every tree's game wheel is built with (pyproject.toml,
# tool.uv.extra-build-variables); ignored by revisions that build the game from cppsml/.
SEED_NAMESPACE = "sml-native-seed-derivation-v1"

# Runs inside the synced environment with a tree on PYTHONPATH; any failure stops the
# run before the entry starts. The record is saved for downloaded verification.
PROBE = r'''
import json
from pathlib import Path
import os
import site
import sys


def probe(device, source_root, output):
    source_root = Path(source_root).resolve()
    import splendor_ai

    package = Path(splendor_ai.__file__).resolve()
    if not package.is_relative_to(source_root):
        raise RuntimeError(f"splendor_ai imported from {package}, not {source_root}")
    import onnxruntime as ort
    from splendor_ai.bindings import _cppsml  # noqa: F401  (native build check)

    providers = ort.get_available_providers()
    if device == "tensorrt" and "TensorrtExecutionProvider" not in providers:
        raise RuntimeError(f"TensorRT requested but unavailable: {providers}")
    if device in ("cuda", "cuda-fp16") and "CUDAExecutionProvider" not in providers:
        raise RuntimeError(f"CUDA requested but unavailable: {providers}")
    record = {
        "device": device,
        "python": sys.version,
        "executable": sys.executable,
        "user_site_enabled": bool(site.ENABLE_USER_SITE),
        "splendor_ai": str(package),
        "onnxruntime": ort.__version__,
        "onnx_providers": providers,
        "cpus": os.cpu_count(),
    }
    Path(output).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True))


if __name__ == "__main__":
    probe(*sys.argv[1:])
'''


def extract_bundle(bundle: Path, destination: Path) -> None:
    """Extract only regular files and directories inside ``destination``."""
    with tarfile.open(bundle, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"source bundle member is not a regular file: {member.name}")
        # The data filter confines absolute names and rejects escaping paths.
        archive.extractall(destination, members=members, filter="data")


def isolated_environment(environ: dict[str, str], work_root: Path) -> dict[str, str]:
    """Child environment that host Python, uv or virtualenv settings cannot shadow."""
    environment = {
        name: value
        for name, value in environ.items()
        if not name.startswith(("PYTHON", "UV_", "PIP_"))
        and name not in {"VIRTUAL_ENV", "CONDA_PREFIX"}
    }
    environment["PYTHONNOUSERSITE"] = "1"
    # Python, build and install state stays outside /kaggle/working so it is not saved.
    environment["UV_CACHE_DIR"] = str(work_root / "cache")
    environment["UV_PYTHON_INSTALL_DIR"] = str(work_root / "python")
    environment["UV_PROJECT_ENVIRONMENT"] = str(work_root / "venv")
    environment["UV_MANAGED_PYTHON"] = "1"
    environment["UV_PYTHON"] = "3.12"
    return environment


def _build_python(
    trees: dict[str, Path], work_root: Path, output_root: Path,
    device: str, environment: dict[str, str],
) -> str:
    first = next(iter(trees.values()))
    tools = work_root / "tools"
    subprocess.run(
        [sys.executable, "-I", "-m", "pip", "install", "--no-input",
         "--target", str(tools), "uv==0.12.9"],
        env=environment,
        check=True,
    )
    sync = [
        str(tools / "bin/uv"), "sync", "--locked", "--no-default-groups", "--no-install-project",
        "--group", "native", "--extra", "export",
    ]
    if device != "cpu":
        # PyTorch CUDA 12 wheels (the default PyPI build targets a newer driver) and the
        # strict-FP32 TensorRT stack of the native inference backend.
        sync += ["--extra", "cuda12", "--extra", "tensorrt"]
    else:
        sync += ["--extra", "onnxruntime"]
    subprocess.run(sync, cwd=first, env=environment, check=True)
    python = str(work_root / "venv/bin/python")
    for tree in trees.values():
        # Each revision gets its own game wheel beside the in-place AI extension.
        # PYTHONPATH=<tree> then selects that revision's rules as well as its AI code.
        # The game distribution is the `extern/splendor-game` submodule, or `cppsml/` in
        # revisions from before it became its own repository.
        game = next(
            (tree / path for path in ("extern/splendor-game", "cppsml")
             if (tree / path / "pyproject.toml").is_file()),
            None,
        )
        if game is not None:
            subprocess.run(
                [str(tools / "bin/uv"), "pip", "install", "--python", python,
                 "--no-deps", "--no-build-isolation", "--target", str(tree), str(game)],
                cwd=tree, env={**environment, "SPLENDOR_GAME_SEED_NAMESPACE": SEED_NAMESPACE},
                check=True, stdout=subprocess.DEVNULL,
            )
        subprocess.run(
            [python, "setup.py", "build_ext", "--inplace", "-j", str(os.cpu_count() or 1)],
            cwd=tree, env=environment, check=True, stdout=subprocess.DEVNULL,
        )
    subprocess.run(
        [python, "-c", PROBE, device, str(first), str(output_root / "runtime-probe.json")],
        cwd=first,
        env={**environment, "PYTHONPATH": str(first)},
        check=True,
    )
    return python


def main(source_dataset: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/sml-kaggle"))
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/sml-run"))
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    work_root = args.work_root.resolve()
    output_root = args.output_root.resolve()
    source_bundle = input_root / "datasets" / source_dataset / "source.bundle"
    if not source_bundle.is_file():
        raise FileNotFoundError(f"staged source bundle not mounted at {source_bundle}")
    work_root.mkdir(parents=True, exist_ok=False)
    bundle = work_root / "bundle"
    extract_bundle(source_bundle, bundle)
    run = json.loads((bundle / "run.json").read_text())
    trees = {name: bundle / "trees" / name for name in run["trees"]}
    first = next(iter(trees.values()))
    inputs = {name: str(bundle / path) for name, path in run["inputs"].items()}
    for name, relative in run["attached_inputs"].items():
        path = input_root / relative
        if not (path.is_file() or path.is_dir()):
            raise FileNotFoundError(f"attached input {name!r} not found at {path}")
        inputs[name] = str(path)

    output_root.mkdir(parents=True, exist_ok=False)
    device = run["device"]
    environment = dict(os.environ)
    python = sys.executable
    if run["build_python"]:
        environment = isolated_environment(environment, work_root)
        python = _build_python(trees, work_root, output_root, device, environment)
        environment["PYTHONPATH"] = str(first)
    entry_environment = {
        **environment,
        "SML_TREES": json.dumps({name: str(path) for name, path in trees.items()}),
        "SML_INPUTS": json.dumps(inputs),
        "SML_OUTPUT": str(output_root),
        "SML_ONNX_PROVIDER": device,
    }
    if device != "cpu":
        entry_environment["NVIDIA_TF32_OVERRIDE"] = "0"
    subprocess.run(
        [python, str(bundle / "entry.py"), *run["entry_args"]],
        cwd=first,
        env=entry_environment,
        check=True,
    )
    print(f"Entry results saved in {output_root}")
