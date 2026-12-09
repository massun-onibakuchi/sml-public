"""Run the bundled entry in the first tree. SML_TREES and SML_INPUTS map names to host paths;
SML_OUTPUT is saved with the run. Native entries own their toolchains."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile


# Game-wheel seed tag for pyproject.toml's tool.uv.extra-build-variables; cppsml/ builds ignore it.
SEED_NAMESPACE = "sml-native-seed-derivation-v1"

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
    # Keep Python, build and install state outside saved /kaggle/working.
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
        # Default PyPI PyTorch targets a newer driver; native inference needs strict-FP32 TensorRT.
        sync += ["--extra", "cuda12", "--extra", "tensorrt"]
    else:
        sync += ["--extra", "onnxruntime"]
    subprocess.run(sync, cwd=first, env=environment, check=True)
    python = str(work_root / "venv/bin/python")
    for tree in trees.values():
        # Colocate each game wheel with its AI extension so PYTHONPATH selects matching rules and
        # AI.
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


def _describe_input_root(input_root: Path, *, limit: int = 32) -> str:
    if not input_root.exists():
        return f"{input_root} does not exist"
    entries: list[str] = []
    for path in sorted(input_root.rglob("*")):
        relative = path.relative_to(input_root)
        if len(relative.parts) <= 4:
            entries.append(relative.as_posix())
            if len(entries) >= limit:
                entries.append("...")
                break
    return ", ".join(entries) if entries else "(empty)"


def _resolve_dataset_path(input_root: Path, relative: str) -> Path:
    primary = input_root / relative
    if primary.exists():
        return primary
    parts = Path(relative).parts
    if len(parts) >= 3 and parts[0] == "datasets":
        # Kaggle mounts datasets either under datasets/<owner>/<slug> or directly under <slug>.
        fallback = input_root.joinpath(parts[2], *parts[3:])
        if fallback.exists():
            return fallback
    return primary


def main(source_dataset: str) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work-root", type=Path, default=Path("/tmp/sml-kaggle"))
    parser.add_argument("--output-root", type=Path, default=Path("/kaggle/working/sml-run"))
    args = parser.parse_args()
    input_root = args.input_root.resolve()
    work_root = args.work_root.resolve()
    output_root = args.output_root.resolve()
    source_bundle = _resolve_dataset_path(input_root, f"datasets/{source_dataset}/source.bundle")
    if not source_bundle.is_file():
        raise FileNotFoundError(
            f"staged source bundle not mounted at {source_bundle} "
            f"(under {input_root}: {_describe_input_root(input_root)})"
        )
    work_root.mkdir(parents=True, exist_ok=False)
    bundle = work_root / "bundle"
    extract_bundle(source_bundle, bundle)
    run = json.loads((bundle / "run.json").read_text())
    trees = {name: bundle / "trees" / name for name in run["trees"]}
    first = next(iter(trees.values()))
    inputs = {name: str(bundle / path) for name, path in run["inputs"].items()}
    for name, relative in run["attached_inputs"].items():
        path = _resolve_dataset_path(input_root, relative)
        if not (path.is_file() or path.is_dir()):
            raise FileNotFoundError(
                f"attached input {name!r} not found at {path} "
                f"(under {input_root}: {_describe_input_root(input_root)})"
            )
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
