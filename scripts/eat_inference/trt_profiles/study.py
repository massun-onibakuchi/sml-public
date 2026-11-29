"""Kaggle entry: narrow-profile build gate, then matched native timings and PUCT-128 roots.

Inputs: CPU-qualified RX-{dense,packed} and Gate-{dense,packed} model directories.
Only one visible device. Child processes do not share ORT sessions. A failed build is
saved as a result; runtime/dependency errors and timeouts are not performance evidence.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile
import time

import cmake
import onnxruntime as ort
import splendor_game


def main(graphs: Path, out: Path, tmp: Path):
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    packages = Path(sysconfig.get_path("purelib"))
    libs = [
        *packages.glob("nvidia/*/lib"),
        *packages.glob("tensorrt*libs"),
        packages / "torch/lib",
        Path(splendor_game.NATIVE_PREFIX) / "lib",
        packages / "onnxruntime/capi",
    ]
    (runtime,) = (packages / "onnxruntime/capi").glob("libonnxruntime.so*")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="0",
        NVIDIA_TF32_OVERRIDE="0",
        OMP_NUM_THREADS="1",
        LD_LIBRARY_PATH=os.pathsep.join(
            [*map(str, libs), os.environ.get("LD_LIBRARY_PATH", "")]
        ),
        CPPSML_ORT_LIB=str(runtime),
        SML_ONNX_CACHE_DIR=str(tmp / "engines"),
    )
    cm = Path(cmake.CMAKE_BIN_DIR) / "cmake"
    build = tmp / "build"
    subprocess.run(
        [
            cm,
            "-S",
            Path(__file__).resolve().parent,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCPPSML={Path.cwd()}/cppsml",
            f"-DCMAKE_PREFIX_PATH={splendor_game.NATIVE_PREFIX}",
        ],
        check=True,
    )
    subprocess.run(
        [
            cm,
            "--build",
            build,
            "--target",
            "profile_probe",
            "cppsml_inference_benchmark",
            "--parallel",
            "3",
        ],
        check=True,
    )
    result = dict(gpu=gpu, ort=ort.__version__, records=[])
    deadline = time.monotonic() + 60 * 60

    def run(actor, layout, provider, cap, fp16, args, stock=False):
        tag = "-".join(
            map(str, [actor, layout, provider, "stock" if stock else cap, fp16, *args])
        )
        exe = build / (
            "native/cppsml_inference_benchmark" if stock else "profile_probe"
        )
        options = dict(
            env,
            SML_ONNX_PROVIDER=provider,
            STUDY_MAX_ROWS=str(cap),
            STUDY_FP16=str(fp16),
            CPPSML_ONNX_MODEL=str(graphs / f"{actor}-{layout}" / "model.onnx"),
        )
        log = out / f"{tag}.log"
        t = time.monotonic()
        if deadline <= t:
            raise TimeoutError("campaign time limit")
        with log.open("w") as err, (out / f"{tag}.txt").open("w") as stdout:
            try:
                code = subprocess.run(
                    [exe, *map(str, args)],
                    env=options,
                    stdout=stdout,
                    stderr=err,
                    timeout=min(300, deadline - t),
                ).returncode
            except subprocess.TimeoutExpired:
                code = "timeout"
        row = dict(tag=tag, code=code, seconds=time.monotonic() - t)
        result["records"].append(row)
        (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(tag, code, round(row["seconds"], 1), flush=True)
        if code and provider == "cuda":
            raise RuntimeError(f"CUDA control failed: {tag}")
        return code == 0

    for actor in ("RX", "Gate"):
        # Change only the maximum profile: same precision, workspace, graph bytes,
        # input and strict whole-graph assignment. Then separately run each maximum.
        def probe(cap, b, k, fp16=0, stock=False):
            return run(actor, "dense", "tensorrt", cap, fp16, ["shape", b, k], stock)

        run(actor, "dense", "cuda", 128, 0, ["shape", 1, 1])
        probe(512, 1, 1, stock=True)
        small = probe(128, 1, 1) and probe(128, 128, 64)
        large = probe(512, 1, 1) and probe(512, 512, 64)
        wide = probe(128, 8, 557)
        if not ((small or large) and wide):
            # Obtain the independent build outcome for both actors, no timing of fallback.
            continue
        cap = 512 if large else 128
        for provider, layout, fp16 in [
            ("cuda", "packed", 0),
            ("cuda", "dense", 0),
            ("tensorrt", "dense", 0),
            ("tensorrt", "dense", 1),
        ]:
            if fp16 and not (probe(cap, 1, 1, 1) and probe(cap, 8, 557, 1)):
                continue
            for mode in ("batches", "moves-512", "roots"):
                if not run(actor, layout, provider, cap, fp16, [mode]):
                    break


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(sys.argv[1]), Path(sys.argv[2]), Path(tmp))
