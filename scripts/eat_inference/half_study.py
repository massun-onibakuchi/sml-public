"""Kaggle CUDA study: gate four fresh paired cells on matched FP16 batch rates.

One T4x2 session. Raw visits and pair scores are saved; a budget stop is not a
qualification. Set the limit conservatively for two billed devices plus bootstrap.
"""

from __future__ import annotations
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from unit import HERE, agreement, environment, timings, visits, write


def run(actors, panel, out, tmp, deadline):
    import cmake
    import splendor_game
    from splendor_ai.eat.actor import open_onnx_model
    from splendor_ai.arena.cells import pooled

    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).splitlines()
    if len(gpu) != 2 or not all("T4" in g.split(",")[0].split() for g in gpu):
        raise RuntimeError(f"expected Kaggle T4x2, got {gpu}")
    env = dict(
        environment(tmp),
        PYTHONPATH=str(Path.cwd()),
        CUDA_VISIBLE_DEVICES="0",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    cm = Path(cmake.CMAKE_BIN_DIR) / "cmake"
    build = tmp / "build"
    subprocess.run(
        [
            cm,
            "-S",
            HERE,
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-Dcppsml={Path.cwd()}/cppsml",
            f"-DCMAKE_PREFIX_PATH={splendor_game.NATIVE_PREFIX}",
        ],
        check=True,
    )
    subprocess.run(
        [cm, "--build", build, "--target", "panel_strict", "--parallel", "3"],
        check=True,
    )
    shutil.copyfile(panel, out / "panel.arrow")
    summary = dict(gpus=gpu, actors={}, batches={}, status="panel")
    roots = {}
    for name, mode in [("Full", "cuda-fp32"), ("Half", "cuda-mixed")]:
        actor = open_onnx_model(actors / f"{name}-s1")
        summary["actors"][name] = actor.manifest
        if (
            name == "Half"
            and actor.manifest["source_checkpoint"]
            != summary["actors"]["Full"]["source_checkpoint"]
        ):
            raise ValueError("different source weights")
        (tmp / f"{name}-packed").symlink_to(actor.root)
        dest = out / f"{name}-{mode}"
        dest.mkdir()
        subprocess.run(
            [sys.executable, HERE / "worker.py", "arm", tmp, out, name, mode],
            env=env,
            check=True,
        )
        if (
            "cuda.use_tf32=0"
            not in (dest / "configuration.txt").read_text().split(";")[-1].strip()
        ):
            raise RuntimeError("unexpected EP precision")
        summary["batches"][name] = timings(dest / "batches.tsv")
        roots[name] = visits(dest / "visits.tsv")
    summary["root_agreement"] = agreement(roots["Full"], roots["Half"])
    ratio = {
        b: summary["batches"]["Half"][b]["evaluations_per_second"]
        / summary["batches"]["Full"][b]["evaluations_per_second"]
        for b in (128, 512)
    }
    summary["speedup"] = ratio
    print("speedup", ratio, summary["root_agreement"], flush=True)
    # Self-play is the cost driver: gate on B128 and do not regress at B512.
    if ratio[128] < 1.3 or ratio[512] < 1:
        summary["status"] = "below throughput gate"
        write(out / "results.json", summary)
        return

    summary["status"] = "arena"
    write(out / "results.json", summary)
    # Each lane receives two distinct roots; leaf 1 is the deployed reference.
    cmd = [
        sys.executable,
        "-m",
        "splendor_ai.arena.cells",
        "--actors",
        str(actors),
        "--results",
        str(out / "cells"),
        "--seed",
        "1",
        "--pairing",
        "G-fp16=Half@512:Full@512",
        "--cells",
        "4",
        "--cell-pairs",
        "250",
        "--root",
        "202611280301",
        "--offset",
        "0",
        "--combine",
        "1",
        "--workers",
        "2",
        "--leaf-batch",
        "1",
    ]
    lanes = []
    try:
        for i in range(2):
            lanes.append(
                subprocess.Popen(
                    [*cmd, "--first", str(2 * i), "--last", str(2 * i + 1)],
                    env=dict(env, CUDA_VISIBLE_DEVICES=str(i)),
                )
            )
        for p in lanes:
            if p.wait(timeout=max(0.1, deadline - time.monotonic())):
                raise RuntimeError("arena worker failed")
        stats = pooled(out / "cells", "G-fp16")
        assert stats["pairs"] == 1000
        summary.update(
            status="finished",
            arena=stats,
            qualifies=(0.480 < stats["low"] <= 0.500 <= stats["high"]),
        )
    except subprocess.TimeoutExpired:
        summary.update(
            status="budget stop", arena=pooled(out / "cells", "G-fp16"), qualifies=False
        )
    finally:
        for p in lanes:
            if p.poll() is None:
                p.kill()
            p.wait()
        write(out / "results.json", summary)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run(*map(Path, sys.argv[1:]), Path(tmp), time.monotonic() + 155 * 60)
