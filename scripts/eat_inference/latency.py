"""Time checkpoints on the original L4 moves grid’s 15 MAIN roots."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from unit import HERE, child, environment, log_tail, write


def checkpoints(work):
    for name in ("SW-s1", "RXema-s1"):
        yield name, work / "inputs/ckpt" / f"{name}.pt"
    for name in ("RX-Gate-A-s1", "RX8-Gate-s1", "R384-Gate-s1"):
        path = work / "eat-gpu/fits" / name / f"{name}@ema.pt"
        if path.exists():
            yield name, path


def benchmark_binary(scratch):
    import cmake
    import splendor_game

    cm = Path(cmake.CMAKE_BIN_DIR) / "cmake"
    target = "cppsml_inference_benchmark"
    build = scratch / "build"
    subprocess.run(
        [
            cm,
            "-S",
            HERE.parents[1] / "cppsml",
            "-B",
            build,
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCPPSML_BUILD_TESTS=OFF",
            "-DCPPSML_USE_INSTALLED_GAME=ON",
            f"-DCMAKE_PREFIX_PATH={splendor_game.NATIVE_PREFIX}",
        ],
        check=True,
    )
    subprocess.run(
        [cm, "--build", build, "--target", target, "--parallel", "4"], check=True
    )
    return build / target


def measure(binary, mode, env, log):
    with log.open("w") as stream:
        subprocess.run([binary, mode], env=env, stdout=stream, check=True)
    return [
        dict(field.split("=", 1) for field in line.split())
        for line in log.read_text().splitlines()
    ]


def arm(binary, graph, runtime, name, layout, summary, out):
    env = dict(os.environ, CPPSML_ONNX_MODEL=str(graph), CPPSML_ORT_LIB=str(runtime))
    prefix = f"{name}-{layout}"
    moves = measure(binary, "moves-512", env, out / f"{prefix}-moves.txt")
    records = summary["moves"]
    if [
        (int(r["simulations"]), int(r["leaf_batch"]), int(r["moves"])) for r in moves
    ] != [(512, 1, 15), (512, 16, 15)]:
        raise ValueError(f"{prefix}: incomplete timing grid")
    for row in moves:
        leaf = int(row["leaf_batch"])
        ms = float(row["ms_per_move"])
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"{prefix}: invalid ms/move {ms}")
        baseline = (
            ms
            if name == "SW-s1"
            else records[f"SW-s1-{layout}-{leaf}"]["mean_ms_per_move"]
        )
        records[f"{prefix}-{leaf}"] = dict(
            mean_ms_per_move=ms,
            latency_ratio_to_sw=ms / baseline,
            evaluator_calls=int(row["calls"]),
            evaluator_rows=int(row["rows"]),
        )
    if layout == "packed":
        (row,) = measure(binary, "batch-128", env, out / f"{prefix}-batch.txt")
        rate = float(row["rows_per_second"])
        if int(row["batch"]) != 128 or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"{prefix}: invalid batch measurement")
        rates = summary["packed_B128"]
        baseline = rate if name == "SW-s1" else rates["SW-s1"]["evaluations_per_second"]
        rates[name] = dict(
            evaluations_per_second=rate, throughput_ratio_to_sw=rate / baseline
        )


def require_strict_cuda(info):
    if (
        os.environ.get("SML_ONNX_PROVIDER") != "cuda"
        or os.environ.get("NVIDIA_TF32_OVERRIDE") != "0"
        or info["resolved_provider"] != "CUDAExecutionProvider"
        or not info["provider_chain"]
        or info["provider_chain"][0][0] != "CUDAExecutionProvider"
        or info["provider_chain"][0][1].get("use_tf32") != "0"
    ):
        raise RuntimeError(f"latency requires strict FP32 CUDA for both qualification and timing: {info}")


def run(work, scratch, out):
    import torch
    import onnxruntime as ort
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.bindings.onnx_runtime import execution_info, runtime_library
    from splendor_ai.eat.model import EAT_CHECKPOINT_CONTRACT, load_eat_checkpoint
    from splendor_ai.eat.onnx_export import publish_onnx_actor

    torch.set_num_threads(1)
    gpu = torch.cuda.get_device_name()
    info = execution_info()
    require_strict_cuda(info)
    runtime = runtime_library()
    binary = benchmark_binary(scratch)
    summary = dict(
        gpu=gpu,
        ort=ort.__version__,
        configuration=info["configuration"],
        status="running",
        sample="Prior latency grid: sample_states(seed=4242, cap=160); root 0 warmup, roots 1..15 timed. "
        "Fresh noise-free PUCT-512, seed 7000+i; one game at a time.",
        moves={},
        packed_B128={},
        checkpoints={},
    )
    for name, path in checkpoints(work):
        model = load_eat_checkpoint(path)
        digest = sha256_file(path)
        summary["checkpoints"][name] = dict(
            path=str(path.relative_to(work)), sha256=digest, config=model.config
        )
        for layout in ("packed", "dense"):
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                try:
                    actor = publish_onnx_actor(
                        model,
                        {"kind": EAT_CHECKPOINT_CONTRACT, "payload_sha256": digest},
                        Path(tmp) / "actor",
                        row_layout=layout,
                    )
                except (AssertionError, RuntimeError) as error:
                    raise RuntimeError(f"{name}-{layout}: CUDA actor qualification failed") from error
                arm(
                    binary,
                    actor.root / "model.onnx",
                    runtime,
                    name,
                    layout,
                    summary,
                    out,
                )
            write(out / "results.json", summary)
            print(name, layout, "measured", flush=True)
    summary["status"] = "finished"
    write(out / "results.json", summary)


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    out = work / "perf-latency" / f"run-{time.time_ns()}"
    out.mkdir(parents=True)

    def stop(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with tempfile.TemporaryDirectory(prefix="eat-latency-") as tmp:
        scratch = Path(tmp)
        log = out / "command.log"
        code = child(
            ["worker", work, scratch, out],
            environment(scratch),
            log,
            start + 24 * 60 - time.monotonic(),
            script=Path(__file__).resolve(),
        )
        if code != 0:
            raise RuntimeError(f"latency unit failed ({code}): {log_tail(log)}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        run(*map(Path, sys.argv[2:]))
    else:
        main()
