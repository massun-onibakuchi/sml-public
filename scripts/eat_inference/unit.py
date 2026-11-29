"""One bounded Colab unit: FP32/TF32 CUDA and whole-graph FP32/FP16 TensorRT.

Run from repo root: {python} {repo}/scripts/eat_inference/unit.py --work {work}
The CUDA pair uses the current packed export; the TensorRT pair uses the dense
export of the same checkpoint. An unavailable TRT engine is evidence, never a
fallback timing. No production precision option or study training store is changed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import sysconfig
import tempfile
import time

HERE = Path(__file__).resolve().parent


def log_tail(path, count=4096):
    with path.open("rb") as f:
        f.seek(max(0, f.seek(0, os.SEEK_END) - count))
        return f.read().decode(errors="replace")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def child(command, env, log, limit, *, script=HERE / "worker.py"):
    """No compiler, engine builder or GPU subprocess survives timeout or cancellation."""
    if limit <= 0:
        raise TimeoutError("unit wall deadline reached")
    with log.open("w") as stream:
        p = subprocess.Popen(
            [sys.executable, str(script), *map(str, command)],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return p.wait(timeout=limit)
        except subprocess.TimeoutExpired:
            return "timeout"
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def visits(path):
    roots = {}
    with path.open() as stream:
        for r in csv.DictReader(stream, delimiter="\t"):
            root = roots.setdefault(int(r["root"]), {})
            n, selected = int(r["visits"]), int(r["selected"])
            if r["key"] in root or n < 0 or selected not in (0, 1):
                raise ValueError(f"invalid visit row in {path}")
            root[r["key"]] = (n, selected)
    if set(roots) != set(range(256)) or any(
        sum(s for _, s in r.values()) != 1 for r in roots.values()
    ):
        raise ValueError(f"incomplete root results in {path}")
    return roots


def agreement(base, probe):
    import numpy as np

    tv, top, selected = [], [], []
    for i in base:
        a, b = base[i], probe[i]
        if list(a) != list(b):
            raise ValueError(f"candidate keys/order differ at addressed root {i}")
        x, y = (np.array(list(v.values())) for v in (a, b))
        selected.append(x[:, 1].argmax() == y[:, 1].argmax())
        nx, ny = x[:, 0], y[:, 0]
        # A proof may resolve a root without visits. The actual selected move is
        # comparable for all roots, a visit distribution only when both have visits.
        if nx.sum() and ny.sum():
            tv.append(float(np.abs(nx / nx.sum() - ny / ny.sum()).sum() / 2))
            top.append(nx.argmax() == ny.argmax())
    if not tv:
        raise ValueError("no comparable root visit distributions")
    return dict(
        roots=len(selected),
        selected_move_agreement=float(np.mean(selected)),
        roots_with_both_visit_laws=len(tv),
        visit_top1_agreement=float(np.mean(top)),
        mean_visit_tv=float(np.mean(tv)),
        p95_visit_tv=float(np.quantile(tv, 0.95)),
        max_visit_tv=max(tv),
    )


def timings(path):
    with path.open() as stream:
        result = {}
        for r in csv.DictReader(stream, delimiter="\t"):
            b, n, runs, seconds = (
                int(r["batch"]),
                int(r["requests"]),
                int(r["runs"]),
                float(r["seconds"]),
            )
            if n < 1 or runs < n or not seconds > 0:
                raise ValueError(f"invalid timing in {path}")
            result[b] = dict(
                evaluations_per_second=b * n / seconds,
                ms_per_request=seconds * 1000 / n,
                requests=n,
                inference_runs=runs,
                seconds=seconds,
            )
    if set(result) != {128, 512}:
        raise ValueError(f"incomplete batch timings in {path}")
    return result


def trt_build_outcome(code, stage, log):
    if code == 42:
        return "provider_unavailable"
    if stage != "warmup":
        return None
    if code == "timeout":
        return "no_engine_before_time_limit"
    error = log_tail(log, 65536).lower().partition("native panel:")[2]
    if error and any(
        s in error
        for s in (
            "build engine",
            "build the engine",
            "build serialized",
            "parser",
            "partition",
            "cpu ep",
            "cpu_ep_fallback",
            "unsupported node",
            "unsupported operator",
            "full provider assignment",
            "no implementation",
            "could not find any implementation",
            "failed to parse",
            "failed to build",
            "does not support",
            "not supported in tensorrt",
        )
    ):
        return "engine_unavailable"
    return None  # don't turn search, data, cache corruption or measurement failures into skips


def environment(scratch):
    packages = Path(sysconfig.get_path("purelib"))
    libs = [
        *packages.glob("nvidia/*/lib"),
        *packages.glob("tensorrt*libs"),
        packages / "torch/lib",
        packages / "splendor_game/_core/lib",
        packages / "onnxruntime/capi",
    ]
    return dict(
        os.environ,
        PYTHONPATH=str(HERE.parents[1]),
        SML_ONNX_PROVIDER="cuda",
        NVIDIA_TF32_OVERRIDE="0",
        SML_ONNX_CACHE_DIR=str(scratch / "engine-cache"),
        OMP_NUM_THREADS="1",
        LD_LIBRARY_PATH=os.pathsep.join(
            [*map(str, libs), os.environ.get("LD_LIBRARY_PATH", "")]
        ),
    )


def run(work, scratch, out, summary, deadline):
    env = environment(scratch)
    log = out / "prepare.log"
    code = child(
        ["prepare", work, scratch, out], env, log, min(420, deadline - time.monotonic())
    )
    if code != 0:
        raise RuntimeError(f"preparation failed ({code}): {log_tail(log)}")
    sizes = json.loads((out / "models.json").read_text())
    trt_left = 2 * len(sizes)
    for trt in (False, True):
        for size in sizes:
            for mode in ("trt-fp32", "trt-fp16") if trt else ("cuda-fp32", "cuda-tf32"):
                arm = f"{size}-{mode}"
                target = out / arm
                target.mkdir()
                options = dict(env, SML_ONNX_PROVIDER="tensorrt" if trt else "cuda")
                if mode == "cuda-tf32":
                    del options["NVIDIA_TF32_OVERRIDE"]
                start = time.monotonic()
                remaining = deadline - start
                # Share remaining time fairly across engine builds; CUDA controls run first.
                limit = remaining / trt_left if trt else min(180, remaining)
                if trt:
                    trt_left -= 1
                log = target / "command.log"
                code = child(["arm", scratch, out, size, mode], options, log, limit)
                record = dict(
                    status="failed",
                    exit=code,
                    wall_seconds=time.monotonic() - start,
                    layout="dense" if trt else "packed",
                )
                summary["arms"][arm] = record
                if code != 0:
                    marker = target / "stage.txt"
                    stage = marker.read_text().strip() if marker.exists() else "startup"
                    record.update(stage=stage, diagnostic=log_tail(log))
                    if not trt:
                        raise RuntimeError(
                            f"{arm} failed in {stage}: {record['diagnostic']}"
                        )
                    record["status"] = trt_build_outcome(code, stage, log) or "failed"
                else:
                    config = (target / "configuration.txt").read_text().strip()
                    expected = (
                        f"trt_fp16_enable={int(mode == 'trt-fp16')}"
                        if trt
                        else f"cuda.use_tf32={int(mode == 'cuda-tf32')}"
                    )
                    if (
                        expected not in config.split(";")
                        or (target / "stage.txt").read_text().strip() != "finished"
                    ):
                        raise RuntimeError(
                            f"{arm} ran with unexpected settings: {config}"
                        )
                    observed = visits(target / "visits.tsv")
                    record.update(
                        configuration=config, batches=timings(target / "batches.tsv")
                    )
                    if mode != "cuda-fp32":
                        record["vs_current_cuda_fp32"] = agreement(
                            visits(out / f"{size}-cuda-fp32/visits.tsv"), observed
                        )
                    if (
                        mode == "trt-fp16"
                        and summary["arms"][f"{size}-trt-fp32"]["status"] == "measured"
                    ):
                        record["vs_trt_fp32"] = agreement(
                            visits(out / f"{size}-trt-fp32/visits.tsv"), observed
                        )
                    record["status"] = "measured"
                write(out / "results.json", summary)
                print(arm, record["status"], flush=True)
    failed = [
        arm for arm, record in summary["arms"].items() if record["status"] == "failed"
    ]
    if failed:
        raise RuntimeError(f"unexpected errors (see per-arm diagnostics): {failed}")


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", required=True, type=Path)
    args = p.parse_args()
    # Keep retries disjoint. Only observations/logs are durable, never temporary engines.
    work = args.work.resolve()
    out = work / "perf-inference" / f"run-{time.time_ns()}"
    out.mkdir(parents=True)
    summary = dict(
        status="running",
        arms={},
        panel="512 distinct generation-4 setup groups; first 256 searched",
        search="fresh noise-free PUCT-128, leaf 1, 64 parallel roots; seed 7000 + row index",
    )

    def stop(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    write(out / "results.json", summary)
    try:
        with tempfile.TemporaryDirectory(prefix="eat-inference-") as tmp:
            # Reserve a minute within the 40-minute contract for teardown/publication.
            run(work, Path(tmp), out, summary, start + 39 * 60)
        summary["status"] = "finished"
    except BaseException as exc:
        summary.update(status="failed", error=str(exc))
        raise
    finally:
        summary["wall_seconds"] = time.monotonic() - start
        write(out / "results.json", summary)


if __name__ == "__main__":
    main()
