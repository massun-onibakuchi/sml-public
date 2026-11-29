"""Private subprocesses of unit.py. Provider and TF32 selection precede library loading."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys


SIZES = ("RX", "SW", "XL")


def sample_panel(work, dest):
    """One uniformly drawn unresolved MAIN decision per setup group, not per ply.

    Feature stores cannot reconstruct a search position. Project the original actor
    observations from the listed generation-4 chunks; don't rebuild a feature store.
    """
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    gen = work / "eat-av/lineage-1/generation4"
    rng = np.random.default_rng(20261127)
    selected, seen = [], set()
    count = 0
    for part in sorted(gen.glob("chunk-*/decisions/*.parquet")):
        file = pq.ParquetFile(part)
        info = file.read(
            columns=["group_id", "candidate_count", "root_resolved", "decision_phase"]
        )
        ok = (
            (np.asarray(info["decision_phase"]) == 0)
            & ~np.asarray(info["root_resolved"])
            & (np.asarray(info["candidate_count"]) > 1)
        )
        groups = np.asarray(info["group_id"])
        chunk = part.parents[1].name
        indices = []
        for i in rng.permutation(np.flatnonzero(ok)):
            identity = (chunk, int(groups[i]))
            if identity not in seen:
                seen.add(identity)
                indices.append(int(i))
                if count + len(indices) == 512:
                    break
        if indices:
            cols = [
                "observation",
                "decision_phase",
                "group_id",
                "orientation",
                "decision_ordinal",
            ]
            table = file.read(columns=cols).take(indices)
            selected.append(
                table.append_column(
                    "source_part", pa.array([str(part.relative_to(gen))] * len(indices))
                )
            )
            count += len(indices)
        if count == 512:
            break
    if count != 512:
        raise ValueError(
            f"{gen}: need 512 setups with unresolved MAIN decisions, found {count}"
        )
    panel = pa.concat_tables(selected).take(rng.permutation(count))
    with pa.ipc.new_file(
        str(dest), panel.schema, options=pa.ipc.IpcWriteOptions(compression="zstd")
    ) as file:
        file.write_table(panel)


def prepare(work, scratch, out):
    import cmake
    import splendor_game
    import torch
    import onnxruntime as ort
    from splendor_ai.artifacts.identity import sha256_file
    from splendor_ai.eat.model import (
        EAT_CHECKPOINT_CONTRACT,
        build_eat_model,
        load_eat_checkpoint,
        save_eat_checkpoint,
    )
    from splendor_ai.eat.onnx_export import publish_onnx_actor

    torch.set_num_threads(1)
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    if "L4" not in gpu.split(",")[0].split():
        raise RuntimeError(f"expected L4, got {gpu}")
    (out / "host.json").write_text(
        json.dumps(
            dict(
                gpu=gpu,
                ort=ort.__version__,
                torch=torch.__version__,
                providers=ort.get_available_providers(),
                cpu_threads=os.cpu_count(),
            ),
            indent=2,
        )
        + "\n"
    )
    sample_panel(work, out / "panel.arrow")
    build = scratch / "build"
    cm = str(Path(cmake.CMAKE_BIN_DIR) / "cmake")
    subprocess.run(
        [
            cm,
            "-S",
            str(Path(__file__).resolve().parent),
            "-B",
            str(build),
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_PREFIX_PATH={splendor_game.NATIVE_PREFIX}",
        ],
        check=True,
    )
    subprocess.run(
        [
            cm,
            "--build",
            str(build),
            "--target",
            "panel_strict",
            "panel_reduced",
            "--parallel",
            os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", "6"),
        ],
        check=True,
    )
    ckpt = work / "inputs/ckpt"
    models = {}
    for size in SIZES:
        if size == "XL":
            config = dict(
                models["RX"]["config"],
                width=512,
                attention_heads=16,
                feed_forward_width=2048,
            )
            model = build_eat_model(config, parameter_seed=1)
            path = save_eat_checkpoint(scratch / "XL-s1.pt", model)
        else:
            path = ckpt / f"{size}-s1.pt"
            model = load_eat_checkpoint(path)
        config = model.config
        if (
            (config["width"], config["state_layers"])
            != {"RX": (256, 6), "SW": (128, 3), "XL": (512, 6)}[size]
            or config["value_readout"]["kind"] != "candidate_pool"
            or "policy_law" in config
        ):
            raise ValueError(f"{path}: unexpected model configuration: {config}")
        source = {"kind": EAT_CHECKPOINT_CONTRACT, "payload_sha256": sha256_file(path)}
        graphs = {}
        for layout in ("packed", "dense"):
            dest = scratch / f"{size}-{layout}"
            publish_onnx_actor(model, source, dest, row_layout=layout)
            graphs[layout] = sha256_file(dest / "model.onnx")
        models[size] = dict(
            config=config, checkpoint=source["payload_sha256"], graphs=graphs
        )
    (out / "models.json").write_text(json.dumps(models, indent=2) + "\n")


def arm(scratch, out, size, mode):
    import onnxruntime as ort
    import pyarrow as pa

    trt = mode.startswith("trt-")
    reduced = mode in ("cuda-tf32", "trt-fp16")
    graph = scratch / f"{size}-{'dense' if trt else 'packed'}" / "model.onnx"
    run = out / f"{size}-{mode}"
    if not graph.is_file():
        raise FileNotFoundError(graph)
    if trt and "TensorrtExecutionProvider" not in ort.get_available_providers():
        print("TensorRT EP not advertised", file=sys.stderr)
        return 42
    if os.environ["SML_ONNX_PROVIDER"] != "cpu":
        ort.preload_dlls()
    if trt:
        try:
            import tensorrt  # noqa: F401 -- preload NVIDIA wheel libraries
        except ImportError as error:
            print(
                f"No Python TensorRT bindings: {error}; trying native EP",
                file=sys.stderr,
            )
    capi = Path(ort.__file__).parent / "capi"
    (runtime,) = [
        *capi.glob("libonnxruntime.so*"),
        *capi.glob("libonnxruntime.*.dylib"),
    ]
    (library,) = (scratch / "build").glob(
        f"libpanel_{'reduced' if reduced else 'strict'}.*"
    )
    invoke = ctypes.CDLL(str(library)).eat_precision_panel
    invoke.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
    ]
    invoke.restype = ctypes.c_int
    panel = pa.ipc.open_file(str(out / "panel.arrow")).read_all()
    capsule = panel.to_reader().__arrow_c_stream__()
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_pointer.restype = ctypes.c_void_p
    return invoke(
        get_pointer(capsule, b"arrow_array_stream"),
        os.fsencode(graph),
        os.fsencode(runtime),
        os.fsencode(run),
    )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(*map(Path, sys.argv[2:]))
    else:
        raise SystemExit(arm(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:]))
