"""Native execution resources: worker counts and the inference device of native drivers."""

from __future__ import annotations

import os
from pathlib import Path


def _usable_cores() -> int:
    """Cores this process may run on, counting simultaneous-multithreading siblings once.

    Falls back to the allowed logical CPUs when topology is unreadable, and to the host
    CPU count only where the affinity mask itself is unavailable.
    """
    try:
        allowed = os.sched_getaffinity(0)
    except (AttributeError, OSError):
        return os.cpu_count() or 2
    siblings = set()
    for cpu in allowed:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            siblings.add(topology.read_text().strip())
        except OSError:
            return len(allowed)
    return len(siblings)


# Native self-play and arena run one single-threaded ONNX Run() per worker. On an
# 8-core/16-thread EPYC 9B14, 16 callers gave 5,400 rows/s against 7,600 for 8, whether
# or not they shared a session. Prefer physical cores when topology is available; otherwise
# use the available CPU count. The clamp bounds workers on many-core hosts.
DEFAULT_PARALLEL_WORKERS = min(_usable_cores(), 32)


def native_inference_uses_gpu() -> bool:
    """Whether the native provider resolver selected CUDA or TensorRT."""
    from splendor_ai.bindings.onnx_runtime import execution_info

    return execution_info()["resolved_provider"] != "CPUExecutionProvider"


def default_parallel_workers(gpu: bool) -> int:
    """Native self-play and arena workers: `gpu` when some actor they play runs on a GPU
    provider.

    Prefer physical cores on CPU when topology is available. On a GPU provider each worker
    owns its sessions, and four workers won the A100 CUDA self-play collection benchmark
    (more ran smaller batches and regressed).
    """
    if gpu:
        return min(DEFAULT_PARALLEL_WORKERS, 4)
    return DEFAULT_PARALLEL_WORKERS


def execution_settings(concurrent_games: int, parallel_workers: int) -> None:
    for name, value in (
        ("concurrent_games", concurrent_games),
        ("parallel_workers", parallel_workers),
    ):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"{name} must be an integer")
        if not 0 < value <= 0xFFFF:
            raise ValueError(f"{name} must be a positive uint16")


__all__ = [
    "DEFAULT_PARALLEL_WORKERS",
    "default_parallel_workers",
    "execution_settings",
    "native_inference_uses_gpu",
]
