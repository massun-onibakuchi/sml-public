"""Native worker counts and inference device."""

from __future__ import annotations

import os
from pathlib import Path


def _usable_cores() -> int:
    """SMT siblings counted once; falls back to allowed CPUs, then cpu_count."""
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


# One single-threaded ONNX Run() per worker; 8 callers beat 16 on an 8-core EPYC.
DEFAULT_PARALLEL_WORKERS = min(_usable_cores(), 32)


def native_inference_uses_gpu() -> bool:
    from splendor_ai.bindings.onnx_runtime import execution_info

    return execution_info()["resolved_provider"] != "CPUExecutionProvider"


def default_parallel_workers(gpu: bool) -> int:
    """On GPU, four workers won the A100 benchmark."""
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
