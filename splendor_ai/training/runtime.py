"""Execution device resolution, Lightning precision, and live runtime evidence."""

from __future__ import annotations

import os
import platform
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from typing import Any

import lightning as L
import torch

_MISSING_ENV = object()
_AUTOCAST_DTYPES = {"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16}


def validate_execution(device_type: str, data_workers: int) -> None:
    if device_type not in {"cpu", "cuda", "mps"}:
        raise ValueError("device_type must be cpu, cuda, or mps")
    if device_type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA training was requested but CUDA is unavailable")
    if device_type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS execution was requested but MPS is unavailable")
    if (
        isinstance(data_workers, bool)
        or not isinstance(data_workers, int)
        or not 0 <= data_workers < 1 << 16
    ):
        raise ValueError("data_workers must be a uint16")


def lightning_accelerator(device_type: str) -> str:
    return "gpu" if device_type == "cuda" else device_type


def lightning_precision(resolved_run: Mapping[str, Any], device_type: str) -> str:
    precision = resolved_run["optimization"]["precision"]
    if device_type == "mps" and precision != "float32":
        raise ValueError("MPS execution requires optimization.precision=float32")
    return {
        "float32": "32-true",
        "float16-mixed": "16-mixed",
        "bfloat16-mixed": "bf16-mixed",
    }[precision]


@contextmanager
def deterministic_evaluation(device_type: str):
    """Temporarily apply the flags used by ``Trainer(deterministic=True)``."""
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_benchmark = torch.backends.cudnn.benchmark
    previous_cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG", _MISSING_ENV)
    if device_type == "cuda":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(
            previous_deterministic, warn_only=previous_warn_only
        )
        torch.backends.cudnn.benchmark = previous_benchmark
        if previous_cublas is _MISSING_ENV:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = previous_cublas


def evaluation_autocast(resolved_run: Mapping[str, Any], device_type: str):
    """The forward context a Trainer at the run's precision would apply.

    An evaluation path that skips it reports a checkpoint's metrics from a
    different numeric execution than the run declares, so its aggregate and
    per-row readouts of the same weights disagree.
    """
    dtype = _AUTOCAST_DTYPES.get(lightning_precision(resolved_run, device_type))
    if dtype is None or device_type not in {"cpu", "cuda"}:
        return nullcontext()
    if device_type == "cpu":
        # Lightning transparently converts CPU fp16-mixed to bf16-mixed because
        # CPU AMP has no fp16 support.
        dtype = torch.bfloat16
    return torch.autocast(device_type=device_type, dtype=dtype, cache_enabled=False)


def runtime_evidence(device_type: str, data_workers: int) -> dict[str, Any]:
    if device_type == "cuda":
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = platform.processor() or platform.machine() or device_type
    intraop = torch.get_num_threads()
    interop = torch.get_num_interop_threads()
    if any(value < 0 or value >= 1 << 16 for value in (data_workers, intraop, interop)):
        raise ValueError("runtime worker/thread evidence exceeds uint16")
    cudnn = torch.backends.cudnn.version()
    return {
        "device_type": device_type,
        "device_name": device_name,
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "lightning_version": L.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": None if cudnn is None else str(cudnn),
        "data_workers": data_workers,
        "intraop_threads": intraop,
        "interop_threads": interop,
    }


__all__ = [
    "deterministic_evaluation",
    "evaluation_autocast",
    "lightning_accelerator",
    "lightning_precision",
    "runtime_evidence",
    "validate_execution",
]
