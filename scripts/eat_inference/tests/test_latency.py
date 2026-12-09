import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latency import require_strict_cuda


@pytest.mark.parametrize("override,requested,resolved,tf32", [
    ("0", "cpu", "CUDAExecutionProvider", "0"),
    ("0", "cuda", "CPUExecutionProvider", None),
    ("0", "cuda", "CUDAExecutionProvider", "1"),
    ("1", "cuda", "CUDAExecutionProvider", "0"),
    ("0", "cuda-fp16", "CUDAExecutionProvider", "0"),
])
def test_latency_refuses_to_time_an_unmatched_provider(monkeypatch, override, requested, resolved, tf32):
    monkeypatch.setenv("SML_ONNX_PROVIDER", requested)
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", override)
    options = {} if tf32 is None else {"use_tf32": tf32}
    with pytest.raises(RuntimeError, match="strict FP32 CUDA"):
        require_strict_cuda({"resolved_provider": resolved, "provider_chain": [(resolved, options)]})


def test_latency_accepts_matched_strict_cuda(monkeypatch):
    monkeypatch.setenv("SML_ONNX_PROVIDER", "cuda")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
    require_strict_cuda({
        "resolved_provider": "CUDAExecutionProvider",
        "provider_chain": [("CUDAExecutionProvider", {"use_tf32": "0"})],
    })
