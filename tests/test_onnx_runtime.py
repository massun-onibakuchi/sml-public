import json
import os
import subprocess
import sys

import pytest


def _provider_process(provider: str):
    return subprocess.run(
        [sys.executable, "-c", (
            "import json; "
            "from splendor_ai.bindings.onnx_runtime import execution_info; "
            "from splendor_ai.bindings.execution import native_inference_uses_gpu; "
            "info = execution_info(); "
            "print(json.dumps({'provider': info['resolved_provider'], "
            "'gpu_scheduling': native_inference_uses_gpu()}))"
        )],
        env={**os.environ, "SML_ONNX_PROVIDER": provider, "NVIDIA_TF32_OVERRIDE": "0"},
        capture_output=True,
        text=True,
        check=False,
    )


def test_explicit_cpu_uses_cpu_execution_and_scheduling():
    result = _provider_process("cpu")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "provider": "CPUExecutionProvider", "gpu_scheduling": False
    }


def test_unknown_provider_is_rejected_instead_of_auto_selection():
    result = _provider_process("unknown-provider")
    assert result.returncode != 0
    assert "ValueError" in result.stderr


@pytest.mark.parametrize("provider,ep", [
    ("cuda", "CUDAExecutionProvider"),
    ("cuda-fp16", "CUDAExecutionProvider"),
    ("tensorrt", "TensorrtExecutionProvider"),
])
def test_unavailable_explicit_provider_does_not_fall_back(provider, ep):
    import onnxruntime as ort

    if ep in ort.get_available_providers():
        pytest.skip("this runtime advertises the requested provider")
    result = _provider_process(provider)
    assert result.returncode != 0
    assert "RuntimeError" in result.stderr
