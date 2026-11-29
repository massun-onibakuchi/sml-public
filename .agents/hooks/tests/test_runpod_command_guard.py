"""Launch decisions for literal Runpod CLI invocations; no provider calls."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "runpod-command-guard.py"
SPEC = importlib.util.spec_from_file_location("runpod_command_guard", HOOK)
assert SPEC is not None and SPEC.loader is not None
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)

APPROVED = '--gpu-id="NVIDIA RTX 2000 Ada Generation"'


@pytest.mark.parametrize(
    "command",
    [
        'runpodctl pod create --name "$POD_NAME" --gpu-id "NVIDIA RTX 2000 Ada Generation" --image runpod/base',
        f"runpodctl pods create {APPROVED} --gpu-count=1 --cloud-type=SECURE --image runpod/base",
        "runpodctl pod create --help",
        'runpodctl pod delete "$OWN_POD_ID" && runpodctl pod list --all',
        'runpodctl ssh info "$OWN_POD_ID"',
        'printf "%s\\n" "runpodctl pod create --gpu-id H100"',
    ],
)
def test_approved_launch_and_routine_lifecycle_stay_available(command: str) -> None:
    assert guard.block_reason(command) is None


@pytest.mark.parametrize(
    "command",
    [
        'runpodctl pod create --gpu-id "NVIDIA H100 80GB HBM3"',
        'if env_cmd; then runpodctl --output json pods -o json create --gpu-id "$GPU_ID"; fi',
        'env PROFILE=sml /opt/bin/runpodctl pod create --image runpod/base',
        f"ID=$(runpodctl pod create {APPROVED} --gpu-id H100)",
        f"runpodctl pod create {APPROVED} --gpu-count 2",
        f"runpodctl pod create {APPROVED} --template-id custom-template",
        "runpodctl --output=json create pods --gpuType H100",
        "runpodctl pod start existing-pod",
        "runpodctl pod restart existing-pod",
    ],
)
def test_costly_or_unverifiable_launches_suggest_a_cheaper_alternative(command: str) -> None:
    reason = guard.block_reason(command)
    assert reason is not None
    assert "NVIDIA RTX 2000 Ada Generation" in reason
    assert "Colab or Kaggle" in reason
