"""Offline contracts for the Vast.ai instance monitor hook."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / "vast-instance-monitor.py"
SPEC = importlib.util.spec_from_file_location("vast_instance_monitor", HOOK)
assert SPEC is not None and SPEC.loader is not None
monitor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(monitor)


@pytest.mark.parametrize(
    "command",
    [
        "vastai create instance 123 --image vastai/pytorch --disk 40 --ssh --direct",
        "~/.local/bin/vastai show instances --raw",
        "uvx vastai@1.12.0 destroy instance 42 -y",
        "uvx --from vastai==1.12.0 vastai search offers 'gpu_name=L4'",
        "uv tool run --python 3.12 vastai@1.12.0 show instances",
        "ID=$(uvx vastai@1.12.0 launch instance -g RTX_4090 -n 1 -i vastai/pytorch --raw)",
        "cd repo && ssh $(uvx vastai@1.12.0 ssh-url 42) nvidia-smi",
    ],
)
def test_vast_cli_invocations_arm(command: str) -> None:
    assert monitor.is_vast_activity(command)


@pytest.mark.parametrize(
    "command",
    [
        "echo vastai destroy instance 42",
        "rg vastai docs/remote-compute.md",
        "uvx ruff check .agents/hooks/vast-instance-monitor.py",
        "uvx --from vastai==1.12.0 python -c 'import vastai'",
        "ssh -p 40022 root@1.2.3.4 nvidia-smi",
    ],
)
def test_mentions_of_vast_do_not_arm(command: str) -> None:
    assert not monitor.is_vast_activity(command)
