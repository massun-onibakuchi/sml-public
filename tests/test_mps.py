import argparse

import pytest
import torch

from splendor_ai.cli import _runtime
from splendor_ai.training.checkpoint import _validate_runtime_evidence
from splendor_ai.training.runtime import (
    lightning_accelerator,
    lightning_precision,
    runtime_evidence,
    validate_execution,
)


def test_mps_runtime_selection_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = argparse.ArgumentParser()
    _runtime(parser)
    assert parser.parse_args(["--device-type", "mps"]).device_type == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="MPS execution.*unavailable"):
        validate_execution("mps", 0)

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    validate_execution("mps", 0)
    assert lightning_accelerator("mps") == "mps"

    evidence = runtime_evidence("mps", 0)
    _validate_runtime_evidence(evidence)
    assert evidence["device_type"] == "mps"


@pytest.mark.parametrize("precision", ["float16-mixed", "bfloat16-mixed"])
def test_mps_requires_float32_precision(precision: str) -> None:
    resolved = {"optimization": {"precision": "float32"}}
    assert lightning_precision(resolved, "mps") == "32-true"

    resolved["optimization"]["precision"] = precision
    with pytest.raises(ValueError, match="optimization.precision=float32"):
        lightning_precision(resolved, "mps")
