"""A frozen reference's policy entropy on prepared rows, for
`sml-reference-softened-policy-target-v1` ([policy targets](../preparation/policy_targets.py))."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from splendor_ai.eat.config import EAT_MODEL_CONTRACT, policy_law
from splendor_ai.eat.features import pack_decision_rows
from splendor_ai.artifacts.identity import locate
from splendor_ai.training.checkpoint import LearnerCheckpoint, WeightsCheckpoint, open_model_checkpoint
from splendor_ai.training.objective import masked_entropy, masked_log_softmax

_BATCH_ROWS = 1024


class ReferenceEntropy:
    """Per-row legal-policy entropy in nats (float64)."""

    def __init__(self, model: torch.nn.Module, reference: Mapping, device_type: str) -> None:
        self.reference = dict(reference)
        self._device = torch.device(device_type)
        self._model = model.to(self._device).eval()

    def __call__(self, columns: Mapping[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
        parts = []
        with torch.inference_mode():
            for start in range(0, len(rows), _BATCH_ROWS):
                inputs, _ = pack_decision_rows(columns, rows[start : start + _BATCH_ROWS])
                batch = {
                    name: torch.from_numpy(np.ascontiguousarray(value)).to(self._device)
                    for name, value in inputs.items()
                }
                logits, _ = self._model.forward_packed(**batch)
                masks = batch["action_masks"]
                logp = masked_log_softmax(logits.double(), masks)
                parts.append(masked_entropy(logp, masks).cpu().numpy())
        return np.concatenate(parts) if parts else np.empty(0)


def open_entropy_reference(
    reference: Mapping[str, str], locations: Mapping[str, str | Path],
) -> LearnerCheckpoint | WeightsCheckpoint:
    checkpoint = open_model_checkpoint(locate(reference, locations))
    if checkpoint.artifact_ref != reference:
        raise ValueError("softened target reference locator is incorrect")
    if checkpoint.model_config["contract"] != EAT_MODEL_CONTRACT:
        raise ValueError("a softened target requires an EAT reference checkpoint")
    if policy_law(checkpoint.model_config) != "leaf":
        raise ValueError("a softened supervised target reads a leaf-law reference only")
    return checkpoint


def policy_target_reference(
    policy_target: str | Mapping,
    locations: Mapping[str, str | Path],
    *,
    device_type: str,
) -> ReferenceEntropy | None:
    """None for a contract-name target."""
    if isinstance(policy_target, str):
        return None
    checkpoint = open_entropy_reference(policy_target["reference"], locations)
    return ReferenceEntropy(checkpoint.model(), checkpoint.artifact_ref, device_type)


__all__ = ["ReferenceEntropy", "open_entropy_reference", "policy_target_reference"]
