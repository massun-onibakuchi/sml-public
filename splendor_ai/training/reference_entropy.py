"""A frozen reference checkpoint's policy entropy on prepared decision rows.

A `sml-reference-softened-policy-target-v1` preparation lifts each eligible row's target
entropy to a share of what its frozen reference spends on the same actor view
([policy targets](../preparation/policy_targets.py)). The reference reads the rows exactly as
training does: the same extracted features, legal mask and candidate order.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from splendor_ai.eat.config import EAT_MODEL_CONTRACT, policy_law
from splendor_ai.eat.rows import pack_decision_rows
from splendor_ai.artifacts.identity import locate
from splendor_ai.training.checkpoint import LearnerCheckpoint, WeightsCheckpoint, open_model_checkpoint
from splendor_ai.training.objective import masked_entropy, masked_log_softmax

_BATCH_ROWS = 1024


class ReferenceEntropy:
    """Entropy in nats (float64) of the reference's legal policy, per requested row;
    `reference` is the evaluated checkpoint's artifact reference."""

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
    """Bind the frozen reference to a policy that can actually read the prepared EAT rows."""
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
    """The evaluator a resolved preparation policy target needs: None for a contract name,
    the located and verified reference checkpoint for a softened target."""
    if isinstance(policy_target, str):
        return None
    checkpoint = open_entropy_reference(policy_target["reference"], locations)
    return ReferenceEntropy(checkpoint.model(), checkpoint.artifact_ref, device_type)


__all__ = ["ReferenceEntropy", "open_entropy_reference", "policy_target_reference"]
