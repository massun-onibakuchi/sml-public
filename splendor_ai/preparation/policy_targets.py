"""Training policy targets (docs/specs/model-training.md#prepared-rows-and-objective).

- `sml-candidate-policy-target-v1`: the stored target.
- `sml-noise-cleaned-policy-target-v1`: normalized effective counts (docs/specs/search.md#puct)
  where noise visits exist, else stored.
- `sml-reference-softened-policy-target-v1` (reference checkpoint, ratio): unresolved
  full-search MAIN rows with >= 2 candidates mix effective counts `C` with uniform by the least
  `η` reaching entropy `ratio · H(reference)`; broader rows keep `C`, others stored.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from splendor_ai.bindings._cppsml import (
    _clean_support_fallback,
    _noise_cleaned_policy_targets,
    _reference_softened_policy_targets,
)
from splendor_ai.sources.envelope import POLICY_TARGET_CONTRACT

NOISE_CLEANED_POLICY_TARGET_CONTRACT = "sml-noise-cleaned-policy-target-v1"
REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT = "sml-reference-softened-policy-target-v1"
TRAINING_POLICY_TARGET_CONTRACTS = (
    POLICY_TARGET_CONTRACT,
    NOISE_CLEANED_POLICY_TARGET_CONTRACT,
    REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
)
# Visit-count contracts: self-play sources only.
SELF_PLAY_POLICY_TARGET_CONTRACTS = (
    NOISE_CLEANED_POLICY_TARGET_CONTRACT,
    REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
)


def policy_target_contract(target: str | Mapping[str, Any]) -> str:
    return target if isinstance(target, str) else target["contract"]


def _u64(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.uint64)


def clean_support_fallback(
    root_visit_total: np.ndarray, noise_visit_total: np.ndarray
) -> np.ndarray:
    """Clean visits below `max(1, ceil(N/8))`: effective counts are raw."""
    return _clean_support_fallback(_u64(root_visit_total), _u64(noise_visit_total))


def noise_cleaned_targets(
    stored: np.ndarray,
    offsets: np.ndarray,
    visit_counts: np.ndarray,
    noise_visit_counts: np.ndarray,
) -> np.ndarray:
    """Flat over candidates; row `i` spans `offsets[i]:offsets[i + 1]` (`offsets[0] == 0`),
    nonempty.
    """
    return _noise_cleaned_policy_targets(
        np.ascontiguousarray(stored, dtype=np.float32),
        _u64(offsets),
        _u64(visit_counts),
        _u64(noise_visit_counts),
    )


def reference_softened_targets(
    stored: np.ndarray,
    offsets: np.ndarray,
    visit_counts: np.ndarray,
    noise_visit_counts: np.ndarray,
    eligible: np.ndarray,
    reference_entropy: np.ndarray,
    entropy_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Targets and per-row `η` (NaN: stored kept); `reference_entropy` in nats; float64 until the
    cast; 50-step bisection to 1e-6 nats.
    """
    return _reference_softened_policy_targets(
        np.ascontiguousarray(stored, dtype=np.float32),
        _u64(offsets),
        _u64(visit_counts),
        _u64(noise_visit_counts),
        np.ascontiguousarray(eligible, dtype=np.bool_).view(np.uint8),
        np.ascontiguousarray(reference_entropy, dtype=np.float64),
        float(entropy_ratio),
    )


__all__ = [
    "NOISE_CLEANED_POLICY_TARGET_CONTRACT",
    "REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT",
    "SELF_PLAY_POLICY_TARGET_CONTRACTS",
    "TRAINING_POLICY_TARGET_CONTRACTS",
    "clean_support_fallback",
    "noise_cleaned_targets",
    "policy_target_contract",
    "reference_softened_targets",
]
