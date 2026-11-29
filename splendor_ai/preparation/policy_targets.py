"""The policy target preparation trains on: a row's stored target, its noise-cleaned visits,
or those visits softened toward uniform up to a frozen reference's entropy.

A self-play row keeps its PUCT root's aggregate visits `n_raw`, the visits root Dirichlet
noise flipped `n_noise`, and the target the search reported (`n_raw / sum(n_raw)` on an
unresolved root). A training preparation names one contract
([prepared rows](../../docs/specs/model-training.md#prepared-rows-and-objective)):

- `sml-candidate-policy-target-v1` trains on the stored target;
- `sml-noise-cleaned-policy-target-v1` trains a row with noise-attributed visits on its
  [effective counts](../../docs/specs/search.md#puct), normalized, and every other row on its
  stored target. Only self-play rows carry the statistics, so it admits only self-play sources.
- `sml-reference-softened-policy-target-v1` (an object naming a frozen reference checkpoint and
  an entropy ratio) trains every unresolved full-search MAIN row with at least two candidates
  on its effective counts `C`, mixed with the uniform law over its candidates by the smallest
  `η` that lifts the entropy to `ratio · H(reference(·|o))`; a row already that broad keeps
  `C`. Every other row keeps its stored target. The mixture never reorders candidates.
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
# Visit-statistic contracts: they read self-play search counts, so admit only self-play sources.
SELF_PLAY_POLICY_TARGET_CONTRACTS = (
    NOISE_CLEANED_POLICY_TARGET_CONTRACT,
    REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
)


def policy_target_contract(target: str | Mapping[str, Any]) -> str:
    """The contract name of a preparation's policy target: a name, or a parameterized object."""
    return target if isinstance(target, str) else target["contract"]


def _u64(values: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.uint64)


def clean_support_fallback(
    root_visit_total: np.ndarray, noise_visit_total: np.ndarray
) -> np.ndarray:
    """Rows whose clean visits fall below `max(1, ceil(N/8))`, so effective counts are raw."""
    return _clean_support_fallback(_u64(root_visit_total), _u64(noise_visit_total))


def noise_cleaned_targets(
    stored: np.ndarray,
    offsets: np.ndarray,
    visit_counts: np.ndarray,
    noise_visit_counts: np.ndarray,
) -> np.ndarray:
    """Candidate-aligned float32 targets under `sml-noise-cleaned-policy-target-v1`.

    `stored`, `visit_counts` and `noise_visit_counts` are flat over candidates; row `i`
    spans `offsets[i]:offsets[i + 1]` (`offsets[0] == 0`) and has at least one candidate.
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
    """Candidate-aligned float32 targets under `sml-reference-softened-policy-target-v1`, and
    each row's uniform mixing weight `η` (NaN where the row keeps its stored target).

    Flat arrays are as in `noise_cleaned_targets`; `eligible` marks the softened rows and
    `reference_entropy` (nats, read only where eligible) the reference's entropy on each
    row's own actor view. Everything from the integer counts to the final cast is float64;
    `η` bisects for 50 iterations and must reach the floor within 1e-6 nats.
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
