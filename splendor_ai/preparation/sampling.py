"""Deterministic, nested row subsampling of a prepared cache (sml-cache-sampling-v1).

Each split may declare an independent ``group_quota`` and/or ``row_budget``. The
top-level seed is the default; a split may override it when a common holdout must
remain fixed while training sampling varies by replicate. Hash addresses never
include quota or budget, so nesting is preserved whenever the effective seed is
the same.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from splendor_ai.bindings._cppsml import _select_retained_rows
from splendor_ai.artifacts.scalars import json_uint
from splendor_ai.preparation.split import SPLIT_NAMES

_CONTRACT = "sml-cache-sampling-v1"
_FIELDS = {"contract", "seed", "train", "validation", "test"}
_QUOTA_FIELDS = {"group_quota", "row_budget"}
_QUOTA_FIELDS_WITH_SEED = _QUOTA_FIELDS | {"seed"}


def _optional_uint(value: Any, bits: int, name: str) -> int | None:
    if value is None:
        return None
    return json_uint(value, bits, name)


def _resolve_quota(raw: Any, name: str) -> dict[str, int | str | None] | None:
    if raw is None:
        return None
    fields = set(raw) if isinstance(raw, Mapping) else set()
    if fields not in (_QUOTA_FIELDS, _QUOTA_FIELDS_WITH_SEED):
        raise ValueError(f"{name} fields do not match sml-cache-sampling-v1")
    resolved: dict[str, int | str | None] = {
        "group_quota": _optional_uint(raw["group_quota"], 64, f"{name}.group_quota"),
        "row_budget": _optional_uint(raw["row_budget"], 64, f"{name}.row_budget"),
    }
    if "seed" in raw:
        resolved["seed"] = str(json_uint(raw["seed"], 64, f"{name}.seed"))
    return resolved


def resolve_sampling(raw: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, Mapping) or set(raw) != _FIELDS:
        raise ValueError("sampling fields do not match sml-cache-sampling-v1")
    if raw["contract"] != _CONTRACT:
        raise ValueError("unsupported cache sampling contract")
    seed = json_uint(raw["seed"], 64, "sampling.seed")
    return {
        "contract": _CONTRACT,
        "seed": str(seed),
        "train": _resolve_quota(raw["train"], "train"),
        "validation": _resolve_quota(raw["validation"], "validation"),
        "test": _resolve_quota(raw["test"], "test"),
    }


def select_retained_rows(
    sampling: Mapping[str, Any],
    split_name: str,
    start_coordinate: np.ndarray,
    orientation: np.ndarray,
    decision_ordinal: np.ndarray,
) -> np.ndarray:
    """Return the sml-cache-sampling-v1 retain mask for one split's admissible rows.

    ``sampling`` is the resolved output of :func:`resolve_sampling`.
    ``start_coordinate``/``orientation``/``decision_ordinal`` are the identity
    arrays of every row already routed to ``split_name`` (across every source,
    pooled), in matching row order.
    """
    if split_name not in SPLIT_NAMES:
        raise ValueError(f"unknown split: {split_name}")
    row_count = len(start_coordinate)
    if len(orientation) != row_count or len(decision_ordinal) != row_count:
        raise ValueError("sampling row identity arrays have mismatched lengths")
    entry = sampling[split_name]
    if entry is None:
        return np.ones(row_count, dtype=np.bool_)
    try:
        return _select_retained_rows(
            int(entry.get("seed", sampling["seed"])),
            entry["group_quota"],
            entry["row_budget"],
            np.ascontiguousarray(start_coordinate, dtype=np.uint64),
            np.ascontiguousarray(orientation, dtype=np.uint8),
            np.ascontiguousarray(decision_ordinal, dtype=np.uint32),
        )
    except ValueError as error:
        raise ValueError(f"{split_name} {error}") from error


__all__ = ["resolve_sampling", "select_retained_rows"]
