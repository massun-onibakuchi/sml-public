"""Stable start-provenance group assignment for prepared PV rows."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from splendor_ai.artifacts.scalars import closed, json_uint, sha256_digest, uint
from splendor_ai.artifacts.identity import canonical_json_bytes

GROUP_SPLIT_CONTRACT = "sml-group-split-v2"
SPLIT_NAMES = ("train", "validation", "test")
_REQUIRED_FIELDS = {
    "contract",
    "seed",
    "train_weight",
    "validation_weight",
    "test_weight",
}
_ALL_FIELDS = _REQUIRED_FIELDS | {"routes"}


def _resolve_route(route: Any) -> tuple[str, str]:
    closed(route, {"payload_sha256", "split"}, "sml-group-split-v2 route")
    digest = sha256_digest(route["payload_sha256"], "route payload_sha256")
    split_name = route["split"]
    if split_name not in SPLIT_NAMES:
        raise ValueError("route split must be train, validation, or test")
    return digest, split_name


def resolve_split(raw: Mapping[str, Any]) -> dict[str, Any]:
    if (
        not isinstance(raw, Mapping)
        or not _REQUIRED_FIELDS <= set(raw)
        or not set(raw) <= _ALL_FIELDS
    ):
        raise ValueError("split fields do not match sml-group-split-v2")
    if raw["contract"] != GROUP_SPLIT_CONTRACT:
        raise ValueError("unsupported group split contract")
    seed = json_uint(raw["seed"], 64, "split.seed")
    weights = [
        uint(raw["train_weight"], 32, "train_weight"),
        uint(raw["validation_weight"], 32, "validation_weight"),
        uint(raw["test_weight"], 32, "test_weight"),
    ]
    raw_routes = raw.get("routes", [])
    if not isinstance(raw_routes, list):
        raise ValueError("routes must be a list")  # noqa: TRY004
    routes = [_resolve_route(route) for route in raw_routes]
    digests = [digest for digest, _ in routes]
    if len(set(digests)) != len(digests):
        raise ValueError("routes contain a duplicate payload_sha256")
    routes.sort(key=lambda pair: pair[0])
    return {
        "contract": GROUP_SPLIT_CONTRACT,
        "seed": str(seed),
        "train_weight": weights[0],
        "validation_weight": weights[1],
        "test_weight": weights[2],
        "routes": [
            {"payload_sha256": digest, "split": split_name}
            for digest, split_name in routes
        ],
    }


def assign_groups(
    split: Mapping[str, Any],
    payload_sha256: str | None,
    start_source: Mapping[str, Any],
    start_coordinates: Sequence[int] | np.ndarray,
) -> np.ndarray:
    """One uint8 split code per coordinate, preserving input order and multiplicity."""
    coordinates = np.asarray(start_coordinates, dtype=np.uint64)
    if coordinates.size == 0:
        return np.empty(coordinates.shape, dtype=np.uint8)
    routes = split["routes"]
    if payload_sha256 is None:
        if routes:
            raise ValueError(
                "payload_sha256 is required to assign a group when routes are configured"
            )
    else:
        for route in routes:
            if route["payload_sha256"] == payload_sha256:
                return np.full(coordinates.shape, SPLIT_NAMES.index(route["split"]), dtype=np.uint8)
    weight_sum = (
        split["train_weight"] + split["validation_weight"] + split["test_weight"]
    )
    if weight_sum == 0:
        raise ValueError("split weights sum to zero")
    address = {
        "contract": GROUP_SPLIT_CONTRACT,
        "seed": split["seed"],
        "start_source": start_source,
        "start_coordinate": "",
    }
    # Only the decimal coordinate changes. Canonicalize the complete address once;
    # the quoted uint64 decimal needs no JSON escaping.
    prefix, suffix = canonical_json_bytes(address).split(b'"start_coordinate":""', 1)
    base = hashlib.sha256(prefix + b'"start_coordinate":"')
    suffix = b'"' + suffix
    unique, inverse = np.unique(coordinates, return_inverse=True)
    codes = np.empty(len(unique), dtype=np.uint8)
    train_end = split["train_weight"]
    validation_end = train_end + split["validation_weight"]
    for index, coordinate in enumerate(unique.tolist()):
        digest = base.copy()
        digest.update(str(coordinate).encode("ascii"))
        digest.update(suffix)
        remainder = int.from_bytes(digest.digest(), "big") % weight_sum
        codes[index] = 0 if remainder < train_end else 1 if remainder < validation_end else 2
    return codes[inverse].reshape(coordinates.shape)


__all__ = ["GROUP_SPLIT_CONTRACT", "SPLIT_NAMES", "assign_groups", "resolve_split"]
