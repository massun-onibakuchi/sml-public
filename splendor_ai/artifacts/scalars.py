"""Scalar field decoders shared by every artifact, request, and manifest contract.

Every decoder reports a type violation as ``ValueError`` rather than ``TypeError``:
these fields arrive from stored JSON, where a wrong type is a contract violation
and not a caller bug.

``uint`` accepts only a JSON number, ``decimal_uint`` only the canonical decimal
string encoding of one, and ``json_uint`` either. A call site picks the entry
point matching the encoding its own contract declares.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection, Mapping
from typing import Any

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def closed(value: Any, fields: set[str], name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise ValueError(f"{name} fields do not match its contract")
    return value


def sha256_digest(value: Any, name: str) -> str:
    """Return one lowercase hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ValueError(f"{name} must be a sha256 digest")
    return value


def artifact_ref(value: Any, kinds: str | Collection[str], name: str) -> dict[str, str]:
    """Return one closed `{kind, payload_sha256}` reference of an accepted kind."""
    closed(value, {"kind", "payload_sha256"}, name)
    accepted = (kinds,) if isinstance(kinds, str) else kinds
    if value["kind"] not in accepted:
        raise ValueError(f"{name} kind is unsupported")
    return {
        "kind": value["kind"],
        "payload_sha256": sha256_digest(value["payload_sha256"], f"{name} payload_sha256"),
    }


def uint(value: Any, bits: int, name: str, *, positive: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a uint{bits}")
    if value < (1 if positive else 0) or value >= 1 << bits:
        raise ValueError(f"{name} is outside uint{bits}{' > 0' if positive else ''}")
    return value


def decimal_uint(value: Any, bits: int, name: str, *, positive: bool = False) -> int:
    if (
        not isinstance(value, str)
        or not value.isascii()
        or not value.isdecimal()
        or (value != "0" and value.startswith("0"))
    ):
        raise ValueError(f"{name} must be a canonical uint{bits} decimal string")
    return uint(int(value), bits, name, positive=positive)


def json_uint(value: Any, bits: int, name: str, *, positive: bool = False) -> int:
    if isinstance(value, str):
        if (
            not value.isascii()
            or not value.isdecimal()
            or (value != "0" and value.startswith("0"))
        ):
            raise ValueError(f"{name} must be a canonical uint{bits}")
        value = int(value)
    return uint(value, bits, name, positive=positive)


def positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def finite(
    value: Any, name: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite float64")
    try:
        result = float(value)
    except OverflowError:  # an integer beyond float64
        result = math.inf
    if not math.isfinite(result) or (positive and result <= 0) or (nonnegative and result < 0):
        bound = " and positive" if positive else " and nonnegative" if nonnegative else ""
        raise ValueError(f"{name} must be finite{bound}")
    return result


__all__ = [
    "artifact_ref",
    "closed",
    "decimal_uint",
    "finite",
    "json_uint",
    "positive_int",
    "sha256_digest",
    "uint",
]
