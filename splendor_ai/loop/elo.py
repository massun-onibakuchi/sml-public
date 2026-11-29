"""Chained Elo ladder over one loop's durable paired arena evidence.

Contract: docs/specs/self-play-loop.md#elo-strength-tracking.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from splendor_ai.loop.records import GenerationRecord, MonitorRecord

# Bradley-Terry log-odds in Elo points.
_ELO_PER_LOGIT = 400.0 / math.log(10.0)


@dataclass(frozen=True)
class PairedResult:
    """Mean pair score of `player` against an already rated `opponent` (actor digests)."""

    player: str
    opponent: str
    pair_count: int
    sample_mean: float
    standard_error: float


@dataclass(frozen=True)
class EloRating:
    rating: float
    # Delta-method standard error accumulated along the chain; NaN once censored.
    standard_error: float
    # An all-win or all-loss arena on the chain contributed a bound, not an estimate.
    censored: bool


def chain_elo(root: str, results: Sequence[PairedResult]) -> dict[str, EloRating]:
    """Rate every player by chaining arena log-odds from `root` at 0 Elo.

    Results must form a tree in order: each opponent is the root or an earlier player,
    and no player is rated twice. On a tree this equals the Bradley-Terry maximum
    likelihood fit, so independent arenas add their variances along the path.
    """
    ratings = {root: EloRating(0.0, 0.0, False)}
    for result in results:
        base = ratings.get(result.opponent)
        if base is None:
            raise ValueError(f"Elo opponent {result.opponent} is not rated before its player")
        if result.player in ratings:
            raise ValueError(f"Elo player {result.player} is rated twice")
        mean = result.sample_mean
        if mean in (0.0, 1.0):
            # Unbounded log-odds: substitute the half-pair continuity bound (n - 1/2)/n.
            bound = 400.0 * math.log10(2 * result.pair_count - 1)
            edge, edge_se = (bound if mean == 1.0 else -bound), math.nan
        else:
            edge = _ELO_PER_LOGIT * math.log(mean / (1.0 - mean))
            edge_se = _ELO_PER_LOGIT * result.standard_error / (mean * (1.0 - mean))
        ratings[result.player] = EloRating(
            base.rating + edge,
            math.hypot(base.standard_error, edge_se),
            base.censored or math.isnan(edge_se),
        )
    return ratings


def _digest(model: Mapping[str, Any]) -> str:
    return str(model["actor"]["payload_sha256"])


def _result(
    player: Mapping[str, Any],
    opponent: Mapping[str, Any],
    arena: Mapping[str, Any],
    statistics: Mapping[str, Any],
) -> PairedResult:
    return PairedResult(
        _digest(player),
        _digest(opponent),
        int(arena["pair_count"]),
        float(statistics["sample_mean"]),
        float(statistics["standard_error"]),
    )


def _scalars(name: str, rating: EloRating) -> dict[str, float]:
    values = {f"elo/{name}": rating.rating}
    if not math.isnan(rating.standard_error):
        values[f"elo/{name}_se"] = rating.standard_error
    return values


def generation_elo_scalars(
    root: str, records: Sequence[GenerationRecord]
) -> dict[int, dict[str, float]]:
    """Gated generations' challenger and post-decision incumbent ratings, by generation."""
    gated = [record.manifest for record in records if record.manifest["arena"] is not None]
    ratings = chain_elo(
        root,
        [
            _result(item["challenger"], item["incumbent"], item["arena"], item["gate"])
            for item in gated
        ],
    )
    scalars: dict[int, dict[str, float]] = {}
    for item in gated:
        challenger = ratings[_digest(item["challenger"])]
        scalars[int(item["loop"]["generation_index"])] = {
            **_scalars("challenger", challenger),
            **_scalars("incumbent", ratings[_digest(item["resulting_incumbent"])]),
            "elo/censored": float(challenger.censored),
        }
    return scalars


def monitor_elo_scalars(
    root: str, records: Sequence[MonitorRecord]
) -> dict[int, dict[str, float]]:
    """Evaluated actors' and post-verdict references' ratings, by generation."""
    ratings = chain_elo(
        root,
        [
            _result(
                record.manifest["actor"],
                record.manifest["reference"],
                record.manifest["arena"],
                record.manifest["statistics"],
            )
            for record in records
        ],
    )
    scalars: dict[int, dict[str, float]] = {}
    for record in records:
        manifest = record.manifest
        actor = ratings[_digest(manifest["actor"])]
        reference = (
            actor
            if manifest["verdict"] == "improved"
            else ratings[_digest(manifest["reference"])]
        )
        scalars[record.generation] = {
            **_scalars("actor", actor),
            **_scalars("reference", reference),
            "elo/censored": float(actor.censored),
        }
    return scalars


__all__ = [
    "EloRating",
    "PairedResult",
    "chain_elo",
    "generation_elo_scalars",
    "monitor_elo_scalars",
]
