"""One matchup's native game columns and the paired evidence published from them.

Native arenas play each start in every seat rotation, player `p` at seat `(p + rotation)
% N`; with two players a start's rotations are the seat-swapped pair this evidence reads,
scored from player A's perspective."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.bindings import (
    ARENA_RESULTS,
    ARENA_TERMINAL_REASONS,
    ARENA_WORK_FIELDS,
    CATALOG_CONTRACT,
    CATALOG_SHA256,
    GAME_CONTRACT,
)

if TYPE_CHECKING:
    import pyarrow as pa

_RESULT_SCORES = np.array([{"loss": 0.0, "draw": 0.5, "win": 1.0}[name] for name in ARENA_RESULTS])
_COUNT_FIELDS = tuple({"loss": "losses", "draw": "draws", "win": "wins"}[name] for name in ARENA_RESULTS)
_CAPPED = ARENA_TERMINAL_REASONS.index("max_game_plies")
_GAME_TERMINAL_REASONS = ARENA_TERMINAL_REASONS[: ARENA_TERMINAL_REASONS.index("timeout")]


def _durable(counts: Mapping[str, int]) -> dict[str, str]:
    return {key: str(int(value)) for key, value in counts.items()}


def _result_counts(result: np.ndarray) -> dict[str, int]:
    tally = np.bincount(result.ravel(), minlength=len(ARENA_RESULTS))
    return {
        "games": int(result.size),
        **{field: int(tally[_COUNT_FIELDS.index(field)]) for field in ("wins", "draws", "losses")},
    }


@dataclass(frozen=True)
class ArenaGames:
    """One matchup's games as the native columns, start-major with rotation (player A's
    seat) inner: `[start, rotation]` per game, per-player results `[start, rotation,
    player]`, physical-seat facts `[start, rotation, seat]` and work `[start, rotation,
    player, ARENA_WORK_FIELDS]`, player A first. `choices` and `choice_log_probabilities`
    are Arrow lists over the games in the same order: each game's exposed choice keys in
    play order and their behavior log-probabilities (null for a rule or search choice)."""

    start_coordinate: np.ndarray
    episode_seed: np.ndarray
    terminal_reason: np.ndarray
    result: np.ndarray
    final_prestige: np.ndarray
    purchased_cards: np.ndarray
    work: np.ndarray
    choices: pa.LargeListArray
    choice_log_probabilities: pa.LargeListArray

    @property
    def player_a_result(self) -> np.ndarray:
        """Player A's result code of every game, `[start, rotation]`."""
        return self.result[..., 0]

    def pair_scores(self) -> np.ndarray:
        """Player A's score of every start (win 1, draw .5, loss 0; mean of its games)."""
        return _RESULT_SCORES[self.player_a_result].mean(axis=1)

    def aggregate(self) -> dict[str, str]:
        """Player A's win/draw/loss counts over every game, as durable decimals."""
        return _durable(_result_counts(self.player_a_result))

    def work_summary(self) -> dict[str, int]:
        """Games, exposed decisions, capped games, blind reservations and null moves of both
        players."""
        work = self.work.sum(axis=2)  # both players, per game
        field = ARENA_WORK_FIELDS.index
        blind = work[..., field("blind_reservations")]
        return {
            "games": int(self.terminal_reason.size),
            "decisions": int(
                work[..., field("main_decisions")].sum()
                + work[..., field("cleanup_decisions")].sum()
            ),
            "capped_games": int(np.count_nonzero(self.terminal_reason == _CAPPED)),
            "blind_reservations_chosen": int(blind.sum()),
            "games_with_blind_reservation": int(np.count_nonzero(blind)),
            "null_takes_chosen": int(work[..., field("null_takes")].sum()),
        }


def _paired_record(
    scalars: Mapping[str, Any], games: ArenaGames, seat_field: str, *, timed: bool = False
) -> dict[str, Any]:
    """Pair outcomes and schedule identity, without per-decision replay evidence. Only a
    `timed` arena's games can end on time, so only its termination counts name it."""
    starts = games.start_coordinate.tolist()
    seeds = games.episode_seed.tolist()
    results = games.player_a_result.tolist()
    reasons = games.terminal_reason.tolist()
    scores = games.pair_scores().tolist()
    pairs: list[dict[str, Any]] = []
    schedule: list[dict[str, Any]] = []
    for pair, coordinate in enumerate(starts):
        records = []
        for orientation in range(games.terminal_reason.shape[1]):
            records.append(
                {
                    "orientation": orientation,
                    "episode_seed": str(seeds[pair][orientation]),
                    seat_field: orientation,
                    "terminal_reason": ARENA_TERMINAL_REASONS[reasons[pair][orientation]],
                    "result": ARENA_RESULTS[results[pair][orientation]],
                }
            )
        pairs.append(
            {
                "pair_index": str(pair),
                "start_coordinate": str(coordinate),
                "games": records,
                "pair_score": scores[pair],
            }
        )
        schedule.append(
            {
                "pair_index": str(pair),
                "start_coordinate": str(coordinate),
                "games": [
                    {key: record[key] for key in ("orientation", "episode_seed", seat_field)}
                    for record in records
                ],
            }
        )
    reasons = ARENA_TERMINAL_REASONS if timed else _GAME_TERMINAL_REASONS
    termination = np.bincount(games.terminal_reason.ravel(), minlength=len(reasons))
    return {
        "start_source": dict(scalars["start_source"]),
        "pair_count": str(scalars["pair_count"]),
        "schedule_sha256": sha256_bytes(canonical_json_bytes(schedule)),
        "pairs": pairs,
        f"by_{seat_field}": [
            {"seat": seat, **_durable(_result_counts(games.player_a_result[:, seat]))}
            for seat in range(games.terminal_reason.shape[1])
        ],
        "aggregate": games.aggregate(),
        "termination_counts": _durable(dict(zip(reasons, termination, strict=True))),
    }


def record_arena(games: ArenaGames, request: Mapping[str, Any]) -> dict[str, Any]:
    """The paired evidence retained by a loop gate or monitor."""
    return {
        **_paired_record(request, games, "challenger_seat"),
        "search": request["search"],
    }


def matchup_evidence(
    scalars: Mapping[str, Any],
    roles: Sequence[str],
    leaf_batch: Sequence[int],
    games: ArenaGames,
    *,
    timed: bool,
) -> dict[str, Any]:
    """A matchup's full replay evidence, its players named by `roles`, player A first; loop
    records use only pair outcomes (`record_arena`)."""
    evidence = _paired_record(scalars, games, f"{roles[0]}_seat", timed=timed)
    prestige = games.final_prestige.tolist()
    purchased = games.purchased_cards.tolist()
    work = games.work.tolist()
    choices = games.choices.to_pylist()
    log_probabilities = games.choice_log_probabilities.to_pylist()
    rotations = games.terminal_reason.shape[1]
    for pair, record in enumerate(evidence["pairs"]):
        for orientation, game in enumerate(record["games"]):
            game.update({
                "final_prestige": prestige[pair][orientation],
                "purchased_cards": purchased[pair][orientation],
                "work": {
                    role: dict(zip(ARENA_WORK_FIELDS, work[pair][orientation][player]))
                    for player, role in enumerate(roles)
                },
                "choices": choices[rotations * pair + orientation],
                "choice_log_probabilities": log_probabilities[rotations * pair + orientation],
            })
    work_totals = games.work.sum(axis=(0, 1))
    return {
        **evidence,
        "work": {
            role: _durable(dict(zip(ARENA_WORK_FIELDS, work_totals[player])))
            for player, role in enumerate(roles)
        },
        "game_contract": GAME_CONTRACT,
        "max_game_plies": scalars["max_game_plies"],
        "catalog": {"contract": CATALOG_CONTRACT, "payload_sha256": CATALOG_SHA256},
        "arena_root": str(scalars["arena_root"]),
        "leaf_batch": dict(zip(roles, leaf_batch, strict=True)),
    }


__all__ = ["ArenaGames", "matchup_evidence", "record_arena"]
