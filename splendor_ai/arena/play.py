"""Seat-rotated native arena play over one set of workers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from splendor_ai.arena.requests import (
    EVALUATION_ROLES,
    PROMOTION_ROLES,
    resolve_arena_request,
    resolve_evaluation_arena_request,
    resolve_timed_arena_request,
)
from splendor_ai.actors.published import PublishedActor, actors_use_gpu, located_actor
from splendor_ai.arena.results import ArenaGames, matchup_evidence
from splendor_ai.artifacts.scalars import uint
from splendor_ai.bindings import PLAYER_COUNT, SEARCH_POLICY_CONTRACT, STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _run_arenas
from splendor_ai.bindings.execution import (
    default_parallel_workers,
    execution_settings,
)
from splendor_ai.bindings.onnx_runtime import runtime_library
from splendor_ai.policies.evaluation import MODEL_POLICY_CONTRACTS
from splendor_ai.starts.states import resolve_supplied_states, selected_start_arguments

if TYPE_CHECKING:
    from splendor_ai.starts.states import StartStateSet

# Per-worker lockstep games. CPU: 32 beat 16 and 128; CUDA: 512 amortizes dispatch.
_DEFAULT_CONCURRENT_GAMES = 32
_CUDA_CONCURRENT_GAMES = 512


def resolve_execution(
    actors: Iterable[PublishedActor | None],
    concurrent_games: int | None,
    parallel_workers: int | None,
) -> tuple[int, int]:
    """`None` selects the runtime default."""
    if concurrent_games is None or parallel_workers is None:
        models = tuple(model for model in actors if model is not None)
        gpu = actors_use_gpu(models)
        if concurrent_games is None:
            if models and not any(model.uses_onnx_runtime for model in models):
                concurrent_games = 1
            else:
                concurrent_games = _CUDA_CONCURRENT_GAMES if gpu else _DEFAULT_CONCURRENT_GAMES
        if parallel_workers is None:
            parallel_workers = default_parallel_workers(gpu)
    execution_settings(concurrent_games, parallel_workers)
    return concurrent_games, parallel_workers


def _leaf_batches(value: int | Sequence[int]) -> tuple[int, ...]:
    """Per player, A first; above one it changes search trajectories (search spec, leaf batches)."""
    batches = (value,) * PLAYER_COUNT if isinstance(value, int) else tuple(value)
    if len(batches) != PLAYER_COUNT:
        raise ValueError("leaf_batch is one integer or one per player")
    return tuple(uint(entry, 32, "leaf_batch", positive=True) for entry in batches)


@dataclass(frozen=True)
class _Matchup:
    """`time_control` `None`: budgeted searches."""

    scalars: Mapping[str, Any]
    players: tuple[Mapping[str, Any], ...]
    models: tuple[PublishedActor | None, ...]
    roles: tuple[str, ...]
    record: tuple[bool, ...] | None = None
    leaf_batch: tuple[int, ...] | None = None
    time_control: Mapping[str, Any] | None = None
    record_choices: bool = True

    @property
    def leaf_batches(self) -> tuple[int, ...]:
        return self.leaf_batch or (1,) * len(self.players)

    def entrants(self) -> list[dict[str, Any]]:
        record = self.record or (False,) * len(self.players)
        clock = self.time_control
        return [
            {
                "policy": policy,
                "actor": None if model is None else model.native,
                "leaf_batch": leaf_batch,
                "record": recorded,
                "allocation": None if clock is None else clock["allocation"][role],
            }
            for policy, model, role, recorded, leaf_batch in zip(
                self.players, self.models, self.roles, record, self.leaf_batches, strict=True
            )
        ]

    def evidence(self, games: ArenaGames) -> dict[str, Any]:
        return matchup_evidence(
            self.scalars, self.roles, self.leaf_batches, games,
            timed=self.time_control is not None,
        )


def _play(
    matchups: Sequence[_Matchup],
    *,
    start_states: str | Path | StartStateSet | None,
    catalog_path: str | Path,
    concurrent_games: int,
    parallel_workers: int,
) -> tuple[list[ArenaGames], dict[str, Any] | None]:
    """Each start in every seat rotation; returns per-matchup games and recorded decision rows."""
    if not matchups:
        raise ValueError("an arena run needs a matchup")
    (max_game_plies,) = {matchup.scalars["max_game_plies"] for matchup in matchups}
    native = []
    for matchup in matchups:
        scalars = matchup.scalars
        supplied = resolve_supplied_states(
            scalars["start_source"], start_states, expected={"max_game_plies": max_game_plies}
        )
        selected, state_count = selected_start_arguments(
            supplied, scalars["arena_root"], scalars["pair_count"], domain="arena-start"
        )
        native.append({
            "entrants": matchup.entrants(),
            "arena_root": scalars["arena_root"],
            "start_count": scalars["pair_count"],
            "selected_state_reader": selected,
            "state_count": state_count,
            "record_choices": matchup.record_choices,
            "time_control": matchup.time_control,
        })
    games, rows = _run_arenas(
        str(Path(catalog_path)),
        max_game_plies,
        str(runtime_library()) if any(
            model is not None and model.uses_onnx_runtime
            for matchup in matchups for model in matchup.models
        ) else "",
        native,
        concurrent_games,
        parallel_workers,
    )
    return [ArenaGames(**columns) for columns in games], rows


def run_arena(
    challenger: PublishedActor,
    incumbent: PublishedActor,
    request: Mapping[str, Any],
    *,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = STANDARD_CATALOG,
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    leaf_batch: int | Sequence[int] = 1,
) -> ArenaGames:
    """Execution settings never change request, schedule, seeds or result order; batch-shape
    sensitive evaluators may still change games (search spec, parallel roots)."""
    resolved = resolve_arena_request(request)
    entrants = (challenger, *((incumbent,) * (PLAYER_COUNT - 1)))
    concurrent_games, parallel_workers = resolve_execution(
        entrants, concurrent_games, parallel_workers
    )
    search = resolved["search"]
    matchup = _Matchup(
        resolved,
        tuple(
            {
                "contract": SEARCH_POLICY_CONTRACT,
                "model": model.artifact_ref,
                "search": search,
            }
            for model in entrants
        ),
        entrants,
        PROMOTION_ROLES,
        leaf_batch=_leaf_batches(leaf_batch),
        record_choices=False,
    )
    (games,), _ = _play(
        [matchup],
        start_states=start_states,
        catalog_path=catalog_path,
        concurrent_games=concurrent_games,
        parallel_workers=parallel_workers,
    )
    return games


def run_evaluation_arena(
    request: Mapping[str, Any],
    *,
    model_locations: Mapping[str, str | Path | PublishedActor] | None = None,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = STANDARD_CATALOG,
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    leaf_batch: int | Sequence[int] = 1,
) -> dict[str, Any]:
    (matchup,) = _evaluation_matchups(
        [(request, None)], model_locations, _leaf_batches(leaf_batch)
    )
    (games,), _ = _play_evaluation(
        [matchup],
        start_states=start_states,
        catalog_path=catalog_path,
        concurrent_games=concurrent_games,
        parallel_workers=parallel_workers,
    )
    players = matchup.players
    return {
        **matchup.evidence(games),
        "players": dict(zip(EVALUATION_ROLES, players, strict=True)),
        "budget_matched": all(policy["contract"] == SEARCH_POLICY_CONTRACT for policy in players)
        and all(policy["search"] == players[0]["search"] for policy in players[1:]),
    }


def run_timed_arena(
    request: Mapping[str, Any],
    *,
    model_locations: Mapping[str, str | Path | PublishedActor] | None = None,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = STANDARD_CATALOG,
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    leaf_batch: int | Sequence[int] = 1,
) -> dict[str, Any]:
    """Equal time, not simulations. Host time is irreproducible (one game per worker, one
    worker by default); simulated time depends only on the run's settings."""
    resolved = resolve_timed_arena_request(request)
    players = tuple(resolved[role] for role in EVALUATION_ROLES)
    models = _open_models(players, model_locations)
    if resolved["time_control"]["simulated"] is None:
        if concurrent_games not in (None, 1):
            raise ValueError("a wall-clock arena plays one concurrent game per worker")
        concurrent_games = 1
        if parallel_workers is None:
            parallel_workers = 1
        execution_settings(concurrent_games, parallel_workers)
    else:
        concurrent_games, parallel_workers = resolve_execution(
            models, concurrent_games, parallel_workers
        )
    matchup = _Matchup(
        resolved, players, models, EVALUATION_ROLES,
        leaf_batch=_leaf_batches(leaf_batch), time_control=resolved["time_control"],
    )
    (games,), _ = _play(
        [matchup],
        start_states=start_states,
        catalog_path=catalog_path,
        concurrent_games=concurrent_games,
        parallel_workers=parallel_workers,
    )
    return {
        **matchup.evidence(games),
        "players": dict(zip(EVALUATION_ROLES, players, strict=True)),
        "time_control": resolved["time_control"],
        "concurrent_games": concurrent_games,
        "parallel_workers": parallel_workers,
    }


def _open_models(
    players: Sequence[Mapping[str, Any]],
    model_locations: Mapping[str, str | Path | PublishedActor] | None,
) -> tuple[PublishedActor | None, ...]:
    """`None` for rule players."""
    locations = dict(model_locations or {})
    if not {
        policy["model"]["payload_sha256"]
        for policy in players
        if policy["contract"] in MODEL_POLICY_CONTRACTS
    } <= set(locations):
        raise ValueError("arena model locators do not match the resolved policies")

    def model(policy: Mapping[str, Any]) -> PublishedActor | None:
        if policy["contract"] not in MODEL_POLICY_CONTRACTS:
            return None
        reference = policy["model"]
        digest = reference["payload_sha256"]
        actor = located_actor(reference, locations[digest], "arena model")
        locations[digest] = actor
        return actor

    return tuple(model(policy) for policy in players)


def _evaluation_matchups(
    requests: Sequence[tuple[Mapping[str, Any], tuple[bool, ...] | None]],
    model_locations: Mapping[str, str | Path | PublishedActor] | None,
    leaf_batch: tuple[int, ...] | None = None,
    *,
    record_choices: bool = True,
) -> list[_Matchup]:
    matchups = []
    for request, record in requests:
        resolved = resolve_evaluation_arena_request(request)
        players = tuple(resolved[role] for role in EVALUATION_ROLES)
        matchups.append(
            _Matchup(
                resolved, players, _open_models(players, model_locations),
                EVALUATION_ROLES, record, leaf_batch, record_choices=record_choices,
            )
        )
    return matchups


def _play_evaluation(
    matchups: Sequence[_Matchup],
    *,
    start_states: str | Path | StartStateSet | None,
    catalog_path: str | Path,
    concurrent_games: int | None,
    parallel_workers: int | None,
) -> tuple[list[ArenaGames], dict[str, Any] | None]:
    concurrent_games, parallel_workers = resolve_execution(
        [model for matchup in matchups for model in matchup.models],
        concurrent_games,
        parallel_workers,
    )
    return _play(
        matchups,
        start_states=start_states,
        catalog_path=catalog_path,
        concurrent_games=concurrent_games,
        parallel_workers=parallel_workers,
    )


def _initial_setup_request(
    player_a: Mapping[str, Any],
    player_b: Mapping[str, Any],
    *,
    root: int,
    pairs: int,
    max_game_plies: int,
) -> dict[str, Any]:
    return {
        "max_game_plies": max_game_plies,
        "start_source": {"kind": "initial_setup"},
        "player_a": dict(player_a),
        "player_b": dict(player_b),
        "arena_root": int(root),
        "pair_count": int(pairs),
    }


@dataclass(frozen=True)
class InitialSetupMatchup:
    """`pairs` fresh setups from `root`, both seat orders."""

    player_a: Mapping[str, Any]
    player_b: Mapping[str, Any]
    root: int
    pairs: int


def play_initial_setup_matchups(
    matchups: Sequence[InitialSetupMatchup],
    models: Mapping[str, PublishedActor],
    *,
    max_game_plies: int,
    catalog_path: str | Path,
    workers: int | None,
    concurrent: int | None,
    leaf_batch: int | Sequence[int] = 1,
) -> list[ArenaGames]:
    """Games in matchup order; `models` maps payload digests to actors. Workers refill slots
    from any matchup, so the run has one tail."""
    requests = [
        (
            _initial_setup_request(
                matchup.player_a, matchup.player_b, root=matchup.root, pairs=matchup.pairs,
                max_game_plies=max_game_plies,
            ),
            None,
        )
        for matchup in matchups
    ]
    games, _ = _play_evaluation(
        _evaluation_matchups(
            requests, models, _leaf_batches(leaf_batch), record_choices=False
        ),
        start_states=None,
        catalog_path=catalog_path,
        concurrent_games=concurrent,
        parallel_workers=workers,
    )
    return games


def play_initial_setups(
    player_a: Mapping[str, Any],
    player_b: Mapping[str, Any],
    models: Mapping[str, PublishedActor],
    *,
    root: int,
    pairs: int,
    max_game_plies: int,
    catalog_path: str | Path,
    workers: int | None,
    concurrent: int | None,
    leaf_batch: int | Sequence[int] = 1,
) -> ArenaGames:
    (games,) = play_initial_setup_matchups(
        [InitialSetupMatchup(player_a, player_b, root, pairs)], models,
        max_game_plies=max_game_plies, catalog_path=catalog_path, workers=workers,
        concurrent=concurrent, leaf_batch=leaf_batch,
    )
    return games


@dataclass(frozen=True)
class RecordedMatchup:
    """`learner` seats (`both` or `player_a`) are recorded sampled raw policies."""

    player_a: Mapping[str, Any]
    player_b: Mapping[str, Any]
    learner: str
    root: int
    pairs: int


def record_initial_setups(
    matchups: Sequence[RecordedMatchup],
    models: Mapping[str, PublishedActor],
    *,
    max_game_plies: int,
    catalog_path: str | Path,
    workers: int | None,
    concurrent: int | None,
    record_choices: bool = True,
) -> tuple[list[ArenaGames], dict[str, Any]]:
    """Also returns learner decisions as `ArenaTrajectory` rows, games numbered across matchups."""
    requests = []
    for matchup in matchups:
        if matchup.learner not in ("both", "player_a"):
            raise ValueError("learner must be both or player_a")
        request = _initial_setup_request(
            matchup.player_a, matchup.player_b, root=matchup.root, pairs=matchup.pairs,
            max_game_plies=max_game_plies,
        )
        recorded = (True, *((matchup.learner == "both",) * (PLAYER_COUNT - 1)))
        requests.append((request, recorded))
    return _play_evaluation(
        _evaluation_matchups(requests, models, record_choices=record_choices),
        start_states=None,
        catalog_path=catalog_path,
        concurrent_games=concurrent,
        parallel_workers=workers,
    )


__all__ = [
    "InitialSetupMatchup",
    "RecordedMatchup",
    "play_initial_setup_matchups",
    "play_initial_setups",
    "record_initial_setups",
    "resolve_execution",
    "run_arena",
    "run_evaluation_arena",
    "run_timed_arena",
]
