"""Native paired arenas: seat-rotated play of resolved matchups over one set of workers."""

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
from splendor_ai.bindings import PLAYER_COUNT, SEARCH_POLICY_CONTRACT
from splendor_ai.bindings._cppsml import _run_arenas
from splendor_ai.bindings.execution import (
    DEFAULT_PARALLEL_WORKERS,
    default_parallel_workers,
    execution_settings,
)
from splendor_ai.bindings.onnx_runtime import runtime_library
from splendor_ai.policies.evaluation import MODEL_POLICY_CONTRACTS
from splendor_ai.starts.states import resolve_supplied_states, selected_start_arguments

if TYPE_CHECKING:
    from splendor_ai.starts.states import StartStateSet

# Games each worker advances in lockstep when the caller does not choose. On CPU 32 beat
# 16 and 128 (800 pairs, c3d-standard-16): wider per-worker working sets lost. A CUDA
# Run amortizes its dispatch over a wider batch and each worker owns its sessions: on a
# Colab L4, 800 U pairs over 4 workers took 300 s with every game of a worker at once
# (400) against 377 s at 128 (2026-10-06 U self-play throughput report).
DEFAULT_CONCURRENT_GAMES = 32
CUDA_CONCURRENT_GAMES = 512


def _execution(
    actors: Iterable[PublishedActor | None],
    concurrent_games: int | None,
    parallel_workers: int | None,
) -> tuple[int, int]:
    """Resolve and check execution settings; `None` selects the runtime default.

    When an actor of `actors` runs on a GPU provider the defaults are
    `CUDA_CONCURRENT_GAMES` and the GPU worker count. CPU workers keep one game
    live for NNUE-only models; CPU ONNX and rule-only runs use `DEFAULT_CONCURRENT_GAMES`.
    """
    if concurrent_games is None or parallel_workers is None:
        models = tuple(model for model in actors if model is not None)
        gpu = actors_use_gpu(models)
        if concurrent_games is None:
            # NNUE loops over rows on this worker's CPU. Interleaving games only
            # multiplies the number of live trees and displaces their working sets.
            if models and not any(model.uses_onnx_runtime for model in models):
                concurrent_games = 1
            else:
                concurrent_games = CUDA_CONCURRENT_GAMES if gpu else DEFAULT_CONCURRENT_GAMES
        if parallel_workers is None:
            parallel_workers = default_parallel_workers(gpu)
    execution_settings(concurrent_games, parallel_workers)
    return concurrent_games, parallel_workers


def _leaf_batches(value: int | Sequence[int]) -> tuple[int, ...]:
    """Each player's leaf batch (search spec, leaf batches): simulations a searched player
    descends per evaluator call, player A first. One positive integer applies to all.

    An execution setting, not part of the authored request, but above one it changes the
    search's trajectory: arenas comparing searches hold it fixed or vary it on purpose,
    and the evidence records it. One (the default) is the sequential search; a larger
    batch fills the evaluator when few games run at once.
    """
    batches = (value,) * PLAYER_COUNT if isinstance(value, int) else tuple(value)
    if len(batches) != PLAYER_COUNT:
        raise ValueError("leaf_batch is one integer or one per player")
    return tuple(uint(entry, 32, "leaf_batch", positive=True) for entry in batches)


@dataclass(frozen=True)
class _Matchup:
    """One resolved schedule of an arena run, its players (one per seat, player A first)
    named by `roles`, with the players it records (none by default), each player's leaf
    batch (one by default), and the clock it plays on (`None`: budgeted searches)."""

    scalars: Mapping[str, Any]
    players: tuple[Mapping[str, Any], ...]
    models: tuple[PublishedActor | None, ...]
    roles: tuple[str, ...]
    record: tuple[bool, ...] | None = None
    privileged: bool = False
    leaf_batch: tuple[int, ...] | None = None
    time_control: Mapping[str, Any] | None = None

    @property
    def leaf_batches(self) -> tuple[int, ...]:
        return self.leaf_batch or (1,) * len(self.players)

    def entrants(self) -> list[dict[str, Any]]:
        """The native entrants (`_run_arenas`), player A first."""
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
    """Play every matchup's complete predeclared schedule natively, each start in every
    seat rotation, all over one set of workers: each matchup's games as native columns, and
    the `record`ed players' decisions as one set of columns for the whole run
    (`_run_arenas`)."""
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
            "privileged": matchup.privileged,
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
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    leaf_batch: int | Sequence[int] = 1,
) -> ArenaGames:
    """Play the challenger against the incumbent and return the native game columns.
    ``leaf_batch`` (`_leaf_batches`) is an execution setting too, but above one it changes
    each player's search trajectory.

    Each parallel worker advances up to ``concurrent_games`` games in lockstep. Both
    values are private execution settings: they do not change the authored request,
    pair schedule, search budget, seed addressing, or result ordering. A batch-shape
    sensitive evaluator may still change realized games across layouts (search spec,
    parallel roots). `None` selects the native runtime's default.
    """
    resolved = resolve_arena_request(request)
    concurrent_games, parallel_workers = _execution(
        (challenger, incumbent), concurrent_games, parallel_workers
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
            for model in (challenger, incumbent)
        ),
        (challenger, incumbent),
        PROMOTION_ROLES,
        leaf_batch=_leaf_batches(leaf_batch),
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
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    leaf_batch: int | Sequence[int] = 1,
) -> dict[str, Any]:
    """Run a paired evaluation matchup without promotion semantics. ``leaf_batch``
    (`_leaf_batches`) applies to both players, or to each in order; the evidence records
    it."""
    (matchup,) = _evaluation_matchups(
        [(request, None, False)], model_locations, _leaf_batches(leaf_batch)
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
        # Equal per-decision allowances: both players search under one resolved search
        # configuration. Realized work still differs with each player's own choices.
        "budget_matched": all(policy["contract"] == SEARCH_POLICY_CONTRACT for policy in players)
        and players[0]["search"] == players[1]["search"],
    }


def run_timed_arena(
    request: Mapping[str, Any],
    *,
    model_locations: Mapping[str, str | Path | PublishedActor] | None = None,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
    concurrent_games: int | None = None,
    parallel_workers: int | None = None,
    leaf_batch: int | Sequence[int] = 1,
) -> dict[str, Any]:
    """Run a paired evaluation matchup on the clock (`resolve_timed_arena_request`): equal
    time, not equal simulations, so a faster model or a better use of its time can win.

    On the host's time each worker plays one game at a time, so the games are not
    reproducible and depend on the host; ``parallel_workers`` caps the native workers
    sharing it. Only ``None`` selects the default of one; explicit counts must pass
    ``execution_settings``. On simulated time the games depend on the run's settings only, and
    workers advance ``concurrent_games`` in lockstep as an evaluation arena's do. The
    evidence records both settings with each player's ``leaf_batch``."""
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
        concurrent_games, parallel_workers = _execution(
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
    """Each model player's actor, opened from its located payload; none for a rule
    player."""
    locations = model_locations or {}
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
        return located_actor(reference, locations[reference["payload_sha256"]], "arena model")

    return tuple(model(policy) for policy in players)


def _evaluation_matchups(
    requests: Sequence[tuple[Mapping[str, Any], tuple[bool, ...] | None, bool]],
    model_locations: Mapping[str, str | Path | PublishedActor] | None,
    leaf_batch: tuple[int, ...] | None = None,
) -> list[_Matchup]:
    """Resolve evaluation matchups `(request, record, privileged)` and open their models."""
    matchups = []
    for request, record, privileged in requests:
        resolved = resolve_evaluation_arena_request(request)
        players = tuple(resolved[role] for role in EVALUATION_ROLES)
        matchups.append(
            _Matchup(
                resolved, players, _open_models(players, model_locations),
                EVALUATION_ROLES, record, privileged, leaf_batch,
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
    """`_play` under the runtime defaults of the matchups' players."""
    concurrent_games, parallel_workers = _execution(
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
    """A paired evaluation matchup on `pairs` fresh initial setups from `root`, each played
    in both seat orders, player A first."""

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
    """Paired evaluation arenas on fresh initial setups played over one set of workers,
    each matchup's games as native columns, in matchup order; `models` maps payload digests
    to opened artifacts. A worker refills a finished game's slot from any matchup, so the
    run's tail is one matchup's, not one per matchup. Each game follows its own matchup's
    schedule and seeds. `leaf_batch` applies to both players or to each in order, as in
    `run_evaluation_arena`."""
    requests = [
        (
            _initial_setup_request(
                matchup.player_a, matchup.player_b, root=matchup.root, pairs=matchup.pairs,
                max_game_plies=max_game_plies,
            ),
            None,
            False,
        )
        for matchup in matchups
    ]
    games, _ = _play_evaluation(
        _evaluation_matchups(requests, models, _leaf_batches(leaf_batch)),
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
    """One matchup of `play_initial_setup_matchups`."""
    (games,) = play_initial_setup_matchups(
        [InitialSetupMatchup(player_a, player_b, root, pairs)], models,
        max_game_plies=max_game_plies, catalog_path=catalog_path, workers=workers,
        concurrent=concurrent, leaf_batch=leaf_batch,
    )
    return games


@dataclass(frozen=True)
class RecordedMatchup:
    """A matchup on fresh initial setups whose `learner` seats are recorded: `both`
    players, or `player_a` alone; each recorded player is a sampled raw policy."""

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
    privileged: bool = False,
) -> tuple[list[ArenaGames], dict[str, Any]]:
    """Evaluation arenas played together over one set of workers: each matchup's games as
    native columns, in matchup order, and every learner seat's decisions as one set of
    native columns (`ArenaTrajectory` rows, games numbered across the matchups;
    `privileged` adds the privileged view)."""
    requests = []
    for matchup in matchups:
        if matchup.learner not in ("both", "player_a"):
            raise ValueError("learner must be both or player_a")
        request = _initial_setup_request(
            matchup.player_a, matchup.player_b, root=matchup.root, pairs=matchup.pairs,
            max_game_plies=max_game_plies,
        )
        requests.append((request, (True, matchup.learner == "both"), privileged))
    return _play_evaluation(
        _evaluation_matchups(requests, models),
        start_states=None,
        catalog_path=catalog_path,
        concurrent_games=concurrent,
        parallel_workers=workers,
    )


__all__ = [
    "CUDA_CONCURRENT_GAMES",
    "DEFAULT_CONCURRENT_GAMES",
    "InitialSetupMatchup",
    "RecordedMatchup",
    "play_initial_setup_matchups",
    "play_initial_setups",
    "record_initial_setups",
    "run_arena",
    "run_evaluation_arena",
    "run_timed_arena",
]
