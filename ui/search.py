"""Search agent of a published actor for one seat of a `splendor_play` match."""
from __future__ import annotations

import threading
from pathlib import Path

from splendor_game import Clock, Episode
from splendor_play import Job, Move, Publish
from splendor_ai.bindings._cppsml import _SearchStop, _TurnSearchPlayer, _TurnTimer, search_root
from ui.models import Actor, BoardSetup

_SLICE_SECONDS = 0.25
_ROOT_VISIT_LIMIT = 120_000


class _Search:

    def __init__(self, player: _TurnSearchPlayer, seat: int, job: Job, root: object,
                 timer: _TurnTimer | None) -> None:
        self._player = player
        self._seat = seat
        self._job = job
        self._root = root
        self._timer = timer
        self._lock = threading.Lock()
        self._slice: _SearchStop | None = None
        job.on_end(self._stop)

    def _stop(self) -> None:
        with self._lock:
            if self._slice is not None:
                self._slice.request()

    def run(self, publish: Publish) -> Move | None:
        while True:
            stop = _SearchStop()
            with self._lock:
                self._slice = stop
            # Set the stop before checking cancellation: an end either sees it or is seen.
            if self._job.ended:
                stop.request()
            ticker = threading.Timer(_SLICE_SECONDS, stop.request)
            ticker.daemon = True
            ticker.start()
            try:
                summary, completed, root_visits, selected = self._player.search(
                    self._root, stop, _ROOT_VISIT_LIMIT, self._seat, self._timer)
            finally:
                ticker.cancel()
            publish(summary, completed)
            timed_out = self._timer is not None and self._timer.end() is not None
            if self._job.ended or timed_out or root_visits >= _ROOT_VISIT_LIMIT:
                return Move(selected, summary) if self._job.kind == "move" else None


class ActorAgent:
    def __init__(self, setup: BoardSetup, actor: Actor, seat: int, catalog_path: str | Path,
                 runtime_library_path: str) -> None:
        self._seat = seat
        operator = setup.operators[actor.family]
        self._player = _TurnSearchPlayer(
            str(catalog_path), setup.max_game_plies, seat, actor.artifact.native,
            runtime_library_path, dict(operator["search"]), operator["belief"],
            setup.leaf_batches[actor.family],
        )

    def warm(self, episode: Episode) -> None:
        self._player.warm(search_root(episode))

    def start(self, job: Job, episode: Episode, clock: Clock, now_ms: float) -> _Search:
        timer = _TurnTimer(clock, now_ms) if job.kind == "move" else None
        return _Search(self._player, self._seat, job, search_root(episode), timer)


__all__ = ["ActorAgent"]
