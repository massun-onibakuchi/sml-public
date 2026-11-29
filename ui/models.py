"""The shared board setup and its pinned published actors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from splendor_play import MATCH_LOG_SCHEMA
from splendor_ai.bindings import GAME_CONTRACT, PUCT_CONTRACT, STAGED_ACTION_CONTRACT
from splendor_ai.actors.published import PublishedActor, open_actor
from splendor_ai.artifacts.scalars import sha256_digest, uint
from splendor_ai.policies.search import require_deterministic_puct, resolve_search

DEFAULT_SETUP = Path(__file__).with_name("versus.json")
# The name LAPIS logs are archived and restored under, for the host's log schema.
LOG_CONTRACT = "sml-match-log-v1"
if MATCH_LOG_SCHEMA != "splendor-match-log-v1":
    raise ImportError(f"{LOG_CONTRACT} names splendor-match-log-v1, not {MATCH_LOG_SCHEMA}")


@dataclass(frozen=True)
class Actor:
    """One offered actor (`splendor_play.PlayerRef`) of any model family: identity is its
    payload digest."""

    label: str
    artifact: PublishedActor

    @property
    def identity(self) -> str:
        return self.artifact.manifest["payload_sha256"]

    def summary(self) -> dict[str, Any]:
        return {"label": self.label, "actor": self.artifact.artifact_ref}


@dataclass(frozen=True)
class BoardSetup:
    """What every match of one server shares (`splendor_play.MatchSetup`): rules, the
    agents' search, how many simulations it descends per evaluator call (search spec, leaf
    batches), and the actors."""

    max_game_plies: int
    search: Mapping[str, Any]
    leaf_batch: int
    actors: tuple[Actor, ...]
    log_contract: str = LOG_CONTRACT

    @property
    def conditions(self) -> dict[str, Any]:
        return {"search": dict(self.search), "leaf_batch": self.leaf_batch}


def open_board_setup(path: str | Path = DEFAULT_SETUP) -> BoardSetup:
    """Load the shared board setup; actor paths are relative to the setup file.

    Artifacts must match their pinned payload digests. Timed play uses clean
    deterministic PUCT with tree reuse.
    """
    path = Path(path)
    request = json.loads(path.read_text(encoding="utf-8"))
    if (
        request["game_contract"] != GAME_CONTRACT
        or request["candidate_contract"] != STAGED_ACTION_CONTRACT
    ):
        raise ValueError("board setup does not match the current game and candidate contracts")
    search = resolve_search(request["search"])
    require_deterministic_puct(search)
    if search["contract"] != PUCT_CONTRACT:
        raise ValueError("board play needs a PUCT search")
    search = {**search, "reuse_tree": True}
    max_game_plies = uint(request["max_game_plies"], 32, "max_game_plies", positive=True)
    leaf_batch = uint(request["leaf_batch"], 32, "leaf_batch", positive=True)
    actors: list[Actor] = []
    for entry in request["models"]:
        label = entry["label"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("actor label must be nonempty text")
        if any(actor.label == label for actor in actors):
            raise ValueError(f"duplicate actor label: {label}")
        digest = sha256_digest(entry["payload_sha256"], "actor payload_sha256")
        artifact = open_actor(path.parent / entry["path"])
        if artifact.manifest["payload_sha256"] != digest:
            raise ValueError(f"actor {label} does not match its pinned payload")
        actors.append(Actor(label, artifact))
    if not actors:
        raise ValueError("board setup must offer at least one actor")
    return BoardSetup(max_game_plies, search, leaf_batch, tuple(actors))


__all__ = ["DEFAULT_SETUP", "LOG_CONTRACT", "Actor", "BoardSetup", "open_board_setup"]
