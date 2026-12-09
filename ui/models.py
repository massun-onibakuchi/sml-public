"""The shared board setup, its pinned published actors and their play operators."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping

from splendor_play import MATCH_LOG_SCHEMA
from splendor_ai.bindings import GAME_CONTRACT, PUCT_CONTRACT, STAGED_ACTION_CONTRACT
from splendor_ai.actors.published import PublishedActor, open_actor
from splendor_ai.artifacts.scalars import sha256_digest, uint
from splendor_ai.bindings.execution import native_inference_uses_gpu
from splendor_ai.policies.deployed import MAX_GAME_PLIES, board_play
from splendor_ai.policies.search import require_deterministic_puct, resolve_search, resolve_search_belief

DEFAULT_SETUP = Path(__file__).with_name("versus.json")
# Archive name for LAPIS logs of the host's log schema.
LOG_CONTRACT = "sml-match-log-v1"
if MATCH_LOG_SCHEMA != "splendor-match-log-v1":
    raise ImportError(f"{LOG_CONTRACT} names splendor-match-log-v1, not {MATCH_LOG_SCHEMA}")
# Production targets (AGENTS.md), the browser's by its inference backend. A target offers the
# actors that list it (every actor unless an entry lists `targets`) and has one default AI seat.
TARGETS = ("native-gpu", "browser-gpu", "browser-cpu", "native-cpu")
SURFACE_TARGETS = {"browser": ("browser-gpu", "browser-cpu")}


@dataclass(frozen=True)
class Actor:
    """An offered actor (`splendor_play.PlayerRef`); identity is its payload digest."""

    label: str
    artifact: PublishedActor

    @property
    def identity(self) -> str:
        return self.artifact.manifest["payload_sha256"]

    @property
    def family(self) -> str:
        return self.artifact.family

    def summary(self) -> dict[str, Any]:
        return {"label": self.label, "actor": self.artifact.artifact_ref}


def resolve_operators(raw: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """`{family: {search, belief}}`: clean deterministic PUCT with tree reuse, and a belief or
    null (docs/specs/versus.md#agent-search)."""
    operators = {}
    for family in ("eat", "nnue"):
        search = resolve_search(raw[family]["search"])
        require_deterministic_puct(search)
        if search["contract"] != PUCT_CONTRACT or not search["reuse_tree"]:
            raise ValueError("board play needs a PUCT search with tree reuse")
        operators[family] = {"search": search, "belief": resolve_search_belief(raw[family]["belief"])}
    return operators


@dataclass(frozen=True)
class BoardSetup:
    """Shared by every match of one server (`splendor_play.MatchSetup`). The last actor is the
    default AI seat; `defaults` names each of the surface's targets' default by label."""

    max_game_plies: int
    operators: Mapping[str, Mapping[str, Any]]
    leaf_batch: int | None
    actors: tuple[Actor, ...]
    defaults: Mapping[str, str] = field(default_factory=dict)
    log_contract: str = LOG_CONTRACT

    @cached_property
    def leaf_batches(self) -> dict[str, int]:
        if self.leaf_batch is not None:
            return {"eat": self.leaf_batch, "nnue": self.leaf_batch}
        gpu = any(a.artifact.uses_onnx_runtime for a in self.actors) and native_inference_uses_gpu()
        return {"eat": 16 if gpu else 1, "nnue": 1}

    @property
    def conditions(self) -> dict[str, Any]:
        return {"operators": dict(self.operators), "leaf_batches": self.leaf_batches}


def native_target() -> str:
    return "native-gpu" if native_inference_uses_gpu() else "native-cpu"


def open_board_setup(path: str | Path = DEFAULT_SETUP, surface: str = "native") -> BoardSetup:
    """The setup's actors offered on any of the `surface`'s targets (`native`: this host's native
    target; `browser`: both backends), the first target's default last. Actor paths are relative
    to the setup and must match pinned digests."""
    path = Path(path)
    request = json.loads(path.read_text(encoding="utf-8"))
    if (
        request["game_contract"] != GAME_CONTRACT
        or request["candidate_contract"] != STAGED_ACTION_CONTRACT
    ):
        raise ValueError("board setup does not match the current game and candidate contracts")
    if set(request["defaults"]) != set(TARGETS):
        raise ValueError(f"board setup defaults name every target of {list(TARGETS)}")
    targets = (native_target(),) if surface == "native" else SURFACE_TARGETS[surface]
    batch = request["leaf_batch"]
    leaf_batch = None if batch is None else uint(batch, 32, "leaf_batch", positive=True)
    actors: list[Actor] = []
    for entry in request["models"]:
        label = entry["label"]
        if not isinstance(label, str) or not label.strip():
            raise ValueError("actor label must be nonempty text")
        offered = entry.get("targets", list(TARGETS))
        if not set(offered) <= set(TARGETS):
            raise ValueError(f"actor {label} names an unknown target")
        if not set(offered) & set(targets):
            continue
        if any(actor.label == label for actor in actors):
            raise ValueError(f"duplicate actor label: {label}")
        digest = sha256_digest(entry["payload_sha256"], "actor payload_sha256")
        artifact = open_actor(path.parent / entry["path"])
        if artifact.manifest["payload_sha256"] != digest:
            raise ValueError(f"actor {label} does not match its pinned payload")
        actors.append(Actor(label, artifact))
    defaults = {target: request["defaults"][target] for target in targets}
    offered_labels = {actor.label for actor in actors}
    if not set(defaults.values()) <= offered_labels:
        raise ValueError(f"a default actor of {list(targets)} is not offered there")
    last = [actor for actor in actors if actor.label == defaults[targets[0]]]
    actors = [actor for actor in actors if actor not in last] + last
    return BoardSetup(
        MAX_GAME_PLIES, resolve_operators(board_play()), leaf_batch, tuple(actors), defaults)


__all__ = [
    "DEFAULT_SETUP", "LOG_CONTRACT", "TARGETS", "Actor", "BoardSetup", "native_target",
    "open_board_setup", "resolve_operators",
]
