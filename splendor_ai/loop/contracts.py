"""Closed self-play-loop resolution, compatibility, and bounded preflight."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from splendor_ai.bindings import (
    STAGED_ACTION_CONTRACT,
    CATALOG_CONTRACT,
    CATALOG_SHA256,
    GAME_CONTRACT,
    derive64,
)
from splendor_ai.bindings._cppsml import _start_coordinates
from splendor_ai.actors.published import PublishedActor, located_actor
from splendor_ai.arena.statistics import (
    MONITOR_MINIMUM_PAIRS,
    PROMOTION_GATE_CONTRACT,
    PROMOTION_MINIMUM_PAIRS,
)
from splendor_ai.artifacts.kinds import ACTOR_KINDS
from splendor_ai.preparation.composition import PVSource, open_pv_source
from splendor_ai.artifacts.scalars import (
    artifact_ref,
    closed,
    finite,
    json_uint,
    uint,
)
from splendor_ai.artifacts.identity import canonical_json_bytes, locate, sha256_bytes
from splendor_ai.preparation.policy_targets import (
    SELF_PLAY_POLICY_TARGET_CONTRACTS,
    policy_target_contract,
)
from splendor_ai.sources.envelope import POLICY_TARGET_CONTRACT, VALUE_TARGET_CONTRACT
from splendor_ai.starts.states import resolve_start_source
from splendor_ai.policies.search import (
    require_deterministic_puct,
    resolve_playout_cap,
    resolve_search,
)
from splendor_ai.sources.self_play import SELF_PLAY_REQUEST_CONTRACT
from splendor_ai.preparation.split import assign_groups
from splendor_ai.starts.states import StartStateSet, resolve_supplied_states
from splendor_ai.sources.supervised import (
    SUPERVISED_ARTIFACT_CONTRACT,
    SupervisedSource,
)
from splendor_ai.training.checkpoint import (
    LearnerCheckpoint,
    WeightsCheckpoint,
    open_model_checkpoint,
)
from splendor_ai.training.contracts import MODEL_CHECKPOINT_KINDS, resolve_training_settings
from splendor_ai.training.reference_entropy import open_entropy_reference


_LOOP_CONTRACT = "sml-self-play-loop-v10"
_ARENA_MODES = {"gate", "monitor"}
_LOOP_FIELDS = {
    "contract",
    "initial_incumbent",
    "game",
    "max_game_plies",
    "loop_seed",
    "generation_bound",
    "self_play",
    "replay_window_generations",
    "supervised_anchor",
    "challenger_training",
    "arena",
}


@dataclass(frozen=True)
class ResolvedLoop:
    definition: Mapping[str, Any]
    identity: str
    generation_bound: int
    initial_actor: PublishedActor
    initial_checkpoint: LearnerCheckpoint | WeightsCheckpoint
    supervised_anchor: SupervisedSource | None
    self_play_starts: StartStateSet | None
    arena_starts: StartStateSet | None


def _compatible_source(
    source: PVSource, game: Mapping[str, Any], max_game_plies: int
) -> None:
    manifest = source.manifest
    expected = {
        "game_contract": game["game_contract"],
        "max_game_plies": max_game_plies,
        "catalog": game["catalog"],
        "candidate_contract": game["candidate_contract"],
        "policy_target_contract": POLICY_TARGET_CONTRACT,
        "value_target_contract": VALUE_TARGET_CONTRACT,
    }
    if any(manifest[field] != value for field, value in expected.items()):
        raise ValueError("loop PV source is incompatible")


def _resolve_supplied(
    source: Mapping[str, Any],
    game: Mapping[str, Any],
    max_game_plies: int,
    artifact_locations: Mapping[str, str | Path],
) -> tuple[dict[str, Any], StartStateSet | None]:
    resolved = resolve_start_source(source)
    locator = (
        None
        if resolved["kind"] == "initial_setup"
        else locate(resolved["artifact"], artifact_locations)
    )
    states = resolve_supplied_states(
        resolved,
        locator,
        expected={
            "game_contract": game["game_contract"],
            "max_game_plies": max_game_plies,
            "catalog": game["catalog"],
            "candidate_contract": game["candidate_contract"],
        },
    )
    return resolved, states


def _coordinates(
    states: StartStateSet | None,
    root: int,
    count: int,
    *,
    arena: bool,
) -> np.ndarray:
    if states is None:
        return _start_coordinates(root, "setup", 0, count)
    domain = "arena-start" if arena else "group-start"
    return _start_coordinates(root, domain, 0, count, states.state_count)


def generation_seeds(loop_seed: int | str, generation: int) -> tuple[int, int, int]:
    generation_root = derive64(int(loop_seed), "loop-generation", [generation])
    return (
        generation_root,
        derive64(generation_root, "self-play"),
        derive64(generation_root, "arena"),
    )


def challenger_training_settings(resolved: ResolvedLoop, generation: int) -> dict[str, Any]:
    """One generation's challenger training settings.

    The batch order derives from the generation root, so successive fits draw independent
    orders even when their replay windows hold nearly equal row counts.
    """
    loop = resolved.definition
    settings = loop["challenger_training"]
    generation_root = generation_seeds(loop["loop_seed"], generation)[0]
    return {
        **settings,
        "optimization": {
            **settings["optimization"],
            "sample_order_seed": derive64(generation_root, "challenger-training"),
        },
    }


def self_play_request(
    resolved: ResolvedLoop, generation: int, generator: Mapping[str, str]
) -> dict[str, Any]:
    """The incumbent's self-play generation request for one generation."""
    loop = resolved.definition
    return {
        "contract": SELF_PLAY_REQUEST_CONTRACT,
        "max_game_plies": loop["max_game_plies"],
        "start_source": loop["self_play"]["start_source"],
        "execution_root": generation_seeds(loop["loop_seed"], generation)[1],
        "group_count": int(loop["self_play"]["group_budget"]),
        "generator": generator,
        "search": loop["self_play"]["search"],
        "playout_cap": loop["self_play"]["playout_cap"],
        "loop": {"identity": resolved.identity, "generation_index": generation},
    }


def arena_request(resolved: ResolvedLoop, generation: int) -> dict[str, Any]:
    """The frozen paired arena request of one generation, gate or monitor."""
    loop = resolved.definition
    return {
        "max_game_plies": loop["max_game_plies"],
        "start_source": loop["arena"]["start_source"],
        "search": loop["arena"]["policy_search"],
        "arena_root": generation_seeds(loop["loop_seed"], generation)[2],
        "pair_count": int(loop["arena"]["pair_count"]),
    }


def _preflight(resolved: ResolvedLoop) -> None:
    loop = resolved.definition
    bound = resolved.generation_bound
    loop_seed = loop["loop_seed"]
    group_budget = int(loop["self_play"]["group_budget"])
    pair_count = int(loop["arena"]["pair_count"])
    self_schedules = np.empty((bound, group_budget), dtype=np.uint64)
    same_source = (
        canonical_json_bytes(loop["self_play"]["start_source"])
        == canonical_json_bytes(loop["arena"]["start_source"])
    )
    arena_schedules = np.empty((bound, pair_count), dtype=np.uint64) if same_source else None
    for generation in range(bound):
        _, self_root, arena_root = generation_seeds(loop_seed, generation)
        self_schedules[generation] = _coordinates(
            resolved.self_play_starts, self_root, group_budget, arena=False
        )
        if arena_schedules is not None:
            arena_schedules[generation] = _coordinates(
                resolved.arena_starts, arena_root, pair_count, arena=True
            )
    if arena_schedules is not None and np.intersect1d(self_schedules, arena_schedules).size:
        raise ValueError("loop self-play and arena schedules reuse a start address")

    anchor_source: Mapping[str, Any] | None = None
    anchor_coordinates = np.empty(0, dtype=np.uint64)
    if resolved.supervised_anchor is not None:
        anchor = resolved.supervised_anchor
        anchor_source = anchor.manifest["start_source"]
        anchor_episodes = anchor.episodes.select(
            ["orientation", "start_coordinate"]
        ).combine_chunks()
        orientation = np.asarray(
            anchor_episodes["orientation"].to_numpy(zero_copy_only=False)
        )
        start_coordinate = np.asarray(
            anchor_episodes["start_coordinate"].to_numpy(zero_copy_only=False)
        )
        anchor_coordinates = start_coordinate[orientation == 0]
    split = loop["challenger_training"]["preparation"]["split"]
    weights = [
        split["train_weight"],
        split["validation_weight"],
        split["test_weight"],
    ]
    width = loop["replay_window_generations"]

    anchor_counts_array = (
        np.bincount(assign_groups(split, None, anchor_source, anchor_coordinates), minlength=3)
        if anchor_source is not None else np.zeros(3, dtype=np.int64)
    )
    # Assign the whole schedule once; repeated supplied starts share the hash, but
    # every occurrence still counts toward its generation and replay window.
    codes = assign_groups(
        split, None, loop["self_play"]["start_source"], self_schedules
    )
    generation_counts = np.stack([np.bincount(row, minlength=3) for row in codes])
    window_sums = np.zeros((bound + 1, 3), dtype=np.int64)
    np.cumsum(generation_counts, axis=0, out=window_sums[1:])
    for generation in range(bound):
        first = max(0, generation - width + 1)
        counts = window_sums[generation + 1] - window_sums[first] + anchor_counts_array
        for code, weight in enumerate(weights):
            if weight > 0 and counts[code] == 0:
                raise ValueError(f"generation {generation} has an empty enabled split")


def resolve_loop(
    raw: Mapping[str, Any],
    artifact_locations: Mapping[str, str | Path],
) -> ResolvedLoop:
    """Resolve all loop inputs, verify compatibility, and preflight the bound."""
    closed(raw, _LOOP_FIELDS, "self-play loop")
    if raw["contract"] != _LOOP_CONTRACT:
        raise ValueError("unsupported self-play loop contract")

    initial = raw["initial_incumbent"]
    closed(initial, {"actor", "checkpoint"}, "initial incumbent")
    actor_ref = artifact_ref(initial["actor"], ACTOR_KINDS, "initial incumbent actor")
    checkpoint_ref = artifact_ref(
        initial["checkpoint"], MODEL_CHECKPOINT_KINDS, "initial incumbent checkpoint"
    )
    actor = located_actor(actor_ref, locate(actor_ref, artifact_locations), "initial incumbent")
    initial_checkpoint = open_model_checkpoint(locate(checkpoint_ref, artifact_locations))
    if (
        initial_checkpoint.artifact_ref != checkpoint_ref
        or actor.manifest["source_checkpoint"] != checkpoint_ref
        or actor.model_config != initial_checkpoint.model_config
    ):
        raise ValueError("initial incumbent actor and checkpoint are incompatible")

    raw_game = raw["game"]
    closed(
        raw_game,
        {"game_contract", "catalog", "candidate_contract"},
        "loop game",
    )
    game = {
        "game_contract": GAME_CONTRACT,
        "catalog": {"contract": CATALOG_CONTRACT, "payload_sha256": CATALOG_SHA256},
        "candidate_contract": STAGED_ACTION_CONTRACT,
    }
    if raw_game != game:
        raise ValueError("loop game contracts are incompatible")
    max_game_plies = uint(raw["max_game_plies"], 32, "max_game_plies", positive=True)

    self_play = raw["self_play"]
    closed(
        self_play,
        {"start_source", "group_budget", "search", "playout_cap"}
        | (
            {"cap_halt_share"}
            if isinstance(self_play, Mapping) and "cap_halt_share" in self_play
            else set()
        ),
        "loop self-play",
    )
    self_start, self_states = _resolve_supplied(
        self_play["start_source"], game, max_game_plies, artifact_locations
    )
    self_search = resolve_search(self_play["search"])
    resolved_self_play = {
        "start_source": self_start,
        "group_budget": str(
            json_uint(self_play["group_budget"], 64, "group_budget", positive=True)
        ),
        "search": self_search,
        "playout_cap": resolve_playout_cap(self_play["playout_cap"], self_search),
    }
    if "cap_halt_share" in self_play:
        cap_halt_share = finite(self_play["cap_halt_share"], "cap_halt_share")
        if not 0.0 <= cap_halt_share <= 1.0:
            raise ValueError("cap_halt_share must lie in [0, 1]")
        resolved_self_play["cap_halt_share"] = cap_halt_share

    anchor = None
    anchor_ref = None
    if raw["supervised_anchor"] is not None:
        anchor_ref = artifact_ref(
            raw["supervised_anchor"], SUPERVISED_ARTIFACT_CONTRACT, "supervised anchor"
        )
        opened_anchor = open_pv_source(locate(anchor_ref, artifact_locations))
        if (
            not isinstance(opened_anchor, SupervisedSource)
            or opened_anchor.artifact_ref != anchor_ref
        ):
            raise ValueError("supervised anchor locator is incorrect")
        _compatible_source(opened_anchor, game, max_game_plies)
        anchor = opened_anchor

    training = raw["challenger_training"]
    if not isinstance(training, Mapping) or not isinstance(
        training.get("optimization"), Mapping
    ):
        raise ValueError("challenger_training optimization must be an object")
    if "sample_order_seed" in training["optimization"]:
        raise ValueError(
            "loop challenger sample order derives from each generation root; "
            "remove optimization.sample_order_seed"
        )
    resolved_training = resolve_training_settings(
        {
            **training,
            "optimization": {**training["optimization"], "sample_order_seed": 0},
        }
    )
    del resolved_training["optimization"]["sample_order_seed"]
    if resolved_training["model"]["resolved_config"] != initial_checkpoint.model_config:
        raise ValueError("challenger model is incompatible with the incumbent")
    # Every eligible replay row trains; the preflight's nonempty-split guarantee
    # counts scheduled groups, which a sampling recipe could empty.
    if resolved_training["preparation"]["sampling"] is not None:
        raise ValueError("loop challenger preparation must not sample its replay")
    policy_target = resolved_training["preparation"]["policy_target_contract"]
    if policy_target_contract(policy_target) in SELF_PLAY_POLICY_TARGET_CONTRACTS and (
        anchor is not None
    ):
        raise ValueError("visit-derived policy targets require self-play sources only")
    if not isinstance(policy_target, str):
        # A softened target's frozen reference must be located before any collection.
        open_entropy_reference(policy_target["reference"], artifact_locations)

    arena = raw["arena"]
    closed(
        arena,
        {"mode", "start_source", "policy_search", "pair_count", "gate"},
        "loop arena",
    )
    if arena["mode"] not in _ARENA_MODES:
        raise ValueError("loop arena mode must be gate or monitor")
    arena_start, arena_states = _resolve_supplied(
        arena["start_source"], game, max_game_plies, artifact_locations
    )
    pair_count = json_uint(arena["pair_count"], 64, "pair_count", positive=True)
    minimum_pairs = (
        PROMOTION_MINIMUM_PAIRS if arena["mode"] == "gate" else MONITOR_MINIMUM_PAIRS
    )
    if pair_count < minimum_pairs:
        raise ValueError(
            f"{arena['mode']} arena pair_count must be at least {minimum_pairs}"
        )
    gate = arena["gate"]
    closed(gate, {"contract", "alpha"}, "promotion gate")
    alpha = finite(gate["alpha"], "alpha")
    if gate["contract"] != PROMOTION_GATE_CONTRACT or not 0 < alpha <= 0.05:
        raise ValueError("promotion gate is invalid")
    generation_bound = json_uint(
        raw["generation_bound"], 32, "generation_bound", positive=True
    )
    resolved_arena_search = resolve_search(arena["policy_search"])
    if resolved_arena_search["contract"] != resolved_self_play["search"]["contract"]:
        raise ValueError("loop self-play and arena must use the same search algorithm")
    require_deterministic_puct(resolved_arena_search)
    definition = {
        "contract": _LOOP_CONTRACT,
        "initial_incumbent": {"actor": actor_ref, "checkpoint": checkpoint_ref},
        "game": game,
        "max_game_plies": max_game_plies,
        "loop_seed": str(json_uint(raw["loop_seed"], 64, "loop_seed")),
        "self_play": resolved_self_play,
        "replay_window_generations": json_uint(
            raw["replay_window_generations"],
            32,
            "replay_window_generations",
            positive=True,
        ),
        "supervised_anchor": anchor_ref,
        "challenger_training": resolved_training,
        "arena": {
            "mode": arena["mode"],
            "start_source": arena_start,
            "policy_search": resolved_arena_search,
            "pair_count": str(pair_count),
            "gate": {
                "contract": PROMOTION_GATE_CONTRACT,
                "alpha": alpha,
            },
        },
    }
    result = ResolvedLoop(
        definition=definition,
        identity=sha256_bytes(canonical_json_bytes(definition)),
        generation_bound=generation_bound,
        initial_actor=actor,
        initial_checkpoint=initial_checkpoint,
        supervised_anchor=anchor,
        self_play_starts=self_states,
        arena_starts=arena_states,
    )
    _preflight(result)
    return result


__all__ = [
    "ResolvedLoop",
    "arena_request",
    "challenger_training_settings",
    "generation_seeds",
    "resolve_loop",
    "self_play_request",
]
