"""Generate, publish and reopen search self-play PV sources."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from splendor_ai.actors.published import PublishedActor, actors_use_gpu, located_actor
from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _generate_self_play_arrow
from splendor_ai.artifacts.identity import ManifestArtifact
from splendor_ai.artifacts.kinds import ACTOR_KINDS
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.artifacts.scalars import (
    artifact_ref,
    closed,
    json_uint,
    sha256_digest,
    uint,
)
from splendor_ai.artifacts.parquet import write_parquet_streaming
from splendor_ai.bindings.execution import default_parallel_workers, execution_settings
from splendor_ai.starts.states import resolve_start_source
from splendor_ai.sources.envelope import (
    publish_pv_source_manifest,
    verify_pv_envelope,
)
from splendor_ai.policies.search import resolve_playout_cap, resolve_search, resolve_search_belief
from splendor_ai.starts.states import (
    StartStateSet,
    resolve_supplied_states,
    selected_start_arguments,
)


SELF_PLAY_REQUEST_CONTRACT = "sml-self-play-generation-v3"
SELF_PLAY_ARTIFACT_CONTRACT = "sml-self-play-pv-data-v9"
_SELF_PLAY_EPISODE_SCHEMA_ID = "sml-self-play-pv-episodes-v2"
_SELF_PLAY_DECISION_SCHEMA_ID = "sml-self-play-pv-decisions-v9"
# Only believing generations (docs/specs/search.md#belief-tracking) spell `belief`.
_SOURCE_FIELDS = {"kind", "generator", "search", "playout_cap", "loop"}


_REQUEST_FIELDS = {
    "contract",
    "max_game_plies",
    "start_source",
    "execution_root",
    "group_count",
    "generator",
    "search",
    "playout_cap",
    "loop",
}


@dataclass(frozen=True)
class SelfPlaySource(ManifestArtifact):
    episodes: pa.Table
    decision_parts: tuple[Path, ...]

    @property
    def playout_capped(self) -> bool:
        """Whether some searched decisions were target-free fast searches."""
        return self.manifest["source"]["playout_cap"] is not None

    @property
    def termination_counts(self) -> dict[str, str]:
        return _termination_counts(self.episodes)


# Wide enough to amortize inference overhead; execution-only.
DEFAULT_CONCURRENT_GAMES = 128


def _resolve_loop(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    closed(raw, {"identity", "generation_index"}, "self-play loop provenance")
    sha256_digest(raw["identity"], "self-play loop identity")
    return {
        "identity": raw["identity"],
        "generation_index": uint(raw["generation_index"], 32, "generation_index"),
    }


def _optional_belief(raw: Any, fields: set[str], name: str) -> dict[str, float] | None:
    """Check closed members; return the resolved belief."""
    believes = isinstance(raw, Mapping) and "belief" in raw
    closed(raw, fields | ({"belief"} if believes else set()), name)
    return resolve_search_belief(raw["belief"]) if believes else None


def _resolve_request(request: Mapping[str, Any]) -> dict[str, Any]:
    belief = _optional_belief(request, _REQUEST_FIELDS, "self-play generation request")
    if request["contract"] != SELF_PLAY_REQUEST_CONTRACT:
        raise ValueError("unsupported self-play generation contract")
    generator = artifact_ref(request["generator"], ACTOR_KINDS, "generator")
    search = resolve_search(request["search"])
    return {
        "max_game_plies": uint(
            request["max_game_plies"], 32, "max_game_plies", positive=True
        ),
        "start_source": resolve_start_source(request["start_source"], forks=True),
        "execution_root": json_uint(request["execution_root"], 64, "execution_root"),
        "group_count": json_uint(
            request["group_count"], 64, "group_count", positive=True
        ),
        "generator": generator,
        "search": search,
        "playout_cap": resolve_playout_cap(request["playout_cap"], search),
        "belief": belief,
        "loop": _resolve_loop(request["loop"]),
    }


def _termination_counts(episodes: pa.Table) -> dict[str, str]:
    reasons = episodes["terminal_reason"].to_numpy(zero_copy_only=False)
    counts = np.bincount(reasons.astype(np.int64), minlength=2)
    return {
        "target_score_equal_turns": str(int(counts[0])),
        "max_game_plies": str(int(counts[1])),
    }


def generate_self_play_source(
    request: Mapping[str, Any],
    generator: str | Path | PublishedActor,
    output_path: str | Path,
    *,
    start_states: str | Path | StartStateSet | None = None,
    catalog_path: str | Path = STANDARD_CATALOG,
    concurrent_games: int = DEFAULT_CONCURRENT_GAMES,
    parallel_workers: int | None = None,
    defer_world_policy: bool = False,
) -> SelfPlaySource:
    """Search-play `generator` natively in both seats; atomically publish one immutable source.
    Execution settings (workers, concurrency, world-policy batching) never change seeds, search settings,
    row order or provenance; `parallel_workers=None`: physical cores capped at 32, or 4 on GPU.
    """
    resolved = _resolve_request(request)
    actor = located_actor(resolved["generator"], generator, "generator")
    if actor.policy_law != "leaf":
        # Native search self-play reads the leaf law.
        raise ValueError("search self-play generates with leaf-law actors only")
    if parallel_workers is None:
        parallel_workers = default_parallel_workers(actors_use_gpu([actor]))
    execution_settings(concurrent_games, parallel_workers)
    supplied = resolve_supplied_states(
        resolved["start_source"],
        start_states,
        expected={"max_game_plies": resolved["max_game_plies"]},
    )
    destination = Path(output_path).absolute()
    with atomic_output(destination, "artifact") as temporary:
        from splendor_ai.bindings.onnx_runtime import runtime_library

        domain = "fork-start" if resolved["start_source"]["kind"] == "forks" else "group-start"
        selected, state_count = selected_start_arguments(
            supplied, resolved["execution_root"], resolved["group_count"], domain=domain
        )
        episode_reader, decision_reader = _generate_self_play_arrow(
            str(Path(catalog_path)),
            resolved["max_game_plies"],
            actor.native,
            str(runtime_library()) if actor.uses_onnx_runtime else "",
            resolved["search"],
            resolved["playout_cap"],
            resolved["belief"],
            resolved["execution_root"],
            resolved["group_count"],
            selected,
            state_count,
            domain,
            concurrent_games,
            parallel_workers,
            defer_world_policy,
        )
        episode_path = temporary / "episodes/part-00000.parquet"
        decision_path = temporary / "decisions/part-00000.parquet"
        episode_path.parent.mkdir()
        decision_path.parent.mkdir()
        # Episodes complete with play: drain decisions first.
        decision_rows, episode_rows = write_parquet_streaming(
            ((decision_reader, episode_reader),),
            (decision_path, episode_path),
        )

        manifest = publish_pv_source_manifest(
            temporary,
            artifact_contract=SELF_PLAY_ARTIFACT_CONTRACT,
            max_game_plies=resolved["max_game_plies"],
            start_source=resolved["start_source"],
            execution_root=resolved["execution_root"],
            group_count=resolved["group_count"],
            episode_schema_id=_SELF_PLAY_EPISODE_SCHEMA_ID,
            episode_path=episode_path,
            episode_rows=episode_rows,
            decision_schema_id=_SELF_PLAY_DECISION_SCHEMA_ID,
            decision_path=decision_path,
            decision_rows=decision_rows,
            source={
                "kind": "search_self_play",
                "generator": resolved["generator"],
                "search": resolved["search"],
                "playout_cap": resolved["playout_cap"],
                **({} if resolved["belief"] is None else {"belief": resolved["belief"]}),
                "loop": resolved["loop"],
            },
        )
        episodes = pq.read_table(episode_path)
    return SelfPlaySource(
        destination,
        manifest,
        episodes,
        (destination / "decisions/part-00000.parquet",),
    )


def open_self_play_source(path: str | Path) -> SelfPlaySource:
    root, manifest, paths = _verified(path)
    episodes = pa.concat_tables([pq.read_table(part) for part in paths["episodes"]])
    decision_parts = tuple(paths["decisions"])
    return SelfPlaySource(root, manifest, episodes, decision_parts)


def _verify_search_source(source: Any) -> None:
    belief = _optional_belief(source, _SOURCE_FIELDS, "self-play source")
    if source["kind"] != "search_self_play":
        raise ValueError("self-play source kind is invalid")
    artifact_ref(source["generator"], ACTOR_KINDS, "generator")
    search = resolve_search(source["search"])
    if (
        search != source["search"]
        or belief != source.get("belief")
        or resolve_playout_cap(source["playout_cap"], search) != source["playout_cap"]
        or _resolve_loop(source["loop"]) != source["loop"]
    ):
        raise ValueError("self-play source provenance is not resolved")


def _verified(
    path: str | Path,
) -> tuple[Path, Mapping[str, Any], dict[str, list[Path]]]:
    return verify_pv_envelope(
        path,
        kind="self-play",
        artifact_contract=SELF_PLAY_ARTIFACT_CONTRACT,
        episode_schema_id=_SELF_PLAY_EPISODE_SCHEMA_ID,
        decision_schema_id=_SELF_PLAY_DECISION_SCHEMA_ID,
        verify_source=_verify_search_source,
        forks=True,
    )


__all__ = [
    "DEFAULT_CONCURRENT_GAMES",
    "SELF_PLAY_ARTIFACT_CONTRACT",
    "SELF_PLAY_REQUEST_CONTRACT",
    "SelfPlaySource",
    "generate_self_play_source",
    "open_self_play_source",
]
