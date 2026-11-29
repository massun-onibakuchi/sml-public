"""Generate, publish, and reopen search self-play PV source artifacts."""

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
from splendor_ai.policies.search import resolve_playout_cap, resolve_search
from splendor_ai.starts.states import (
    StartStateSet,
    resolve_supplied_states,
    selected_start_arguments,
)


SELF_PLAY_REQUEST_CONTRACT = "sml-self-play-generation-v3"
SELF_PLAY_ARTIFACT_CONTRACT = "sml-self-play-pv-data-v9"
SELF_PLAY_EPISODE_SCHEMA_ID = "sml-self-play-pv-episodes-v2"
SELF_PLAY_DECISION_SCHEMA_ID = "sml-self-play-pv-decisions-v9"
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
class SelfPlaySource:
    root: Path
    manifest: Mapping[str, Any]
    episodes: pa.Table
    decision_parts: tuple[Path, ...]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": self.manifest["artifact_contract"],
            "payload_sha256": self.manifest["payload_sha256"],
        }

    @property
    def playout_capped(self) -> bool:
        """Whether some searched decisions were fast searches that carry no target."""
        return self.manifest["source"]["playout_cap"] is not None

    @property
    def termination_counts(self) -> dict[str, str]:
        return _termination_counts(self.episodes)


# Episodes advanced in lockstep by default. Wide enough that ordinary decision batches
# amortize per-call inference overhead; execution-only, so it never enters provenance.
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


def _resolve_request(request: Mapping[str, Any]) -> dict[str, Any]:
    closed(request, _REQUEST_FIELDS, "self-play generation request")
    if request["contract"] != SELF_PLAY_REQUEST_CONTRACT:
        raise ValueError("unsupported self-play generation contract")
    generator = artifact_ref(request["generator"], ACTOR_KINDS, "generator")
    search = resolve_search(request["search"])
    return {
        "max_game_plies": uint(
            request["max_game_plies"], 32, "max_game_plies", positive=True
        ),
        "start_source": resolve_start_source(request["start_source"]),
        "execution_root": json_uint(request["execution_root"], 64, "execution_root"),
        "group_count": json_uint(
            request["group_count"], 64, "group_count", positive=True
        ),
        "generator": generator,
        "search": search,
        "playout_cap": resolve_playout_cap(request["playout_cap"], search),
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
) -> SelfPlaySource:
    """Run native search with the `generator` actor, of any family, in both seats and
    atomically publish one immutable self-play source.

    Each parallel worker advances up to `concurrent_games` episodes in lockstep. Both are
    execution settings: they never change seed addressing, resolved search settings, row
    order, or provenance, and are never recorded in the published manifest. This is not a
    claim of byte-identical output across execution topologies; see the search spec's
    multi-root batching contract. `parallel_workers=None` selects physical cores capped
    at 32, or at 4 when the generator runs on a GPU provider.
    """
    resolved = _resolve_request(request)
    actor = located_actor(resolved["generator"], generator, "generator")
    if actor.policy_law != "leaf":
        # Native search self-play reads the leaf law: its sources label the supervised fit.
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

        selected, state_count = selected_start_arguments(
            supplied, resolved["execution_root"], resolved["group_count"]
        )
        episode_reader, decision_reader = _generate_self_play_arrow(
            str(Path(catalog_path)),
            resolved["max_game_plies"],
            actor.native,
            str(runtime_library()) if actor.uses_onnx_runtime else "",
            resolved["search"],
            resolved["playout_cap"],
            resolved["execution_root"],
            resolved["group_count"],
            selected,
            state_count,
            concurrent_games,
            parallel_workers,
        )
        episode_path = temporary / "episodes/part-00000.parquet"
        decision_path = temporary / "decisions/part-00000.parquet"
        episode_path.parent.mkdir()
        decision_path.parent.mkdir()
        # Native play streams each finished episode's decisions while it runs; the
        # episode table completes with play, so decisions are drained first.
        decision_rows, episode_rows = write_parquet_streaming(
            ((decision_reader, episode_reader),),
            (decision_path, episode_path),
        )

        publish_pv_source_manifest(
            temporary,
            artifact_contract=SELF_PLAY_ARTIFACT_CONTRACT,
            max_game_plies=resolved["max_game_plies"],
            start_source=resolved["start_source"],
            execution_root=resolved["execution_root"],
            group_count=resolved["group_count"],
            episode_schema_id=SELF_PLAY_EPISODE_SCHEMA_ID,
            episode_path=episode_path,
            episode_rows=episode_rows,
            decision_schema_id=SELF_PLAY_DECISION_SCHEMA_ID,
            decision_path=decision_path,
            decision_rows=decision_rows,
            source={
                "kind": "search_self_play",
                "generator": resolved["generator"],
                "search": resolved["search"],
                "playout_cap": resolved["playout_cap"],
                "loop": resolved["loop"],
            },
        )
    return open_self_play_source(destination)


def open_self_play_source(path: str | Path) -> SelfPlaySource:
    """Verify the durable envelope and open a self-play PV source."""
    root, manifest, paths = _verified(path)
    episodes = pa.concat_tables([pq.read_table(part) for part in paths["episodes"]])
    decision_parts = tuple(paths["decisions"])
    return SelfPlaySource(root, manifest, episodes, decision_parts)


def _verify_search_source(source: Any) -> None:
    closed(source, _SOURCE_FIELDS, "self-play source")
    if source["kind"] != "search_self_play":
        raise ValueError("self-play source kind is invalid")
    artifact_ref(source["generator"], ACTOR_KINDS, "generator")
    search = resolve_search(source["search"])
    if (
        search != source["search"]
        or resolve_playout_cap(source["playout_cap"], search) != source["playout_cap"]
        or _resolve_loop(source["loop"]) != source["loop"]
    ):
        raise ValueError("self-play source provenance is not resolved")


def _verified(
    path: str | Path,
) -> tuple[Path, Mapping[str, Any], dict[str, list[Path]]]:
    """Verify a self-play envelope."""
    return verify_pv_envelope(
        path,
        kind="self-play",
        artifact_contract=SELF_PLAY_ARTIFACT_CONTRACT,
        episode_schema_id=SELF_PLAY_EPISODE_SCHEMA_ID,
        decision_schema_id=SELF_PLAY_DECISION_SCHEMA_ID,
        verify_source=_verify_search_source,
    )


__all__ = [
    "SELF_PLAY_ARTIFACT_CONTRACT",
    "SELF_PLAY_DECISION_SCHEMA_ID",
    "SELF_PLAY_EPISODE_SCHEMA_ID",
    "SELF_PLAY_REQUEST_CONTRACT",
    "SelfPlaySource",
    "generate_self_play_source",
    "open_self_play_source",
]
