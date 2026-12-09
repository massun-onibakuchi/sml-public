"""Fork sets: counterfactual starts drawn from recorded initial-setup self-play.

A fork is a recorded game's omniscient MAIN state plus a first choice the generator did not
play there (or none: the recorded state itself, re-played with fresh chance). Self-play from a
fork set (`start_source` kind `forks`) plays each start once per orientation, the first choice
before any search, so the two orientations are two continuations of one counterfactual turn
under their own draws.

`build_fork_sets` picks at most one fork per recorded game, uniformly among its unresolved MAIN
decisions whose public leader prestige lies in a window and that have a contested alternative:
an unplayed candidate holding at least `min_alternative_share` of the noise-cleaned root
visits. The first choice is drawn among those alternatives in proportion to their cleaned
visits. With probability `on_path` a game is instead an on-path restart (no first choice).
Native replay of each game's recorded choices (`_fork_starts_arrow`) reconstructs the worlds
and checks every replayed observation against the recorded one; a decision the search proved
(`root_resolved`, including immediate wins) is never a fork. Sets hold `set_size` forks each,
in source order; each set's provenance (`forks-<index>.provenance.parquet`) names the source
chunk, game, decision, leader prestige, first choice and its visit share.

    python -m splendor_ai.sources.forks --sources CHUNK... --output DIR --seed 1 \\
        [--min-leader 7 --max-leader 11 --min-alternative-share .08 --on-path 0 --set-size 1024]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from splendor_ai.bindings import PLAYER_COUNT, STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _fork_starts_arrow
from splendor_ai.bindings.columns import Segments
from splendor_ai.sources.self_play import open_self_play_source
from splendor_ai.starts.states import StartStateSet, import_start_state_set, open_start_state_set

_DECISION_COLUMNS = ["group_id", "orientation", "decision_ordinal", "observation", "decision_phase",
                     "candidate_count", "root_resolved", "selected_action_key", "candidate_keys",
                     "visit_counts", "noise_visit_counts"]


def _alternatives(decisions: pa.Table, floor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flat candidate offsets, contested alternatives' cleaned visits (unplayed, share >= `floor`;
    else 0) and shares.
    """
    keys = decisions["candidate_keys"].combine_chunks()
    segments = Segments(keys.offsets.to_numpy())
    visits = decisions["visit_counts"].combine_chunks().flatten().to_numpy().astype(np.int64)
    noise = decisions["noise_visit_counts"].combine_chunks().flatten().to_numpy().astype(np.int64)
    clean = np.maximum(visits - noise, 0)
    segment = segments.owner
    selected = pc.take(decisions["selected_action_key"].combine_chunks(), pa.array(segment))
    played = pc.equal(keys.flatten(), selected).to_numpy(zero_copy_only=False)
    total = segments.sum(clean)[segment]
    share = clean / np.maximum(total, 1)
    weight = np.where(~played & (clean > 0) & (share >= floor), clean, 0)
    return segments.offsets, weight, share


def _leader_prestige(decisions: pa.Table) -> np.ndarray:
    players = decisions["observation"].combine_chunks().field("players")
    prestige = pc.list_flatten(players).field("prestige").to_numpy().astype(np.int64)
    return Segments(players.offsets.to_numpy()).max(prestige)


def _episode_starts(episodes: pa.Table, games: int) -> tuple[np.ndarray, np.ndarray]:
    episode_game = (
        episodes["group_id"].to_numpy().astype(np.int64) * PLAYER_COUNT
        + episodes["orientation"].to_numpy()
    )
    start = np.zeros(games, np.uint64)
    seed = np.zeros(games, np.uint64)
    start[episode_game] = episodes["start_coordinate"].to_numpy()
    seed[episode_game] = episodes["episode_seed"].to_numpy()
    return start, seed


def _select_forks(
    chunk, source_name: str, *, min_leader: int, max_leader: int, min_alternative_share: float,
    on_path: float, rng: np.random.Generator,
) -> tuple[pa.Table, pa.Table]:
    """One recorded chunk's fork-source rows (sml-fork-source-v1) and its forks' provenance."""
    if chunk.manifest["start_source"] != {"kind": "initial_setup"}:
        raise ValueError(f"{source_name}: forks replay initial-setup games only")
    decisions = pa.concat_tables(pq.read_table(p, columns=_DECISION_COLUMNS) for p in chunk.decision_parts)
    episodes = chunk.episodes
    game = (
        decisions["group_id"].to_numpy().astype(np.int64) * PLAYER_COUNT
        + decisions["orientation"].to_numpy()
    )
    ordinal = decisions["decision_ordinal"].to_numpy().astype(np.int64)
    games = int(episodes["group_id"].to_numpy().max() + 1) * PLAYER_COUNT
    leader = _leader_prestige(decisions)
    offsets, weight, share = _alternatives(decisions, min_alternative_share)
    contested = Segments(offsets).sum(weight) > 0
    restart = (rng.random(games) < on_path)[game]
    candidate = ((decisions["decision_phase"].to_numpy() == 0)
                 & (decisions["candidate_count"].to_numpy() > 1)
                 & ~decisions["root_resolved"].to_numpy(zero_copy_only=False)
                 & (leader >= min_leader) & (leader <= max_leader)
                 & (restart | contested))
    # One fork per game, uniform over its candidate decisions.
    order = np.lexsort((rng.random(len(game)), ~candidate, game))
    head = np.ones(len(order), bool)
    head[1:] = game[order][1:] != game[order][:-1]
    chosen = np.sort(order[head & candidate[order]])
    keys = decisions["candidate_keys"].combine_chunks().flatten()
    position = np.zeros(len(chosen), np.int64)
    for index, decision in enumerate(chosen):
        if not restart[decision]:
            begin, end = offsets[decision], offsets[decision + 1]
            w = weight[begin:end]
            position[index] = begin + rng.choice(len(w), p=w / w.sum())
    alternative = pc.take(keys, pa.array(position))
    first_choice = pc.if_else(pa.array(restart[chosen]), pa.scalar(None, pa.string()), alternative)
    fork_ordinal = np.full(games, -1, np.int64)
    fork_ordinal[game[chosen]] = ordinal[chosen]
    choice_index = np.full(games, -1, np.int64)
    choice_index[game[chosen]] = np.arange(len(chosen))
    replay_rows = np.flatnonzero(ordinal <= fork_ordinal[game])
    replay_rows = replay_rows[np.lexsort((ordinal[replay_rows], game[replay_rows]))]
    rows = decisions.take(pa.array(replay_rows))
    row_game = game[replay_rows]
    start, seed = _episode_starts(episodes, games)
    fork = ordinal[replay_rows] == fork_ordinal[row_game]
    row_choice = pc.take(first_choice, pa.array(np.where(fork, choice_index[row_game], 0)))
    source_rows = pa.table({
        "episode": pa.array(row_game.astype(np.uint64)),
        "start_coordinate": pa.array(start[row_game]),
        "episode_seed": pa.array(seed[row_game]),
        "observation": rows["observation"],
        "selected_action_key": rows["selected_action_key"],
        "fork": pa.array(fork),
        "first_choice": pc.if_else(pa.array(fork), row_choice, pa.scalar(None, pa.string())),
    })
    provenance = pa.table({
        "source": pa.array([source_name] * len(chosen), pa.string()),
        "group_id": decisions["group_id"].take(pa.array(chosen)),
        "orientation": decisions["orientation"].take(pa.array(chosen)),
        "decision_ordinal": decisions["decision_ordinal"].take(pa.array(chosen)),
        "leader_prestige": pa.array(leader[chosen].astype(np.uint16)),
        "first_choice": first_choice,
        "alternative_share": pa.array(np.where(restart[chosen], np.nan, share[position])),
    })
    return source_rows, provenance


def _fork_source_schema(observation: pa.Field) -> pa.Schema:
    return pa.schema([
        pa.field("episode", pa.uint64(), False), pa.field("start_coordinate", pa.uint64(), False),
        pa.field("episode_seed", pa.uint64(), False), observation,
        pa.field("selected_action_key", pa.string(), False), pa.field("fork", pa.bool_(), False),
        pa.field("first_choice", pa.string(), True)])


def recorded_states(source: Path, marked: np.ndarray, *, max_game_plies: int | None = None,
                    catalog_path: str | Path = STANDARD_CATALOG) -> pa.Table:
    """Omniscient states of one chunk's marked decisions (`[decisions]` bool, source order): each
    game replayed natively up to its last marked decision and checked against its recorded
    observations. One row per marked decision, in source order.
    """
    chunk = open_self_play_source(source)
    if chunk.manifest["start_source"] != {"kind": "initial_setup"}:
        raise ValueError(f"{source}: recorded states replay initial-setup games only")
    plies = int(chunk.manifest["max_game_plies"]) if max_game_plies is None else max_game_plies
    columns = ["group_id", "orientation", "decision_ordinal", "observation", "selected_action_key"]
    decisions = pa.concat_tables(pq.read_table(p, columns=columns) for p in chunk.decision_parts)
    game = (
        decisions["group_id"].to_numpy().astype(np.int64) * PLAYER_COUNT
        + decisions["orientation"].to_numpy()
    )
    ordinal = decisions["decision_ordinal"].to_numpy().astype(np.int64)
    marked = np.asarray(marked, bool)
    if marked.shape != game.shape or not marked.any():
        raise ValueError(f"{source}: marks must select at least one of the chunk's {len(game)} decisions")
    if np.any(np.diff(game) < 0) or np.any((np.diff(game) == 0) & (np.diff(ordinal) <= 0)):
        raise ValueError(f"{source}: decisions are not in game and ordinal order")
    games = max(int(game.max()) + 1, int(chunk.episodes["group_id"].to_numpy().max() + 1) * PLAYER_COUNT)
    last = np.full(games, -1, np.int64)
    np.maximum.at(last, game[marked], ordinal[marked])
    replayed = np.flatnonzero(ordinal <= last[game])
    row_game = game[replayed]
    start, seed = _episode_starts(chunk.episodes, games)
    rows = decisions.take(pa.array(replayed))
    table = pa.table({
        "episode": pa.array(row_game.astype(np.uint64)),
        "start_coordinate": pa.array(start[row_game]),
        "episode_seed": pa.array(seed[row_game]),
        "observation": rows["observation"],
        "selected_action_key": rows["selected_action_key"],
        "fork": pa.array(marked[replayed]),
        "first_choice": pa.nulls(len(replayed), pa.string()),
    })
    schema = _fork_source_schema(table.schema.field("observation").with_nullable(False))
    reader = pa.RecordBatchReader.from_batches(schema, table.cast(schema).to_batches(max_chunksize=4096))
    states = _fork_starts_arrow(str(catalog_path), plies, reader).read_all()
    if states.num_rows != int(marked.sum()):
        raise ValueError(f"{source}: replayed {states.num_rows} states for {int(marked.sum())} marked decisions")
    return states


def build_fork_sets(sources: list[Path], output: Path, *, seed: int, min_leader: int = 7,
                    max_leader: int = 11, min_alternative_share: float = 0.08, on_path: float = 0.0,
                    set_size: int = 1024, max_game_plies: int | None = None,
                    catalog_path: str | Path = STANDARD_CATALOG) -> list[StartStateSet]:
    """Fork sets `forks-<index>` of `set_size`; complete sets are reused."""
    output.mkdir(parents=True, exist_ok=True)
    starts, provenance = [], []
    plies_seen: set[int] = set()
    for ordinal, source in enumerate(sources):
        chunk = open_self_play_source(source)
        plies = int(chunk.manifest["max_game_plies"]) if max_game_plies is None else max_game_plies
        plies_seen.add(plies)
        rows, origin = _select_forks(
            chunk, source.name, min_leader=min_leader, max_leader=max_leader,
            min_alternative_share=min_alternative_share, on_path=on_path,
            rng=np.random.default_rng([seed, ordinal]),
        )
        if origin.num_rows == 0:
            continue
        schema = _fork_source_schema(rows.schema.field("observation").with_nullable(False))
        reader = pa.RecordBatchReader.from_batches(schema, rows.cast(schema).to_batches())
        starts.append(_fork_starts_arrow(str(catalog_path), plies, reader).read_all())
        provenance.append(origin)
    if not starts:
        raise ValueError("no recorded game has a fork in the window")
    if len(plies_seen) != 1:
        raise ValueError("fork sources must share max_game_plies")
    (published_plies,) = plies_seen
    starts_table, origin_table = pa.concat_tables(starts), pa.concat_tables(provenance)
    sets = []
    for index, begin in enumerate(range(0, starts_table.num_rows, set_size)):
        destination = output / f"forks-{index:03d}"
        if (destination / "manifest.json").exists():
            sets.append(open_start_state_set(destination))
            continue
        part = starts_table.slice(begin, set_size)
        part = part.set_column(
            0,
            part.schema.field("start_coordinate"),
            pa.array(np.arange(part.num_rows, dtype=np.uint64)),
        )
        published = import_start_state_set(
            part, published_plies, destination, validated=True
        )
        pq.write_table(
            origin_table.slice(begin, set_size),
            output / f"forks-{index:03d}.provenance.parquet",
        )
        sets.append(published)
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m splendor_ai.sources.forks", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--min-leader", type=int, default=7)
    parser.add_argument("--max-leader", type=int, default=11)
    parser.add_argument("--min-alternative-share", type=float, default=0.08)
    parser.add_argument("--on-path", type=float, default=0.0)
    parser.add_argument("--set-size", type=int, default=1024)
    args = parser.parse_args()
    sets = build_fork_sets(sorted(args.sources), args.output, seed=args.seed, min_leader=args.min_leader,
                           max_leader=args.max_leader, min_alternative_share=args.min_alternative_share,
                           on_path=args.on_path, set_size=args.set_size)
    print(json.dumps({"sets": len(sets), "forks": sum(s.state_count for s in sets)}))


if __name__ == "__main__":
    main()
