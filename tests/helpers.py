import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from splendor_ai.bindings import STANDARD_CATALOG as CATALOG
from splendor_ai.eat.config import REFERENCE_ARCHITECTURE
from splendor_ai.preparation.evidence.store import lookup
from splendor_ai.preparation.split import assign_groups, resolve_split
from splendor_ai.eat.layout import PLAYER_COUNT
from splendor_game import NO_FIELD, PRIMARY_FAMILIES, Catalog


def read_decisions(parts: Sequence[Path]) -> pa.Table:
    """A test-sized source's whole decision table in memory."""
    return pa.concat_tables([pq.read_table(part) for part in parts])


def decode_evidence(key: str, codes: np.ndarray) -> np.ndarray:
    """Float32 features of evidence-store `codes`, decoded on the host."""
    table = lookup(key)
    return table[np.arange(table.shape[0]), np.asarray(codes, np.int64)]


# Prepared arrays a window exposes through `batch`: per candidate, flat in row order.
_CANDIDATE_COLUMNS = (
    "candidate_action_tokens",
    "entity_reference_indices",
    "eligible_nobles",
    "policy_targets",
)
CACHE_COLUMNS = (
    "entity_tokens",
    "entity_masks",
    "unknown_cards",
    "decision_context",
    "pool_card_tokens",
    "candidate_offsets",
    *_CANDIDATE_COLUMNS,
    "selected_action_index",
    "wdl_target",
    "root_value",
    "has_root_value",
    "split",
    "source_index",
    "start_coordinate",
    "orientation",
    "decision_ordinal",
)


def cache_column(cache, name: str) -> np.ndarray:
    """Prepared array `name` over every window row, as one cache would have stored it:
    per-row arrays row by row, candidate arrays flat behind `candidate_offsets`."""
    rows = np.arange(int(cache.manifest["row_count"]))
    if name == "candidate_offsets":
        return np.concatenate(([0], np.cumsum(cache.candidate_counts(rows)))).astype(np.uint64)
    if name in _CANDIDATE_COLUMNS or name == "pool_card_tokens":
        return cache.batch(rows)[name]
    return cache.row_values(name, rows)


def cache_columns(cache) -> dict[str, np.ndarray]:
    return {name: cache_column(cache, name) for name in CACHE_COLUMNS}


# Every structural variant of the U evaluator alone and all together.
ARCHITECTURE_VARIANTS = {
    "relation_bias": {**REFERENCE_ARCHITECTURE, "relation_bias": True},
    "player_conditioned_pool": {**REFERENCE_ARCHITECTURE, "unknown_pool": "player_conditioned"},
    "swiglu": {**REFERENCE_ARCHITECTURE, "feed_forward": "swiglu"},
    "attention_gate": {**REFERENCE_ARCHITECTURE, "attention_gate": True},
    "all": {
        "relation_bias": True,
        "unknown_pool": "player_conditioned",
        "feed_forward": "swiglu",
        "attention_gate": True,
    },
}


TRAIN_ONLY_SPLIT = {
    "contract": "sml-group-split-v2",
    "seed": 4,
    "train_weight": 1,
    "validation_weight": 0,
    "test_weight": 0,
}


def teacher(depth: int = 2) -> dict:
    return {
        "contract": "teacher-engine-builder-topk-minimax-v2",
        "max_depth_plies": depth,
        "root_top_k": 4,
        "opponent_top_k": 4,
        "self_continuation_top_k": 4,
        "depth2_opponent_scale": 1.0,
        "depth3_self_weight": 0.5,
        "prior_probability_floor": 1e-12,
        "output_temperature": 1.0,
    }


def three_way_split(source) -> dict:
    coordinates = source.episodes["start_coordinate"].to_pylist()[::2]
    for seed in range(1000):
        candidate = {
            "contract": "sml-group-split-v2",
            "seed": seed,
            "train_weight": 1,
            "validation_weight": 1,
            "test_weight": 1,
        }
        resolved = resolve_split(candidate)
        assigned = set(assign_groups(
            resolved, source.manifest["payload_sha256"], source.manifest["start_source"], coordinates
        ))
        if assigned == {0, 1, 2}:
            return candidate
    raise AssertionError("failed to find a three-way split seed")


def blind_reserve_rows(count: int, seed: int = 7) -> list[dict]:
    """`count` native feature rows of one staged episode whose seats reserve blind while
    they may and otherwise choose at random: the rows hold each seat's own and the
    other seat's concealed reserves, blind reservations of tier summaries, both phases."""
    from splendor_ai.bindings._cppsml import AnalysisEpisode

    episode = AnalysisEpisode(Catalog(CATALOG), PLAYER_COUNT, 120, seed, seed + 1)
    chooser = random.Random(seed)
    rows = []
    while len(rows) < count:
        if episode.is_terminal():
            raise AssertionError("the episode ended before yielding enough decisions")
        rows.append(episode.features())
        choices = episode.choice_table()
        blind = [
            index for index, primary in enumerate(choices["primary"].tolist())
            if primary != NO_FIELD and PRIMARY_FAMILIES[primary] == "reserve_blind"
        ]
        episode.select_index(blind[0] if blind else chooser.randrange(episode.choice_count()))
    return rows


def pack_eat_rows(rows: list[dict]):
    """Pad native feature rows (`AnalysisEpisode.features()`) into one model batch;
    every row of one episode carries the same pool table."""
    import torch

    from splendor_ai.eat.model import EatTensorBatch
    from splendor_ai.eat.layout import (
        CANDIDATE_REFERENCE_WIDTH, CANDIDATE_WIDTH, VISIBLE_NOBLE_COUNT,
    )

    counts = [len(row["candidate_action_tokens"]) for row in rows]
    width = max(counts)

    def stacked(name: str, dtype: torch.dtype) -> torch.Tensor:
        return torch.stack([torch.as_tensor(row[name], dtype=dtype) for row in rows])

    def padded(name: str, fill, dtype: torch.dtype, trailing: int) -> torch.Tensor:
        values = torch.full((len(rows), width, trailing), fill, dtype=dtype)
        for index, (row, count) in enumerate(zip(rows, counts, strict=True)):
            values[index, :count] = torch.as_tensor(row[name], dtype=dtype)
        return values

    action_masks = torch.arange(width)[None, :] < torch.tensor(counts)[:, None]
    return EatTensorBatch(
        stacked("entity_tokens", torch.float32),
        stacked("entity_masks", torch.bool),
        padded("candidate_action_tokens", 0.0, torch.float32, CANDIDATE_WIDTH),
        padded("entity_reference_indices", -1, torch.int64, CANDIDATE_REFERENCE_WIDTH),
        action_masks,
        stacked("decision_context", torch.float32),
        padded("eligible_nobles", False, torch.bool, VISIBLE_NOBLE_COUNT),
        stacked("unknown_cards", torch.bool),
        torch.as_tensor(rows[0]["pool_card_tokens"], dtype=torch.float32),
    )
