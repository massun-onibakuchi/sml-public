"""Native EAT extraction and host-side packed row gathering (`torch`-free)."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from splendor_ai.bindings._cppsml import (
    _extract_eat_features_arrow,
    _masked_entity_indices,
    _pack_dense_entities,
    _ragged_candidate_indices,
)
from splendor_ai.eat import layout

DECISION_SHAPES = {
    "entity_tokens": (layout.ENTITY_COUNT, layout.ENTITY_WIDTH),
    "entity_masks": (layout.ENTITY_COUNT,),
    "unknown_cards": (layout.CARD_COUNT,),
    "decision_context": (layout.DECISION_CONTEXT_WIDTH,),
}
CANDIDATE_WIDTHS = {
    "candidate_action_tokens": layout.CANDIDATE_WIDTH,
    "entity_reference_indices": layout.CANDIDATE_REFERENCE_WIDTH,
    "eligible_nobles": layout.VISIBLE_NOBLE_COUNT,
}


def extract_feature_columns(
    decisions: pa.Table, catalog_path: str | Path, max_game_plies: int
) -> tuple[dict[str, np.ndarray], pa.ChunkedArray]:
    """Columns behind `candidate_offsets` plus ordered action keys; primitive dtypes
    kept."""
    features = _extract_eat_features_arrow(
        str(catalog_path), max_game_plies, decisions.to_reader()
    ).read_all()

    def column(name: str) -> pa.Array:
        chunks = features[name]
        return chunks.chunk(0) if chunks.num_chunks == 1 else chunks.combine_chunks()

    arrays = {
        name: column(name).values.to_numpy(zero_copy_only=False).reshape(-1, *shape)
        for name, shape in DECISION_SHAPES.items()
    }
    for name, width in CANDIDATE_WIDTHS.items():
        candidates = column(name)
        if name == "candidate_action_tokens":
            arrays["candidate_offsets"] = np.asarray(candidates.offsets, dtype=np.uint64)
        arrays[name] = candidates.values.values.to_numpy(zero_copy_only=False).reshape(-1, width)
    return arrays, features["action_keys"]


def pack_state_rows(columns: Mapping[str, Any], indices: np.ndarray) -> dict[str, np.ndarray]:
    """Packed present entities and decision-level arrays for rows `indices`."""
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    tokens = columns["entity_tokens"]
    masks = columns["entity_masks"]
    if (
        isinstance(tokens, np.ndarray)
        and tokens.flags.c_contiguous
        and tokens.dtype in (np.float32, np.uint8)
        and isinstance(masks, np.ndarray)
        and masks.flags.c_contiguous
        and masks.dtype in (np.bool_, np.uint8)
    ):
        packed_tokens, pad_index = _pack_dense_entities(
            tokens, masks.view(np.uint8), indices
        )
    else:
        entity_width = tokens.shape[2]
        batch_masks = np.ascontiguousarray(masks[indices]).view(np.uint8)
        flat_index, pad_index = _masked_entity_indices(batch_masks, indices)
        packed_tokens = tokens.reshape(-1, entity_width)[flat_index]
    pool = columns["pool_card_tokens"]
    return {
        "entity_tokens": packed_tokens,
        "entity_pad_index": pad_index,
        "unknown_cards": np.asarray(columns["unknown_cards"][indices]),
        "pool_card_tokens": (
            pool if isinstance(pool, np.ndarray) and pool.flags.writeable else np.array(pool)
        ),
        "decision_context": np.asarray(columns["decision_context"][indices]),
    }


def pack_decision_rows(
    columns: Mapping[str, Any], indices: np.ndarray
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Packed entry inputs for rows `indices` of columnar storage, one ragged gather per
    column; also returns `gather`, flat candidate positions in batch order."""
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    offsets = columns["candidate_offsets"]
    begins = offsets[indices].astype(np.int64)
    counts = offsets[indices + 1].astype(np.int64) - begins
    width = int(counts.max())
    gather, candidate_pad_index = _ragged_candidate_indices(begins, counts, width)
    inputs = {
        **pack_state_rows(columns, indices),
        "candidate_action_tokens": columns["candidate_action_tokens"][gather],
        "entity_reference_indices": columns["entity_reference_indices"][gather],
        "candidate_pad_index": candidate_pad_index,
        "action_masks": np.arange(width, dtype=np.int64)[None, :] < counts[:, None],
        "eligible_nobles": columns["eligible_nobles"][gather],
    }
    return inputs, gather


__all__ = [
    "CANDIDATE_WIDTHS",
    "DECISION_SHAPES",
    "extract_feature_columns",
    "pack_decision_rows",
    "pack_state_rows",
]
