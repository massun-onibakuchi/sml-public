"""Native EAT extraction as per-decision and packed per-candidate NumPy columns."""

from pathlib import Path

import numpy as np
import pyarrow as pa

from splendor_ai.bindings._cppsml import _extract_eat_features_arrow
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
    """Numeric columns behind `candidate_offsets`, plus ordered action keys for alignment.

    Only the native extractor's own, unsliced output is unpacked here. Keep its primitive
    dtypes; a single numeric chunk can be viewed directly, while bit-packed masks expand.
    """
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


__all__ = ["CANDIDATE_WIDTHS", "DECISION_SHAPES", "extract_feature_columns"]
