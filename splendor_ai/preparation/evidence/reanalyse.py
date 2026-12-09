"""Search-backed reanalyse of existing self-play chunks into an aligned evidence store.

Searches unresolved open MAIN decisions of a chunk set natively (`reference.search_rows`) under a
stronger published actor, and publishes an `EvidenceStore` aligned 1:1 with the original chunks'
decision order. Searched rows get `full=True`, `visit_share=True`, and the fresh actor's `n`, `q`,
`root`, `evaluator`, `prior` and regularised `qpi`; unsearched rows keep their inputs and outcomes with
`full=False` and `visit_share=False` so `prepare_generation` can combine fresh searched targets with
trajectory auxiliary targets (`auxv2`) and optional fallback distillation without duplicating the
training pipeline.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from splendor_ai.bindings.columns import span_indices
from splendor_ai.preparation.evidence.labels import regularised_targets
from splendor_ai.preparation.evidence.reference import open_rows, sample_rows, search_rows
from splendor_ai.preparation.evidence.store import (
    DECISION_COLUMNS, MANIFEST, EvidenceStore, input_codes, write_store,
)

_BLOCK = 2048


def _flat(found, name: str) -> np.ndarray:
    return found[name].combine_chunks().flatten().to_numpy(zero_copy_only=False)


def reanalyse_store(
    store: EvidenceStore,
    chunks: Sequence[Path],
    evaluator: Any,
    actor_ref: Mapping[str, Any],
    search: Mapping[str, Any],
    output: Path,
    *,
    execution_root: int,
    max_rows: int | None = None,
    seed: int = 0,
    contested: float = 1.0,
    concurrent: int = 256,
    sessions: int = 1,
) -> EvidenceStore:
    """Publish a 1:1 aligned reanalysed `EvidenceStore` for `chunks` under `actor_ref`."""
    output = Path(output)
    if (output / MANIFEST).exists():
        return EvidenceStore(output)
    rows = (
        open_rows(store, contested=contested)
        if max_rows is None
        else sample_rows(store, max_rows, seed, contested=contested)
    )
    if not len(rows):
        raise ValueError("no open unresolved MAIN decisions available to reanalyse")
    found = search_rows(store, chunks, rows, evaluator, search, execution_root=execution_root,
                        concurrent=concurrent, sessions=sessions)

    offsets = np.asarray(store.offsets, np.int64)
    counts = offsets[rows + 1] - offsets[rows]
    searched_offsets = np.concatenate(([0], np.cumsum(counts)))
    visits, q, priors = (_flat(found, name) for name in ("visit_counts", "mean_action_values", "root_priors"))
    evaluated = found["root_evaluator_value"].to_numpy().astype(np.float32)
    root = found["root_value"].to_numpy().astype(np.float32)
    qpi = regularised_targets(searched_offsets, visits, q, priors, evaluated, np.ones(len(rows), np.uint8),
                              np.zeros(len(visits), np.float32))
    visits = np.minimum(visits, np.iinfo(np.uint16).max).astype(np.uint16)
    position = np.full(len(store), -1, np.int64)
    position[rows] = np.arange(len(rows))

    def blocks():
        for low in range(0, len(store), _BLOCK):
            high = min(low + _BLOCK, len(store))
            c_lo, c_hi = int(offsets[low]), int(offsets[high])
            hit = position[low:high] >= 0
            found_rows = position[low:high][hit]
            # The searched rows' candidates: their places in this block and in the searches.
            target = span_indices(offsets[low:high][hit] - c_lo, counts[found_rows])
            source = span_indices(searched_offsets[found_rows], counts[found_rows])
            decision, candidate = input_codes(store, np.arange(low, high), slice(c_lo, c_hi))
            decision.update({k: np.asarray(getattr(store, k))[low:high] for k in DECISION_COLUMNS
                             if store.has(k) and k not in ("visit_share", "full")})
            decision["root"] = np.array(decision["root"], np.float32)
            decision["root"][hit] = root[found_rows]
            decision["evaluator"] = np.array(decision["evaluator"], np.float32)
            decision["evaluator"][hit] = evaluated[found_rows]
            decision["visit_share"] = decision["full"] = hit
            for name, fresh in (("n", visits), ("nz", None), ("q", q), ("qpi", qpi), ("prior", priors)):
                column = np.array(getattr(store, name)[c_lo:c_hi])
                column[target] = 0 if fresh is None else fresh[source]
                candidate[name] = column
            yield offsets[low:high + 1] - c_lo, decision, candidate

    write_store(
        output, blocks(),
        {"kind": "reanalyse", "source_store": str(store.directory), "reanalysed_rows": int(len(rows)),
         "total_rows": int(len(store)), "search": dict(search), "actor": dict(actor_ref),
         "execution_root": execution_root, "seed": seed, "max_rows": max_rows},
    )
    return EvidenceStore(output)


__all__ = ["reanalyse_store"]
