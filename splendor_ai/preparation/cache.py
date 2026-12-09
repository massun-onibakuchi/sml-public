"""Disposable, memory-mappable preparation cache.

Admitted rows are extracted once per source into a segment keyed by source and row contracts, never
the window; a window cache indexes retained rows.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.bindings._cppsml import _eat_pool_card_tokens
from splendor_ai.eat.layout import EAT_INPUT_CONTRACT
from splendor_ai.bindings.columns import SegmentedArray, SegmentedOffsets
from splendor_ai.preparation._storage import close_mapped, mapped_arrays
from splendor_ai.preparation.features import (
    FeatureFamily,
    feature_family,
)
from splendor_ai.preparation.composition import (
    EPISODE_ELIGIBILITY,
    PVSource,
    SourcePlan,
    enabled_splits,
    open_pv_source,
    plan_sources,
    split_sources,
    validate_composition,
)
from splendor_ai.artifacts.envelope import open_manifest, verify_inventory
from splendor_ai.artifacts.identity import canonical_json_bytes, canonical_json_sha256
from splendor_ai.preparation.policy_targets import (
    NOISE_CLEANED_POLICY_TARGET_CONTRACT,
    REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
    SELF_PLAY_POLICY_TARGET_CONTRACTS,
    TRAINING_POLICY_TARGET_CONTRACTS,
    noise_cleaned_targets,
    policy_target_contract,
    reference_softened_targets,
)
from splendor_ai.sources.envelope import POLICY_TARGET_CONTRACT, VALUE_TARGET_CONTRACT
from splendor_ai.sources.payload import iter_selected_batches
from splendor_ai.preparation.sampling import resolve_sampling
from splendor_ai.sources.self_play import SelfPlaySource
from splendor_ai.preparation.split import SPLIT_NAMES, resolve_split

_CACHE_CONTRACT = "sml-pv-training-cache-v7"
_SEGMENT_CONTRACT = "sml-pv-source-segment-v1"
_SEGMENT_DIRECTORY = "segments"

_MANIFEST_FIELDS = {
    "contract",
    "cache_key",
    "inputs",
    "row_count",
    "split_row_counts",
    "root_value_search_contracts",
    "segments",
    "arrays",
}
_SEGMENT_MANIFEST_FIELDS = {"contract", "segment_key", "inputs", "row_count", "arrays"}
_TARGET_DTYPES = {
    "candidate_offsets": np.dtype("uint64"),
    "policy_targets": np.dtype("float32"),
    "selected_action_index": np.dtype("uint16"),
    "wdl_target": np.dtype("uint8"),
    "root_value": np.dtype("float32"),
    "has_root_value": np.dtype("bool"),
    "start_coordinate": np.dtype("uint64"),
    "orientation": np.dtype("uint8"),
    "decision_ordinal": np.dtype("uint32"),
}
# Per-row targets and identities of every family.
_ROW_FIELDS = tuple(name for name in _TARGET_DTYPES if name not in {"candidate_offsets", "policy_targets"})
_INDEX_DTYPES = {
    "split": np.dtype("uint8"),
    "source_index": np.dtype("uint32"),
    "segment_row": np.dtype("int64"),
}
_CACHE_INPUT_FIELDS = {
    "contract",
    "sources",
    "feature_contract",
    "policy_target_contract",
    "value_target_contract",
    "episode_eligibility",
    "split",
    "sampling",
}
_PREPARATION_CHUNK_ROWS = 8192
# Reference entropy (nats, float64) over EAT-segment-layout `rows`.
ReferenceEntropy = Callable[[Mapping[str, np.ndarray], np.ndarray], np.ndarray]
_SOFTENED_FIELDS = {"contract", "reference", "entropy_ratio"}


@dataclass(frozen=True, repr=False)
class PreparedCache:
    """Sources in window order, rows in payload order."""

    root: Path
    manifest: Mapping[str, Any]
    index: Mapping[str, np.ndarray]
    columns: Mapping[str, Any]
    features: FeatureFamily
    _positions: np.ndarray

    @property
    def cache_key(self) -> str:
        return self.manifest["cache_key"]

    def __repr__(self) -> str:
        rows = len(self.index["split"])
        return f"PreparedCache(root={str(self.root)!r}, cache_key={self.cache_key!r}, rows={rows})"

    def rows(self, split: str) -> np.ndarray:
        try:
            code = SPLIT_NAMES.index(split)
        except ValueError as error:
            raise ValueError(f"unknown split: {split}") from error
        return np.flatnonzero(self.index["split"] == code)

    def _checked(self, row_indices: Sequence[int]) -> np.ndarray:
        indices = np.asarray(row_indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("window rows must be a one-dimensional index")
        if np.any(indices < 0) or np.any(indices >= int(self.manifest["row_count"])):
            raise IndexError("prepared row index is out of range")
        return indices

    def row_values(self, name: str, row_indices: Sequence[int]) -> np.ndarray:
        """`name`: a segment field, feature, `split` or `source_index`."""
        indices = self._checked(row_indices)
        if name in self.index:
            return np.asarray(self.index[name][indices])
        if name not in self.features.row_arrays and name not in _ROW_FIELDS:
            raise ValueError(f"{name} is not a per-row prepared array")
        return self.columns[name][self._positions[indices]]

    def candidate_counts(self, row_indices: Sequence[int]) -> np.ndarray:
        positions = self._positions[self._checked(row_indices)]
        offsets = self.columns["candidate_offsets"]
        return (offsets[positions + 1] - offsets[positions]).astype(np.int64)

    def main_mask(self, row_indices: Sequence[int]) -> np.ndarray:
        return self.features.main_mask(self.columns, self._positions[self._checked(row_indices)])

    def value_batch(self, row_indices: Sequence[int]) -> dict[str, np.ndarray]:
        positions = self._positions[self._checked(row_indices)]
        return self.features.value_batch(self.columns, positions)

    def batch(self, row_indices: Sequence[int]) -> dict[str, np.ndarray]:
        indices = self._checked(row_indices)
        if not len(indices):
            raise ValueError("a batch requires a nonempty one-dimensional row index")
        positions = self._positions[indices]
        result, gather = self.features.batch(
            self.columns, positions, self.columns["candidate_offsets"])
        result.update(
            {
                "policy_targets": self.columns["policy_targets"][gather],
                "wdl_target": self.columns["wdl_target"][positions],
                "root_value": self.columns["root_value"][positions],
                "has_root_value": self.columns["has_root_value"][positions],
                "selected_action_index": self.columns["selected_action_index"][positions],
                "source_index": np.asarray(self.index["source_index"][indices]),
            }
        )
        return result


def _cache_inputs(
    sources: Sequence[PVSource],
    split: Mapping[str, Any],
    sampling: Mapping[str, Any] | None,
    policy_target: str | Mapping[str, Any],
    features: FeatureFamily,
) -> dict[str, Any]:
    return {
        "contract": _CACHE_CONTRACT,
        "sources": [source.manifest["payload_sha256"] for source in sources],
        "feature_contract": features.contract,
        **features.storage_inputs,
        "policy_target_contract": policy_target,
        "value_target_contract": VALUE_TARGET_CONTRACT,
        "episode_eligibility": EPISODE_ELIGIBILITY,
        "split": split,
        "sampling": sampling,
    }


def _segment_inputs(window_inputs: Mapping[str, Any], source_digest: str, features: FeatureFamily) -> dict[str, Any]:
    """Never the window's other sources, split or sampling."""
    return {
        "contract": _SEGMENT_CONTRACT,
        "source": source_digest,
        "feature_contract": window_inputs["feature_contract"],
        **features.storage_inputs,
        "policy_target_contract": window_inputs["policy_target_contract"],
        "value_target_contract": window_inputs["value_target_contract"],
        "episode_eligibility": window_inputs["episode_eligibility"],
    }


def _decision_column(decisions: pa.Table, name: str, dtype: Any = None) -> np.ndarray:
    return np.asarray(
        decisions[name].combine_chunks().to_numpy(zero_copy_only=False), dtype=dtype
    )


def _selected_action_indices(action_keys: pa.Array, decisions: pa.Table) -> np.ndarray:
    """Raises unless each row's key matches exactly one regenerated candidate."""
    offsets = np.asarray(action_keys.offsets, dtype=np.int64)
    offsets = offsets - offsets[0]
    parent_indices = pc.list_parent_indices(action_keys)
    flat_keys = action_keys.flatten()
    selected_keys = decisions["selected_action_key"].combine_chunks()
    matches = pc.equal(flat_keys, selected_keys.take(parent_indices)).to_numpy(
        zero_copy_only=False
    )
    parent_indices_np = np.asarray(parent_indices, dtype=np.int64)
    match_positions = np.flatnonzero(matches)
    match_rows = parent_indices_np[match_positions]
    if np.any(np.bincount(match_rows, minlength=decisions.num_rows) != 1):
        raise ValueError(
            "selected_action_key does not resolve to one regenerated candidate"
        )
    # Parent indices are nondecreasing, so match_rows is already arange(row_count).
    return (match_positions - offsets[:-1]).astype(np.uint16)


def _prepare_chunk(
    source: PVSource,
    catalog_path: Path,
    decisions: pa.Table,
    *,
    features: FeatureFamily,
    policy_target: str | Mapping[str, Any],
    reference_entropy: ReferenceEntropy | None,
    pool_card_tokens: np.ndarray | None,
    start_coordinate_by_group_orientation: np.ndarray,
    winner_seat_by_group_orientation: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    extracted, candidate_offsets, key_chunks = features.extract(
        decisions, catalog_path, source.manifest["max_game_plies"]
    )
    output = {"candidate_offsets": candidate_offsets}
    action_keys = key_chunks.chunk(0) if key_chunks.num_chunks == 1 else key_chunks.combine_chunks()
    row_count = decisions.num_rows
    if "candidate_keys" in decisions.column_names:
        if not decisions["candidate_keys"].combine_chunks().equals(action_keys):
            raise ValueError(
                "saved policy target candidate order does not match native regeneration"
            )

    decision_counts = _decision_column(decisions, "candidate_count", np.uint64)
    if not np.array_equal(np.diff(output["candidate_offsets"]), decision_counts):
        raise ValueError(
            "regenerated candidate count differs from source candidate_count"
        )
    output["selected_action_index"] = _selected_action_indices(action_keys, decisions)

    policy_column = decisions["policy_target"].combine_chunks()
    output["policy_targets"] = np.asarray(
        pc.list_flatten(policy_column).to_numpy(zero_copy_only=False), dtype=np.float32
    )
    target_values = output["policy_targets"]
    contract = policy_target_contract(policy_target)
    if contract in SELF_PLAY_POLICY_TARGET_CONTRACTS:
        visits = pc.list_flatten(decisions["visit_counts"].combine_chunks()).to_numpy()
        noise = pc.list_flatten(decisions["noise_visit_counts"].combine_chunks()).to_numpy()
    if contract == NOISE_CLEANED_POLICY_TARGET_CONTRACT:
        output["policy_targets"] = noise_cleaned_targets(
            target_values, output["candidate_offsets"], visits, noise
        )
    elif contract == REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT:
        eligible = (
            (_decision_column(decisions, "decision_phase") == 0)
            & _decision_column(decisions, "full_search")
            & ~_decision_column(decisions, "root_resolved")
            & (np.diff(output["candidate_offsets"]) > 1)
        )
        entropy = np.zeros(row_count)
        rows = np.flatnonzero(eligible)
        if len(rows):
            entropy[rows] = reference_entropy(
                {**extracted, **output, "pool_card_tokens": pool_card_tokens}, rows
            )
        output["policy_targets"], _ = reference_softened_targets(
            target_values, output["candidate_offsets"], visits, noise, eligible, entropy,
            policy_target["entropy_ratio"],
        )

    group_id = _decision_column(decisions, "group_id")
    # Read the seat without copying the nested state.
    current_player = np.asarray(
        decisions["observation"]
        .chunk(0)
        .field("current_player")
        .to_numpy(zero_copy_only=False)
    )
    orientation = _decision_column(decisions, "orientation", np.uint8)
    winner_seat = winner_seat_by_group_orientation[group_id, orientation]
    output["wdl_target"] = np.where(
        winner_seat < 0, 1, np.where(winner_seat == current_player, 2, 0)
    ).astype(np.uint8)

    if isinstance(source, SelfPlaySource):
        output["root_value"] = _decision_column(decisions, "root_value", np.float32)
        output["has_root_value"] = np.ones(row_count, dtype=np.bool_)
    else:
        output["root_value"] = np.zeros(row_count, dtype=np.float32)
        output["has_root_value"] = np.zeros(row_count, dtype=np.bool_)
    # start_coordinate is episode-level.
    output["start_coordinate"] = start_coordinate_by_group_orientation[
        group_id, orientation
    ].astype(np.uint64)
    output["orientation"] = orientation
    output["decision_ordinal"] = _decision_column(decisions, "decision_ordinal", np.uint32)
    return extracted, output


def _target_shape(name: str, row_count: int, candidate_count: int) -> tuple[int, ...]:
    if name == "candidate_offsets":
        return (row_count + 1,)
    if name == "policy_targets":
        return (candidate_count,)
    return (row_count,)


def _rows_in_chunks(
    source: PVSource, rows: np.ndarray, policy_target: str | Mapping[str, Any]
) -> Iterator[pa.Table]:
    """Bounded: one extraction chunk live."""
    buffered: list[pa.RecordBatch] = []
    buffered_rows = 0
    columns = [
        "observation", "decision_phase", "group_id", "orientation", "decision_ordinal",
        "candidate_count", "selected_action_key", "policy_target",
    ]
    if isinstance(source, SelfPlaySource):
        columns.extend(("candidate_keys", "root_value"))
    contract = policy_target_contract(policy_target)
    if contract in SELF_PLAY_POLICY_TARGET_CONTRACTS:
        columns.extend(("visit_counts", "noise_visit_counts"))
    if contract == REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT:
        columns.extend(("full_search", "root_resolved"))
    for batch in iter_selected_batches(
        source.decision_parts, rows, columns=columns, batch_rows=_PREPARATION_CHUNK_ROWS
    ):
        buffered.append(batch)
        buffered_rows += batch.num_rows
        while buffered_rows >= _PREPARATION_CHUNK_ROWS:
            table = pa.Table.from_batches(buffered)
            yield table.slice(0, _PREPARATION_CHUNK_ROWS).combine_chunks()
            remainder = table.slice(_PREPARATION_CHUNK_ROWS).combine_chunks()
            buffered = remainder.to_batches()
            buffered_rows = remainder.num_rows
    if buffered_rows:
        yield pa.Table.from_batches(buffered).combine_chunks()


@contextmanager
def _staging(destination: Path, key: str) -> Iterator[Path]:
    """Scratch beside `destination`, gone once `_publish` moved it or the writer failed."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{key}.", dir=destination.parent))
    try:
        yield temporary
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _publish(
    temporary: Path, destination: Path, manifest: Mapping[str, Any], *, shared: bool = False
) -> None:
    """Segments publish create-only; a racing loser discards its equal copy."""
    (temporary / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    if not shared and destination.exists():
        shutil.rmtree(destination)
    try:
        os.rename(temporary, destination)
    except OSError:
        if not (shared and destination.exists()):
            raise
        shutil.rmtree(temporary)


def _write_segment(
    destination: Path,
    segment_key: str,
    inputs: Mapping[str, Any],
    source: PVSource,
    plan: SourcePlan,
    features: FeatureFamily,
    catalog_path: Path,
    reference_entropy: ReferenceEntropy | None,
) -> None:
    row_count = int(np.count_nonzero(plan.admitted))
    candidate_count = plan.admitted_candidate_count
    with _staging(destination, segment_key) as temporary:
        arrays = mapped_arrays(temporary, {
            name: (dtype, _target_shape(name, row_count, candidate_count))
            for name, dtype in _TARGET_DTYPES.items()
        })
        writer = features.writer(temporary, row_count, candidate_count, catalog_path)
        pool_card_tokens = (
            _eat_pool_card_tokens(str(catalog_path)) if reference_entropy is not None else None
        )
        arrays["candidate_offsets"][0] = 0
        row_position = 0
        candidate_position = 0
        for chunk in _rows_in_chunks(source, plan.admitted, inputs["policy_target_contract"]):
            extracted, part = _prepare_chunk(
                source,
                catalog_path,
                chunk,
                features=features,
                policy_target=inputs["policy_target_contract"],
                reference_entropy=reference_entropy,
                pool_card_tokens=pool_card_tokens,
                start_coordinate_by_group_orientation=plan.split.start_coordinates,
                winner_seat_by_group_orientation=plan.winner_seats,
            )
            row_end = row_position + chunk.num_rows
            candidate_end = candidate_position + len(part["policy_targets"])
            writer.write(extracted, row_position, candidate_position)
            for name in _ROW_FIELDS:
                arrays[name][row_position:row_end] = part[name]
            arrays["candidate_offsets"][row_position : row_end + 1] = (
                part["candidate_offsets"] + candidate_position
            )
            arrays["policy_targets"][candidate_position:candidate_end] = part["policy_targets"]
            row_position = row_end
            candidate_position = candidate_end
            # Free these before the next extraction, or two chunks are briefly live.
            del extracted, part, chunk
        if row_position != row_count or candidate_position != candidate_count:
            raise RuntimeError("source segment row or candidate count changed during extraction")
        descriptions = {**close_mapped(arrays), **writer.finish()}
        del arrays, writer
        _publish(
            temporary,
            destination,
            {
                "contract": _SEGMENT_CONTRACT,
                "segment_key": segment_key,
                "inputs": inputs,
                "row_count": row_count,
                "arrays": descriptions,
            },
            shared=True,
        )


def _write_window(
    destination: Path,
    cache_key: str,
    inputs: Mapping[str, Any],
    segment_keys: Sequence[str],
    split: Mapping[str, Any],
    plans: Sequence[SourcePlan],
    root_value_search_contracts: list[str],
) -> None:
    row_count = sum(plan.row_count for plan in plans)
    with _staging(destination, cache_key) as temporary:
        arrays = mapped_arrays(
            temporary, {name: (dtype, (row_count,)) for name, dtype in _INDEX_DTYPES.items()}
        )
        position = 0
        for source_index, plan in enumerate(plans):
            end = position + plan.row_count
            arrays["split"][position:end] = plan.split.group_codes[plan.group_id]
            arrays["source_index"][position:end] = source_index
            # Retained rows are admitted: admitted rank is the segment row.
            arrays["segment_row"][position:end] = (np.cumsum(plan.admitted) - 1)[plan.retain]
            position = end
        split_counts = {
            name: int(np.count_nonzero(arrays["split"] == code))
            for code, name in enumerate(SPLIT_NAMES)
        }
        for code, (is_enabled, count) in enumerate(
            zip(enabled_splits(split), split_counts.values(), strict=True)
        ):
            if is_enabled and count == 0:
                raise ValueError(f"enabled {SPLIT_NAMES[code]} split has no rows")
        descriptions = close_mapped(arrays)
        del arrays
        _publish(
            temporary,
            destination,
            {
                "contract": _CACHE_CONTRACT,
                "cache_key": cache_key,
                "inputs": inputs,
                "row_count": row_count,
                "split_row_counts": split_counts,
                "root_value_search_contracts": root_value_search_contracts,
                "segments": list(segment_keys),
                "arrays": descriptions,
            },
        )


def _open_arrays(
    root: Path, descriptions: Any, dtypes: Mapping[str, np.dtype]
) -> dict[str, np.ndarray]:
    if not isinstance(descriptions, Mapping) or set(descriptions) != set(dtypes):
        raise ValueError("prepared cache array inventory is invalid")
    arrays: dict[str, np.ndarray] = {}
    for name, dtype in dtypes.items():
        description = descriptions[name]
        if (
            not isinstance(description, Mapping)
            or set(description) != {"path", "dtype", "shape"}
            or description["path"] != f"{name}.npy"
        ):
            raise ValueError("prepared cache array description is invalid")
        array_path = root / description["path"]
        if array_path.is_symlink() or not array_path.is_file():
            raise ValueError("prepared cache array is missing or a symlink")
        array = np.load(array_path, mmap_mode="r", allow_pickle=False)
        if (array.dtype != dtype or list(array.shape) != description["shape"]
                or not array.flags.c_contiguous):
            raise ValueError("prepared cache array shape or dtype is invalid")
        # np.memmap's __array_finalize__ dominates per-slice cost.
        arrays[name] = np.asarray(array)
    verify_inventory(root, {"manifest.json", *(f"{name}.npy" for name in dtypes)}, "prepared cache")
    return arrays


def _row_count(value: Any, *, allow_zero: bool) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < (0 if allow_zero else 1)
    ):
        raise ValueError("prepared cache row count is invalid")
    return value


def _open_segment(
    root: Path, expected_inputs: Mapping[str, Any], features: FeatureFamily
) -> dict[str, np.ndarray]:
    _, manifest = open_manifest(root, "cache")
    if not isinstance(manifest, Mapping) or set(manifest) != _SEGMENT_MANIFEST_FIELDS:
        raise ValueError("source segment manifest fields are invalid")
    if (
        manifest["contract"] != _SEGMENT_CONTRACT
        or manifest["inputs"] != expected_inputs
        or manifest["segment_key"] != canonical_json_sha256(expected_inputs)
    ):
        raise ValueError("source segment identity is invalid")
    arrays = _open_arrays(root, manifest["arrays"], {**_TARGET_DTYPES, **features.dtypes})
    row_count = _row_count(manifest["row_count"], allow_zero=True)
    offsets = arrays["candidate_offsets"]
    if offsets.shape != (row_count + 1,) or offsets[0] != 0:
        raise ValueError("source segment candidate offsets are invalid")
    candidate_count = int(offsets[-1])
    for name in _TARGET_DTYPES:
        if arrays[name].shape != _target_shape(name, row_count, candidate_count):
            raise ValueError(f"source segment {name} shape is invalid")
    features.validate(arrays, row_count, candidate_count)
    return arrays


def _segment_root(cache_root: Path, segment_key: str) -> Path:
    return cache_root / _SEGMENT_DIRECTORY / segment_key


def open_prepared_cache(
    path: str | Path, expected_cache_key: str | None = None
) -> PreparedCache:
    """Verifies keys, contracts, segment bindings and array structure, never producer-established
    values; data-loader workers reopen here."""
    root, manifest = open_manifest(path, "cache")
    if not isinstance(manifest, Mapping) or set(manifest) != _MANIFEST_FIELDS:
        raise ValueError("cache manifest fields are invalid")
    if manifest["contract"] != _CACHE_CONTRACT:
        raise ValueError("unsupported prepared cache contract")
    inputs = manifest["inputs"]
    if (
        not isinstance(inputs, Mapping)
        or not _CACHE_INPUT_FIELDS <= inputs.keys()
        or inputs["contract"] != _CACHE_CONTRACT
        or not isinstance(inputs["policy_target_contract"], str | Mapping)
        or policy_target_contract(inputs["policy_target_contract"])
        not in TRAINING_POLICY_TARGET_CONTRACTS
        or inputs["value_target_contract"] != VALUE_TARGET_CONTRACT
        or inputs["episode_eligibility"] != EPISODE_ELIGIBILITY
        or not isinstance(inputs["sources"], list)
        or not inputs["sources"]
    ):
        raise ValueError("prepared cache input contracts are invalid")
    features = feature_family(inputs["feature_contract"])
    if (features.contract != inputs["feature_contract"]
            or set(inputs) != _CACHE_INPUT_FIELDS | features.storage_inputs.keys()
            or any(inputs[k] != v for k, v in features.storage_inputs.items())):
        raise ValueError("prepared cache input contracts are invalid")
    if manifest["cache_key"] != canonical_json_sha256(inputs):
        raise ValueError("prepared cache key is invalid")
    if expected_cache_key and manifest["cache_key"] != expected_cache_key:
        raise ValueError("prepared cache key is stale")
    segment_inputs = [_segment_inputs(inputs, digest, features) for digest in inputs["sources"]]
    if manifest["segments"] != [canonical_json_sha256(item) for item in segment_inputs]:
        raise ValueError("prepared cache segment bindings are invalid")
    index = _open_arrays(root, manifest["arrays"], _INDEX_DTYPES)
    row_count = _row_count(manifest["row_count"], allow_zero=False)
    if any(array.shape != (row_count,) for array in index.values()):
        raise ValueError("prepared cache row dimensions are inconsistent")
    segments = [
        _open_segment(_segment_root(root.parent, key), item, features)
        for key, item in zip(manifest["segments"], segment_inputs, strict=True)
    ]
    segment_rows = np.array([len(segment["decision_ordinal"]) for segment in segments])
    segment_bases = np.concatenate(([0], np.cumsum(segment_rows)[:-1]))
    positions = segment_bases[index["source_index"]] + index["segment_row"]
    columns: dict[str, Any] = {
        name: SegmentedArray([segment[name] for segment in segments])
        for name in _TARGET_DTYPES
        if name != "candidate_offsets"
    }
    columns["candidate_offsets"] = SegmentedOffsets(
        [segment["candidate_offsets"] for segment in segments]
    )
    columns.update(features.columns(segments))
    return PreparedCache(root, manifest, index, columns, features, positions)


def _segment(
    cache_root: Path,
    inputs: Mapping[str, Any],
    source: PVSource,
    plan: SourcePlan,
    features: FeatureFamily,
    catalog_path: Path,
    reference_entropy: ReferenceEntropy | None,
) -> str:
    segment_inputs = _segment_inputs(inputs, source.manifest["payload_sha256"], features)
    segment_key = canonical_json_sha256(segment_inputs)
    destination = _segment_root(cache_root, segment_key)
    if destination.exists():
        try:
            _open_segment(destination, segment_inputs, features)
            return segment_key
        except (EOFError, OSError, TypeError, ValueError, json.JSONDecodeError):
            # Broken segments have no producer; removal is safe.
            shutil.rmtree(destination, ignore_errors=True)
    _write_segment(
        destination, segment_key, segment_inputs, source, plan, features, catalog_path,
        reference_entropy,
    )
    return segment_key


def prepare_training_cache(
    source_paths: Sequence[str | Path],
    split: Mapping[str, Any],
    cache_root: str | Path,
    *,
    sampling: Mapping[str, Any] | None = None,
    policy_target_contract: str | Mapping[str, Any] = POLICY_TARGET_CONTRACT,
    reference_entropy: ReferenceEntropy | None = None,
    feature_contract: Any = EAT_INPUT_CONTRACT,
    catalog_path: str | Path = STANDARD_CATALOG,
) -> PreparedCache:
    """A softened target's `reference_entropy` must evaluate its checkpoint on EAT features.
    Existing segments are reused.
    """
    features = feature_family(feature_contract)
    contract = policy_target_contract
    name = contract if isinstance(contract, str) else contract.get("contract")
    if name not in TRAINING_POLICY_TARGET_CONTRACTS or (
        isinstance(contract, str) == (name == REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT)
    ):
        raise ValueError("unsupported training policy target contract")
    if (reference_entropy is None) == (name == REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT):
        raise ValueError("a reference entropy belongs to a softened policy target alone")
    if not isinstance(contract, str) and (
        set(contract) != _SOFTENED_FIELDS
        or getattr(reference_entropy, "reference", None) != contract["reference"]
    ):
        raise ValueError("the reference entropy does not evaluate the softened target's reference")
    if reference_entropy is not None and features.contract != EAT_INPUT_CONTRACT:
        raise ValueError("a softened policy target's reference reads EAT features")
    sources = [open_pv_source(path) for path in source_paths]
    validate_composition(sources)
    if name in SELF_PLAY_POLICY_TARGET_CONTRACTS and not all(
        isinstance(source, SelfPlaySource) for source in sources
    ):
        raise ValueError("visit-derived policy targets require self-play sources")
    resolved_split = resolve_split(split)
    resolved_sampling = resolve_sampling(sampling) if sampling is not None else None
    inputs = _cache_inputs(sources, resolved_split, resolved_sampling, contract, features)
    cache_key = canonical_json_sha256(inputs)
    # Before reuse: pre-leakage-check caches share the key.
    splits = split_sources(sources, resolved_split)
    root = Path(cache_root).absolute()
    destination = root / cache_key
    if destination.exists():
        try:
            return open_prepared_cache(destination, cache_key)
        except (EOFError, OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
    plans = plan_sources(sources, splits, resolved_sampling)
    segment_keys = [
        _segment(root, inputs, source, plan, features, Path(catalog_path), reference_entropy)
        for source, plan in zip(sources, plans, strict=True)
    ]
    root_value_search_contracts = sorted(
        {
            source.manifest["source"]["search"]["contract"]
            for source in sources
            if isinstance(source, SelfPlaySource)
        }
    )
    _write_window(
        destination,
        cache_key,
        inputs,
        segment_keys,
        resolved_split,
        plans,
        root_value_search_contracts,
    )
    return open_prepared_cache(destination, cache_key)


__all__ = [
    "PreparedCache",
    "open_prepared_cache",
    "prepare_training_cache",
]
