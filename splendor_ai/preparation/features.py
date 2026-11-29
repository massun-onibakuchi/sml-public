"""The model families' features in a prepared cache's segments.

A family names the features a training run reads (`feature_contract`), extracts them
natively from staged decisions with each decision's regenerated choice keys, writes them
into a segment beside the family-agnostic targets, maps them back as window columns, and
gathers a batch of rows. Everything else a segment holds (targets, identities, choice
order checks) belongs to the cache and is shared by every family.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from splendor_ai.bindings._cppsml import (
    _eat_pool_card_tokens,
    _extract_nnue_choice_rows_arrow,
    _ragged_candidate_indices,
)
from splendor_ai.bindings.columns import SegmentedArray, SegmentedOffsets
from splendor_ai.eat.features import CANDIDATE_WIDTHS, DECISION_SHAPES, extract_feature_columns
from splendor_ai.eat.layout import CARD_COUNT, EAT_INPUT_CONTRACT, ENTITY_COUNT, ENTITY_WIDTH
from splendor_ai.eat.rows import pack_decision_rows, pack_state_rows
from splendor_ai.nnue.config import resolve_nnue_features
from splendor_ai.preparation._storage import (
    PAGE_ROWS as _PAGE_ROWS,
    StreamedArray as _StreamedArray,
    TokenRows,
    dictionary_pages,
)

# A chunk's features: arrays by name, per-row candidate offsets from zero, and the
# regenerated choice keys of each decision in engine order.
Extracted = tuple[dict[str, np.ndarray], np.ndarray, pa.ChunkedArray]


def _spans(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Indices `starts[i] .. starts[i] + lengths[i] - 1`, concatenated."""
    ends = np.cumsum(lengths)
    return np.repeat(starts - (ends - lengths), lengths) + np.arange(int(ends[-1]) if len(ends) else 0)


def _offsets_valid(offsets: np.ndarray, items: int, positive: bool = False) -> bool:
    steps = np.diff(offsets.astype(np.int64))
    return (
        len(offsets) > 0 and int(offsets[0]) == 0 and int(offsets[-1]) == items
        and bool(np.all(steps > 0) if positive else np.all(steps >= 0))
    )


class FeatureFamily:
    """One model family's features in a segment; subclasses fix the layout."""

    contract: Any
    storage_inputs: Mapping[str, str] = {}
    # Feature arrays a segment stores, by name, and their dtypes.
    dtypes: Mapping[str, np.dtype]
    # Feature arrays with one row per decision, which `row_values` may read.
    row_arrays: frozenset[str]

    def extract(self, decisions: pa.Table, catalog_path: Path, max_game_plies: int) -> Extracted:
        raise NotImplementedError

    def writer(self, directory: Path, rows: int, candidates: int, catalog_path: Path):
        raise NotImplementedError

    def validate(self, arrays: Mapping[str, np.ndarray], rows: int, candidates: int) -> None:
        raise NotImplementedError

    def columns(self, segments: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
        raise NotImplementedError

    def batch(
        self, columns: Mapping[str, Any], positions: np.ndarray, candidate_offsets: Any
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """A batch's feature inputs for decision `positions`, and `gather`, the flat
        positions of their candidates in batch order."""
        raise NotImplementedError

    def main_mask(self, columns, positions) -> np.ndarray:
        raise NotImplementedError

    def value_batch(self, columns, positions):
        """Only the feature inputs needed to evaluate the value head."""
        raise NotImplementedError


def _memmaps(directory: Path, layout: Mapping[str, tuple[np.dtype, tuple[int, ...]]]):
    return {
        name: np.lib.format.open_memmap(directory / f"{name}.npy", mode="w+", dtype=dtype,
                                        shape=shape)
        for name, (dtype, shape) in layout.items()
    }


def _description(array: np.ndarray) -> dict[str, Any]:
    return {"path": f"{Path(array.filename).name}", "dtype": array.dtype.name,
            "shape": list(array.shape)}


# Byte-identical token rows recur across decisions (catalog cards, payments, empty
# slots). A page-local dictionary bounds writer memory and code width independently
# of source size. Page lengths, not the extraction chunk size, are persisted.
_TOKEN_WIDTHS = {"entity_tokens": ENTITY_WIDTH,
                 "candidate_action_tokens": CANDIDATE_WIDTHS["candidate_action_tokens"]}
_MASK_WIDTHS = {"entity_masks": ENTITY_COUNT, "unknown_cards": CARD_COUNT,
                "eligible_nobles": CANDIDATE_WIDTHS["eligible_nobles"]}


class _MaskColumn:
    def __init__(self, segments, name):
        self.packed = SegmentedArray([s[name] for s in segments])
        self.width = _MASK_WIDTHS[name]

    def __getitem__(self, positions):
        return np.unpackbits(self.packed[positions], axis=1, count=self.width).view(np.bool_)


class _EatWriter:
    def __init__(self, directory: Path, catalog_path: Path):
        self.arrays = {
            name: _StreamedArray(directory / f"{name}.npy", dtype, trailing)
            for name, (dtype, trailing) in EatFeatures.layout.items()
        }
        self.arrays["pool_card_tokens"].append(_eat_pool_card_tokens(str(catalog_path)))

    def write(self, features: Mapping[str, np.ndarray], row: int, candidate: int) -> None:
        for name, values in features.items():
            if name in _TOKEN_WIDTHS:
                width = _TOKEN_WIDTHS[name]
                flat = values.reshape(-1, width)
                for codes, values, sizes in dictionary_pages(flat):
                    self.arrays[name].append(codes)
                    self.arrays[name + "_values"].append(values)
                    self.arrays[name + "_pages"].append(sizes)
            elif name in _MASK_WIDTHS:
                self.arrays[name].append(np.packbits(values, axis=1))
            else:
                self.arrays[name].append(values)

    def finish(self):
        return {name: array.close(sync=True) for name, array in self.arrays.items()}


class EatFeatures(FeatureFamily):
    """`sml-eat-semantic-v5`: entity and candidate tokens behind `candidate_offsets`, with
    one pool table per segment that every row's unknown cards index."""

    contract = EAT_INPUT_CONTRACT
    storage_inputs = {"token_encoding": "eat-page-dictionary-v1"}
    layout = {
        **{name: (np.dtype("uint16"), ()) for name in _TOKEN_WIDTHS},
        **{name + "_values": (np.dtype("float32"), (w,)) for name, w in _TOKEN_WIDTHS.items()},
        **{name + "_pages": (np.dtype("uint32"), (2,)) for name in _TOKEN_WIDTHS},
        **{name: (np.dtype("uint8"), ((w + 7) // 8,)) for name, w in _MASK_WIDTHS.items()},
        # Slots are -1 or [0, ENTITY_COUNT); the needed signed range is symmetric.
        "entity_reference_indices": (np.min_scalar_type(-ENTITY_COUNT), (CANDIDATE_WIDTHS["entity_reference_indices"],)),
        "decision_context": (np.dtype("float32"), DECISION_SHAPES["decision_context"]),
        "pool_card_tokens": (np.dtype("float32"), (ENTITY_WIDTH,)),
    }
    dtypes = {name: dtype for name, (dtype, _) in layout.items()}
    row_arrays = frozenset(DECISION_SHAPES)

    def extract(self, decisions: pa.Table, catalog_path: Path, max_game_plies: int) -> Extracted:
        arrays, keys = extract_feature_columns(decisions, catalog_path, max_game_plies)
        offsets = arrays.pop("candidate_offsets")
        return arrays, offsets, keys

    def writer(self, directory: Path, rows: int, candidates: int, catalog_path: Path) -> _EatWriter:
        return _EatWriter(directory, catalog_path)

    def validate(self, arrays: Mapping[str, np.ndarray], rows: int, candidates: int) -> None:
        lengths = {name: rows for name in DECISION_SHAPES}
        lengths.update({name: candidates for name in CANDIDATE_WIDTHS})
        lengths["entity_tokens"] *= ENTITY_COUNT
        lengths["pool_card_tokens"] = CARD_COUNT
        for name in _TOKEN_WIDTHS:
            pages = arrays[name + "_pages"]
            if (pages.ndim != 2 or pages.shape[1] != 2 or np.any(pages == 0)
                    or np.any(pages[:, 0] > _PAGE_ROWS)):
                raise ValueError(f"invalid {name} dictionary pages")
            if int(pages[:, 0].sum()) != lengths[name] or np.any(pages[:, 1] > pages[:, 0]):
                raise ValueError(f"invalid {name} dictionary lengths")
            lengths[name + "_values"] = int(pages[:, 1].sum())
            lengths[name + "_pages"] = len(pages)
        for name, (_, trailing) in self.layout.items():
            if arrays[name].shape != (lengths[name], *trailing):
                raise ValueError(f"source segment {name} shape is invalid")

    def main_mask(self, columns, positions) -> np.ndarray:
        return columns["decision_context"][positions][:, 0] > 0.5

    def columns(self, segments: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
        columns = {
            name: TokenRows(
                [(s[name], s[name + "_values"], s[name + "_pages"], len(s[name])) for s in segments],
                (ENTITY_COUNT, width) if name == "entity_tokens" else (width,),
            )
            for name, width in _TOKEN_WIDTHS.items()
        }
        columns.update({name: _MaskColumn(segments, name) for name in _MASK_WIDTHS})
        for name in ("decision_context", "entity_reference_indices"):
            columns[name] = SegmentedArray([s[name] for s in segments])
        columns["pool_card_tokens"] = segments[0]["pool_card_tokens"]
        return columns

    def value_batch(self, columns, positions):
        return pack_state_rows(columns, positions)

    def batch(self, columns, positions, candidate_offsets):
        batch, gather = pack_decision_rows({**columns, "candidate_offsets": candidate_offsets}, positions)
        batch["entity_reference_indices"] = batch["entity_reference_indices"].astype(np.int64)
        return batch, gather


class _NnueWriter:
    """Offsets of known length are preallocated; frame rows and choice entries, whose
    totals extraction alone reveals, stream to their files."""

    def __init__(self, directory: Path, rows: int, candidates: int) -> None:
        self.arrays = _memmaps(directory, {
            "frame_offsets": (np.dtype("uint64"), (rows + 1,)),
            "decision_phase": (np.dtype("uint8"), (rows,)),
            "entry_offsets": (np.dtype("uint64"), (candidates + 1,)),
        })
        self.arrays["frame_offsets"][0] = 0
        self.arrays["entry_offsets"][0] = 0
        self.row_offsets = _StreamedArray(directory / "row_offsets.npy", np.dtype("uint64"))
        self.row_offsets.append(np.zeros(1, np.uint64))
        self.frame_rows = _StreamedArray(directory / "frame_rows.npy", np.dtype("uint16"))
        self.entries = _StreamedArray(directory / "entries.npy", np.dtype("int32"))

    def write(self, features: Mapping[str, np.ndarray], row: int, candidate: int) -> None:
        frames = int(self.arrays["frame_offsets"][row])
        rows = len(features["decision_phase"])
        choices = len(features["entry_offsets"]) - 1
        self.arrays["frame_offsets"][row + 1:row + rows + 1] = features["frame_offsets"][1:] + frames
        self.arrays["decision_phase"][row:row + rows] = features["decision_phase"]
        entries = int(self.arrays["entry_offsets"][candidate])
        self.arrays["entry_offsets"][candidate + 1:candidate + choices + 1] = (
            features["entry_offsets"][1:] + entries)
        self.row_offsets.append(features["row_offsets"][1:] + self.frame_rows.length)
        self.frame_rows.append(features["frame_rows"])
        self.entries.append(features["entries"])

    def finish(self) -> dict[str, Any]:
        for array in self.arrays.values():
            array.flush()
        descriptions = {name: _description(array) for name, array in self.arrays.items()}
        self.arrays.clear()
        for name in ("row_offsets", "frame_rows", "entries"):
            descriptions[name] = getattr(self, name).close()
        return descriptions


def _list_offsets(lists: pa.ListArray) -> np.ndarray:
    offsets = lists.offsets.to_numpy().astype(np.uint64)
    return offsets - offsets[0]


class NnueFeatures(FeatureFamily):
    """NNUE rows of one layout (`{contract: sml-nnue-choice-rows-v1, seat_offsets}`): each
    decision's frames as active state rows and its choices as signed choice rows, in the
    engine's choice order, beside the decision's phase."""

    dtypes = {
        "frame_offsets": np.dtype("uint64"),
        "row_offsets": np.dtype("uint64"),
        "frame_rows": np.dtype("uint16"),
        "decision_phase": np.dtype("uint8"),
        "entry_offsets": np.dtype("uint64"),
        "entries": np.dtype("int32"),
    }
    row_arrays = frozenset({"decision_phase"})

    def __init__(self, contract: Mapping[str, Any]) -> None:
        self.contract = resolve_nnue_features(contract)

    def extract(self, decisions: pa.Table, catalog_path: Path, max_game_plies: int) -> Extracted:
        extracted = _extract_nnue_choice_rows_arrow(
            str(catalog_path), max_game_plies, self.contract["seat_offsets"],
            decisions.select(["observation", "decision_phase"]).to_reader(),
        ).read_all()
        frames = extracted.column("frames").combine_chunks()
        choices = extracted.column("choices").combine_chunks()
        frame_lists, choice_lists = frames.flatten(), choices.flatten()
        arrays = {
            "frame_offsets": _list_offsets(frames),
            "row_offsets": _list_offsets(frame_lists),
            "frame_rows": frame_lists.flatten().to_numpy(),
            "decision_phase": decisions["decision_phase"].to_numpy().astype(np.uint8),
            "entry_offsets": _list_offsets(choice_lists),
            "entries": choice_lists.flatten().to_numpy(),
        }
        return arrays, _list_offsets(choices), extracted.column("action_keys")

    def writer(self, directory: Path, rows: int, candidates: int, catalog_path: Path) -> _NnueWriter:
        return _NnueWriter(directory, rows, candidates)

    def validate(self, arrays: Mapping[str, np.ndarray], rows: int, candidates: int) -> None:
        frames = arrays["frame_offsets"]
        if (
            frames.shape != (rows + 1,)
            or arrays["decision_phase"].shape != (rows,)
            or not _offsets_valid(frames, len(arrays["row_offsets"]) - 1, positive=True)
            or not _offsets_valid(arrays["row_offsets"], len(arrays["frame_rows"]))
            or arrays["entry_offsets"].shape != (candidates + 1,)
            or not _offsets_valid(arrays["entry_offsets"], len(arrays["entries"]))
        ):
            raise ValueError("source segment NNUE rows are invalid")

    def columns(self, segments: Sequence[Mapping[str, np.ndarray]]) -> dict[str, Any]:
        return {
            name: (SegmentedOffsets if name.endswith("_offsets") else SegmentedArray)(
                [segment[name] for segment in segments])
            for name in self.dtypes
        }

    def main_mask(self, columns, positions) -> np.ndarray:
        return columns["decision_phase"][positions] == 0

    @staticmethod
    def _frames(columns, positions):
        frame_begin = columns["frame_offsets"][positions].astype(np.int64)
        frame_counts = columns["frame_offsets"][positions + 1].astype(np.int64) - frame_begin
        seats = int(frame_counts[0])
        if np.any(frame_counts != seats):
            raise ValueError("every decision of a batch must seat one number of players")
        frames = _spans(frame_begin, frame_counts)
        row_offsets = columns["row_offsets"]
        row_begin = row_offsets[frames].astype(np.int64)
        frame_row_counts = row_offsets[frames + 1].astype(np.int64) - row_begin
        starts = row_begin[::seats]
        ends = row_offsets[frame_begin + seats].astype(np.int64)
        rows = columns["frame_rows"].spans(starts, ends - starts).astype(np.int32)
        return rows, _first(frame_row_counts).astype(np.int32), frame_row_counts[::seats], seats

    def value_batch(self, columns, positions):
        rows, offsets, _, _ = self._frames(columns, positions)
        return {"value_rows": rows, "value_offsets": offsets}

    def batch(self, columns, positions, candidate_offsets):
        """The training inputs of decision `positions`, indexed on the host so a learner's
        step needs no device synchronisation:

        - `value_rows`, `value_offsets`: every frame's active rows as embedding bags, frame
          `decision * seats + j` (every decision of a batch seats one number of players);
        - `policy_rows`, `policy_offsets`: the actor frames' bags;
        - `entry_rows`, `entry_signs`, `entry_choices`: each signed choice row's row, sign
          and choice; `choice_decisions`, `candidate_pad_index`, `action_masks`: each choice's
          decision and slot on the padded grid;
        - `decision_phase`.
        """
        rows, value_offsets, actor_counts, seats = self._frames(columns, positions)
        candidate_begin = candidate_offsets[positions].astype(np.int64)
        counts = candidate_offsets[positions + 1].astype(np.int64) - candidate_begin
        width = int(counts.max())
        gather, candidate_pad_index = _ragged_candidate_indices(candidate_begin, counts, width)
        entry_offsets = columns["entry_offsets"]
        entry_counts = entry_offsets[gather + 1].astype(np.int64) - entry_offsets[gather].astype(np.int64)
        first_entries = entry_offsets[candidate_begin].astype(np.int64)
        decision_entries = entry_offsets[candidate_begin + counts].astype(np.int64)
        entries = columns["entries"].spans(first_entries, decision_entries - first_entries)
        inputs = {
            # Rows and their offsets share int32, so embedding bags convert neither.
            "value_rows": rows,
            "value_offsets": value_offsets,
            "policy_rows": rows[_spans(value_offsets[::seats], actor_counts)],
            "policy_offsets": _first(actor_counts).astype(np.int32),
            "entry_rows": (np.abs(entries) - 1).astype(np.int32),
            "entry_signs": np.sign(entries).astype(np.int8),
            "entry_choices": np.repeat(np.arange(len(gather), dtype=np.int64), entry_counts),
            "choice_decisions": candidate_pad_index // width,
            "candidate_pad_index": candidate_pad_index,
            "action_masks": np.arange(width, dtype=np.int64)[None, :] < counts[:, None],
            "decision_phase": columns["decision_phase"][positions],
        }
        return inputs, gather


def _first(counts: np.ndarray) -> np.ndarray:
    """The position of each group's first item among items grouped by `counts`."""
    return np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)


def feature_family(contract: Any) -> FeatureFamily:
    """The family of a resolved preparation `feature_contract`."""
    if contract == EAT_INPUT_CONTRACT:
        return EatFeatures()
    if isinstance(contract, Mapping):
        return NnueFeatures(contract)
    raise ValueError("unsupported prepared feature contract")


__all__ = [
    "EatFeatures",
    "FeatureFamily",
    "NnueFeatures",
    "feature_family",
]
