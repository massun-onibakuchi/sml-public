"""Compact evidence stores: EAT inputs as exact `uint8` codes beside the search evidence.

Every EAT input column holds small rationals `k / d` (token counts / 7, prestige / 15, ...). A
store keeps each such column as the code `k - offset` under the fixed per-column codebook
(`codebook.json`: `[d, offset]`) and decodes it through a float32 table built as
`float32(k) / float32(d)`; IEEE division of exact integers is correctly rounded, so a decoded
tensor equals the extractor's float32 bit for bit, and the writer verifies that on every row.
Repeated entity rows share a page-local dictionary of these codes. A window stays
memory-mapped, shared by every process, and only requested rows are expanded.

A store is a directory of `.npy` columns and `evidence.json`. Per decision `D`, per legal
candidate `M` (candidates of decision `i` are rows `offsets[i]:offsets[i + 1]`):

- logical inputs: `ent [D,E,W] u8` (page-dictionary encoded), `ent_mask [D,E] bool`,
  `unknown [D,C] bool`, `ctx [D,2] u8`,
  `cand [M,9] u8`, `refs [M,2] i8`, `nobles [M,3] bool`, `offsets [D+1] i64`;
- per decision: `score` (the acting seat's result, a draw one half), `root` and `evaluator`
  (the searched root value and the generator's unsearched value, win minus loss), `progress`
  (public leader progress), `resolved`, `phase`, `ply`, `seat`, `game`, `group` (the opening
  group both orientations share: the resampling unit) and `visit_share` (the stored policy
  target is the root's raw visit share, so a label anchored at another network rewrites it);
- per candidate: the root's visits `n`, noise-attributed visits `nz`, mean action values `q`
  (NaN unvisited), the generator-anchored target `qpi` and the generator's prior `prior`;
- optional `reference_*` columns a fixed-state reference search adds (decision or candidate
  rows), listed in `evidence.json`.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from functools import cache
from pathlib import Path

import numpy as np

from splendor_ai.bindings.columns import SegmentedArray, SegmentedOffsets
from splendor_ai.eat.layout import ENTITY_COUNT, ENTITY_WIDTH
from splendor_ai.preparation._storage import StreamedArray, TokenRows, dictionary_pages

CODED = {"ent": ("entity_tokens", 45), "cand": ("candidate_action_tokens", 9),
         "ctx": ("decision_context", 2)}
FLAGS = {"ent_mask": "entity_masks", "unknown": "unknown_cards", "nobles": "eligible_nobles"}
DECISION_COLUMNS = {"score": np.float32, "root": np.float32, "evaluator": np.float32,
                    "progress": np.float32, "resolved": np.bool_, "phase": np.uint8,
                    "ply": np.int16, "seat": np.uint8, "game": np.int64, "group": np.int64,
                    "visit_share": np.bool_}
CANDIDATE_COLUMNS = {"n": np.uint16, "nz": np.uint16, "q": np.float32, "qpi": np.float32,
                     "prior": np.float16}
INPUT_DECISION = ("ent", "ent_mask", "unknown", "ctx")
INPUT_CANDIDATE = ("cand", "refs", "nobles")
MANIFEST = "evidence.json"
STORAGE = "eat-evidence-pages-v1"
_ENTITY_FILES = ("ent", "ent_values", "ent_pages")


def _metadata(directory: Path) -> dict:
    meta = json.loads((directory / MANIFEST).read_text())
    if meta.get("storage") != STORAGE:
        raise ValueError(f"rebuild evidence store {directory}: unsupported storage layout")
    return meta


@cache
def codebook() -> dict[str, tuple[tuple[int, int], ...]]:
    raw = json.loads((Path(__file__).with_name("codebook.json")).read_text())
    return {key: tuple((int(d), int(offset)) for d, offset in raw[key]) for key in CODED}


def lookup(key: str) -> np.ndarray:
    """`[columns, 256]` float32 table: code `c` of column `j` decodes to `(c + offset_j) / d_j`."""
    entries = codebook()[key]
    codes = np.arange(256, dtype=np.int64)
    return np.stack([(codes + offset).astype(np.float32) / np.float32(d) for d, offset in entries])


def decode(key: str, codes: np.ndarray) -> np.ndarray:
    """Float32 features of `codes` (host-side; fits decode on the device)."""
    table = lookup(key)
    return table[np.arange(table.shape[0]), np.asarray(codes, np.int64)]


def encode(key: str, values: np.ndarray) -> np.ndarray:
    """`uint8` codes of float32 feature rows; refuses values the codebook cannot reproduce."""
    entries = codebook()[key]
    scale = np.array([d for d, _ in entries], np.float32)
    offset = np.array([o for _, o in entries], np.float32)
    values = np.asarray(values, np.float32)
    scaled = np.rint(np.multiply(values, scale, dtype=np.float32)) - offset
    if scaled.size and not (scaled.min() >= 0 and scaled.max() <= 255):
        raise ValueError(f"{key} feature code outside uint8")
    codes = scaled.astype(np.uint8)
    if not np.array_equal((codes + offset) / scale, values):
        raise ValueError(f"the codebook does not reproduce the {key} feature values")
    return codes


def visit_share_rows(offsets: np.ndarray, n: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """Decisions whose stored policy target is the root's raw visit share."""
    offsets = np.asarray(offsets, np.int64)
    if len(offsets) < 2:
        return np.zeros(0, bool)
    owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    n = np.asarray(n, np.float64)
    total = np.add.reduceat(n, offsets[:-1])
    error = np.abs(np.asarray(stored, np.float64) - n / np.maximum(total[owner], 1))
    return np.add.reduceat(error, offsets[:-1]) < 1e-4


def _encoded(columns: Mapping[str, np.ndarray], dtypes: Mapping[str, type]) -> Iterable:
    for key, (name, _) in CODED.items():
        if name in columns:
            yield key, encode(key, columns[name])
    for key, name in FLAGS.items():
        if name in columns:
            yield key, np.asarray(columns[name], bool)
    if "entity_reference_indices" in columns:
        refs = np.asarray(columns["entity_reference_indices"])
        if refs.size and (refs.min() < -128 or refs.max() > 127):
            raise ValueError("references outside int8")
        yield "refs", refs.astype(np.int8)
    for name, dtype in dtypes.items():
        if name in columns:
            column = np.asarray(columns[name])
            if np.issubdtype(dtype, np.unsignedinteger):
                if column.size and (np.nanmax(column) > np.iinfo(dtype).max or np.nanmin(column) < 0):
                    raise ValueError(f"{name} outside {np.dtype(dtype)}")
                column = np.rint(column)
            yield name, column.astype(dtype)


def write_store(output: Path, decisions: int, candidates: int, blocks: Iterable, source,
                reference: Mapping[str, str] | None = None) -> dict:
    """Stream `blocks` of `(offsets from zero, decision columns, candidate columns)` into the
    final columns. Decision columns use the extractor's names for inputs and the store's for
    labels; `reference` maps optional `reference_*` columns to `"decision"` or `"candidate"`."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    extra = dict(reference or {})
    if any(not name.startswith("reference_") for name in extra):
        raise ValueError("optional columns are named reference_*")
    decision_types = {**DECISION_COLUMNS, **{k: np.float32 for k, v in extra.items() if v == "decision"}}
    candidate_types = {**CANDIDATE_COLUMNS, **{k: np.float32 for k, v in extra.items() if v == "candidate"}}
    with ExitStack() as stack:
        streams = {}
        entity_streams = {}

        def append(name, array, total):
            if name == "ent":
                if array.shape[1:] != (ENTITY_COUNT, ENTITY_WIDTH):
                    raise ValueError("entity tokens do not match the feature layout")
                if not entity_streams:
                    for key, dtype, trailing in (("ent", np.uint16, ()),
                                                 ("ent_values", np.uint8, (ENTITY_WIDTH,)),
                                                 ("ent_pages", np.uint32, (2,))):
                        entity_streams[key] = stack.enter_context(
                            StreamedArray(output / f"{key}.npy", dtype, trailing))
                for page in dictionary_pages(array.reshape(-1, ENTITY_WIDTH)):
                    for key, values in zip(_ENTITY_FILES, page, strict=True):
                        entity_streams[key].append(values)
                return
            if name not in streams:
                stream = streams[name] = stack.enter_context((output / f"{name}.npy").open("wb"))
                np.lib.format.write_array_header_1_0(stream, {
                    "descr": np.lib.format.dtype_to_descr(array.dtype), "fortran_order": False,
                    "shape": (total, *array.shape[1:])})
            if array.size:
                streams[name].write(memoryview(np.ascontiguousarray(array)).cast("B"))

        rows = items = 0
        append("offsets", np.zeros(1, np.int64), decisions + 1)
        for offsets, decision, candidate in blocks:
            offsets = np.asarray(offsets, np.int64)
            append("offsets", offsets[1:] + items, decisions + 1)
            for name, array in _encoded(decision, decision_types):
                append(name, array, decisions)
            for name, array in _encoded(candidate, candidate_types):
                append(name, array, candidates)
            rows += len(offsets) - 1
            items += int(offsets[-1])
        if (rows, items) != (decisions, candidates):
            raise ValueError("evidence store sizes do not match the extracted rows")
        for stream in entity_streams.values():
            stream.close()
    missing = [k for k in (*INPUT_DECISION, *INPUT_CANDIDATE)
               if k not in streams and k not in entity_streams]
    if missing:
        raise ValueError(f"evidence store lacks input columns {missing}")
    meta = {"storage": STORAGE, "source": source, "decisions": decisions, "candidates": candidates,
            "columns": [k for k in (*DECISION_COLUMNS, *CANDIDATE_COLUMNS, *extra) if k in streams],
            "reference": extra}
    (output / MANIFEST).write_text(json.dumps(meta, indent=1) + "\n")
    return meta


class EvidenceStore:
    """Memory-mapped columns of one store (its leading `limit` decisions when given)."""

    def __init__(self, directory, limit: int | None = None):
        self.directory = Path(directory)
        self.meta = _metadata(self.directory)
        if limit is not None and limit < 0:
            raise ValueError("evidence prefix limit must be nonnegative")
        offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        self.offsets = offsets if limit is None else offsets[: limit + 1]
        decisions, candidates = len(self.offsets) - 1, int(self.offsets[-1])
        reference = self.meta.get("reference", {})
        candidate_names = {*INPUT_CANDIDATE, *CANDIDATE_COLUMNS,
                           *(k for k, v in reference.items() if v == "candidate")}
        self.columns = (*INPUT_DECISION, *INPUT_CANDIDATE, *self.meta["columns"])
        self.ent = TokenRows([(
            *(np.load(self.directory / f"{name}.npy", mmap_mode="r") for name in _ENTITY_FILES),
            decisions * ENTITY_COUNT,
        )], (ENTITY_COUNT, ENTITY_WIDTH))
        for name in self.columns:
            if name == "ent":
                continue
            rows = candidates if name in candidate_names else decisions
            setattr(self, name, np.load(self.directory / f"{name}.npy", mmap_mode="r")[:rows])

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def counts(self) -> np.ndarray:
        return np.diff(self.offsets)

    def has(self, name: str) -> bool:
        return name in self.columns

    def main(self) -> np.ndarray:
        """Unresolved MAIN decisions with a choice: the rows offline metrics score."""
        return (np.asarray(self.phase) == 0) & ~np.asarray(self.resolved) & (self.counts > 1)


def input_columns(stores: list[EvidenceStore]) -> dict:
    """Logical model inputs across stores in order; only indexed rows materialize.

    The dynamic columns match eat.rows.pack_decision_rows. Its caller supplies
    the static pool table for its catalog. No experiment needs the file layout.
    """
    names = {k: v[0] for k, v in CODED.items()} | FLAGS | {"refs": "entity_reference_indices"}
    columns = {
        name: SegmentedArray([getattr(store, key) for store in stores])
        for key, name in names.items() if key != "ent"
    }
    columns["entity_tokens"] = TokenRows.concatenate([store.ent for store in stores])
    columns["candidate_offsets"] = SegmentedOffsets([store.offsets.view(np.uint64) for store in stores])
    return columns


def concat(parts: list[Path], output: Path) -> dict:
    """One store of `parts` in order (same columns); ids stay as the parts wrote them. Columns
    are copied one at a time, each part's file mapped only while it is copied, so a build of
    many parts holds a bounded number of open files."""
    parts = [Path(p) for p in parts]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metas = [_metadata(p) for p in parts]
    if any(m["columns"] != metas[0]["columns"] or m["reference"] != metas[0]["reference"]
           for m in metas):
        raise ValueError("evidence store parts differ in columns")
    offsets = [np.load(parts[0] / "offsets.npy")]
    for part in parts[1:]:
        offsets.append(np.load(part / "offsets.npy")[1:] + offsets[-1][-1])
    np.save(output / "offsets.npy", np.concatenate(offsets).astype(np.int64))
    for name in (*INPUT_DECISION, "ent_values", "ent_pages", *INPUT_CANDIDATE, *metas[0]["columns"]):
        shapes = [np.load(p / f"{name}.npy", mmap_mode="r").shape for p in parts]
        first = np.load(parts[0] / f"{name}.npy", mmap_mode="r")
        target = np.lib.format.open_memmap(output / f"{name}.npy", "w+", first.dtype,
                                           (sum(s[0] for s in shapes), *first.shape[1:]))
        del first
        at = 0
        for part in parts:
            column = np.load(part / f"{name}.npy", mmap_mode="r")
            target[at: at + len(column)] = column
            at += len(column)
            del column
        target.flush()
        del target
    meta = {"storage": STORAGE, "source": [m["source"] for m in metas],
            "decisions": int(sum(m["decisions"] for m in metas)),
            "candidates": int(sum(m["candidates"] for m in metas)),
            "columns": metas[0]["columns"], "reference": metas[0]["reference"]}
    (output / MANIFEST).write_text(json.dumps(meta, indent=1) + "\n")
    return meta


__all__ = ["CANDIDATE_COLUMNS", "CODED", "DECISION_COLUMNS", "EvidenceStore", "concat",
           "decode", "encode", "input_columns", "lookup", "visit_share_rows", "write_store"]
