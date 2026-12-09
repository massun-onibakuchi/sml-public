"""Compact evidence stores (docs/specs/eat-generations.md#evidence-store).

Input rationals `k / d` store `k - offset` (`codebook.json`), decoded bit-exactly as
`float32(k) / float32(d)`; entity rows share page-local dictionaries. Decision `i` owns candidates
`offsets[i]:offsets[i + 1]`:

- inputs: `ent [D,E,W] u8`, `ent_mask [D,E] bool`, `unknown [D,C] bool`, `ctx [D,2] u8`,
  `cand [M,9] u8`, `refs [M,2] i8`, `nobles [M,3] bool`, `offsets [D+1] i64`;
- per decision: `score` (draw 0.5), `root`/`evaluator` (searched/unsearched win - loss),
  `progress`, `resolved`, `phase`, `ply`, `seat`, `game`, `group`, `visit_share`, optional `full`;
- per candidate: `n`, noise visits `nz`, `q` (NaN unvisited), `qpi`, `prior`;
- optional `reference_*` columns, listed in `evidence.json`.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from contextlib import ExitStack
from functools import cache
from itertools import chain
from pathlib import Path

import numpy as np

from splendor_ai.artifacts.output import replace_json
from splendor_ai.bindings.columns import SegmentedArray, SegmentedOffsets, Segments
from splendor_ai.eat.layout import ENTITY_COUNT, ENTITY_WIDTH
from splendor_ai.preparation._storage import StreamedArray, TokenRows, dictionary_pages

CODED = {"ent": ("entity_tokens", 45), "cand": ("candidate_action_tokens", 9),
         "ctx": ("decision_context", 2)}
FLAGS = {"ent_mask": "entity_masks", "unknown": "unknown_cards", "nobles": "eligible_nobles"}
DECISION_COLUMNS = {"score": np.float32, "root": np.float32, "evaluator": np.float32,
                    "progress": np.float32, "resolved": np.bool_, "phase": np.uint8,
                    "ply": np.int16, "seat": np.uint8, "game": np.int64, "group": np.int64,
                    "visit_share": np.bool_, "full": np.bool_}
CANDIDATE_COLUMNS = {"n": np.uint16, "nz": np.uint16, "q": np.float32, "qpi": np.float32,
                     "prior": np.float16}
INPUT_DECISION = ("ent", "ent_mask", "unknown", "ctx")
INPUT_CANDIDATE = ("cand", "refs", "nobles")
MANIFEST = "evidence.json"
STORAGE = "eat-evidence-pages-v1"
_ENTITY_FILES = ("ent", "ent_values", "ent_pages")
# Bounds rebased offsets to 1 MiB.
_OFFSET_CHUNK = (1 << 20) // np.dtype(np.int64).itemsize


def _candidate_names(reference: Mapping[str, str]) -> set[str]:
    return {*INPUT_CANDIDATE, *CANDIDATE_COLUMNS,
            *(name for name, axis in reference.items() if axis == "candidate")}


def _metadata(directory: Path) -> dict:
    meta = json.loads((directory / MANIFEST).read_text())
    if meta.get("storage") != STORAGE:
        raise ValueError(f"rebuild evidence store {directory}: unsupported storage layout")
    if any(Path(name).name != name for name in meta["columns"]):
        raise ValueError("evidence columns must be local file names")
    return meta


@cache
def codebook() -> dict[str, tuple[tuple[int, int], ...]]:
    raw = json.loads((Path(__file__).with_name("codebook.json")).read_text())
    return {key: tuple((int(d), int(offset)) for d, offset in raw[key]) for key in CODED}


def lookup(key: str) -> np.ndarray:
    entries = codebook()[key]
    codes = np.arange(256, dtype=np.int64)
    return np.stack([(codes + offset).astype(np.float32) / np.float32(d) for d, offset in entries])


def encode(key: str, values: np.ndarray) -> np.ndarray:
    """Refuses values the codebook cannot reproduce."""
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
    offsets = np.asarray(offsets, np.int64)
    if len(offsets) < 2:
        return np.zeros(0, bool)
    seg = Segments(offsets)
    n = np.asarray(n, np.float64)
    total = seg.sum(n)
    error = np.abs(np.asarray(stored, np.float64) - n / np.maximum(total[seg.owner], 1))
    return seg.sum(error) < 1e-4


def _encoded(columns: Mapping[str, np.ndarray], dtypes: Mapping[str, type]) -> Iterable:
    """Inputs named as features are encoded and verified; inputs under their store key (`input_codes`)
    are already codes and are copied."""
    for key, (name, _) in CODED.items():
        if name not in columns and key not in columns:
            continue
        codes = encode(key, columns[name]) if name in columns else np.asarray(columns[key], np.uint8)
        if key != "ent":
            yield key, codes
            continue
        if codes.shape[1:] != (ENTITY_COUNT, ENTITY_WIDTH):
            raise ValueError("entity tokens do not match the feature layout")
        flat = codes.reshape(-1, ENTITY_WIDTH)
        if not len(flat):  # typed empty block keeps its columns
            yield from zip(_ENTITY_FILES, (np.empty(0, np.uint16), flat, np.empty((0, 2), np.uint32)),
                           strict=True)
        for page in dictionary_pages(flat):
            yield from zip(_ENTITY_FILES, page, strict=True)
    for key, name in FLAGS.items():
        flags = columns.get(name, columns.get(key))
        if flags is not None:
            yield key, np.asarray(flags, bool)
    refs = columns.get("entity_reference_indices", columns.get("refs"))
    if refs is not None:
        refs = np.asarray(refs)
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


def _rebased_ends(offsets: np.ndarray, base: int):
    if offsets.ndim != 1 or not len(offsets) or offsets[0] != 0:
        raise ValueError("evidence block needs local candidate offsets")
    for lo in range(0, len(offsets) - 1, _OFFSET_CHUNK):
        span = offsets[lo: lo + _OFFSET_CHUNK + 1]
        if np.any(span[1:] <= span[:-1]):
            raise ValueError("evidence decisions must have at least one candidate")
        yield np.asarray(span[1:], np.int64) + base


def _write_blocks(output: Path, blocks: Iterable, source, reference: Mapping[str, str]) -> dict:
    """Codes are page-local, so joining parts rebases only candidate offsets."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / MANIFEST).exists():
        raise FileExistsError(f"evidence store already published: {output}")
    rows = items = 0
    candidates = _candidate_names(reference)
    required = {*INPUT_DECISION, *INPUT_CANDIDATE, *_ENTITY_FILES, *reference}
    layout = None
    with ExitStack() as files:
        streams: dict[str, StreamedArray] = {}

        def append(name, values):
            if name not in streams:
                streams[name] = files.enter_context(
                    StreamedArray(output / f"{name}.npy", values.dtype, values.shape[1:]))
            stream = streams[name]
            if values.dtype != stream.dtype or values.shape[1:] != stream.trailing:
                raise ValueError(f"inconsistent evidence column layout: {name}")
            stream.append(values)

        append("offsets", np.zeros(1, np.int64))
        for offsets, columns in blocks:
            for ends in _rebased_ends(offsets, items):
                append("offsets", ends)
            present = set()
            for name, values in columns:
                present.add(name)
                append(name, values)
            if layout is None:
                if missing := required - present:
                    raise ValueError(f"evidence store lacks columns {sorted(missing)}")
                layout = present
            elif layout != present:
                raise ValueError("evidence blocks differ in columns")
            rows += len(offsets) - 1
            items += int(offsets[-1])

            # Check boundaries, not totals, or evidence attaches to the wrong rows.
            for name, stream in streams.items():
                if name in ("offsets", "ent_values", "ent_pages"):
                    continue
                expected = items if name in candidates else rows * (ENTITY_COUNT if name == "ent" else 1)
                if stream.length != expected:
                    raise ValueError(f"evidence column {name} has {stream.length} rows, expected {expected}")
        if layout is None:
            raise ValueError("an evidence store needs at least one block")

    meta = {"storage": STORAGE, "source": source, "decisions": rows, "candidates": items,
            "columns": [k for k in (*DECISION_COLUMNS, *CANDIDATE_COLUMNS, *reference) if k in streams],
            "reference": reference}
    replace_json(output / MANIFEST, meta, indent=1)
    return meta


def write_store(output: Path, blocks: Iterable, source, reference: Mapping[str, str] | None = None) -> dict:
    """`blocks` yield `(local offsets, decision, candidate)` columns, inputs as feature values or as
    `input_codes`; `reference` maps `reference_*` columns to "decision" or "candidate"."""
    extra = dict(reference or {})
    if any(not k.startswith("reference_") or Path(k).name != k or axis not in ("decision", "candidate")
           for k, axis in extra.items()):
        raise ValueError("optional columns need a reference_* name and a decision or candidate axis")
    decision_types = {**DECISION_COLUMNS, **{k: np.float32 for k, v in extra.items() if v == "decision"}}
    candidate_types = {**CANDIDATE_COLUMNS, **{k: np.float32 for k, v in extra.items() if v == "candidate"}}
    encoded = ((np.asarray(offsets, np.int64),
                chain(_encoded(decision, decision_types), _encoded(candidate, candidate_types)))
               for offsets, decision, candidate in blocks)
    return _write_blocks(output, encoded, source, extra)


class EvidenceStore:
    """Leading `limit` decisions when given."""

    def __init__(self, directory, limit: int | None = None):
        self.directory = Path(directory)
        self.meta = _metadata(self.directory)
        if limit is not None and limit < 0:
            raise ValueError("evidence prefix limit must be nonnegative")
        offsets = np.load(self.directory / "offsets.npy", mmap_mode="r")
        self.offsets = offsets if limit is None else offsets[: limit + 1]
        decisions, candidates = len(self.offsets) - 1, int(self.offsets[-1])
        reference = self.meta.get("reference", {})
        candidate_names = _candidate_names(reference)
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
        """Unresolved MAIN decisions with a choice: rows offline metrics score."""
        return (np.asarray(self.phase) == 0) & ~np.asarray(self.resolved) & (self.counts > 1)


def named_stores(items: Iterable[str]) -> list[tuple[str, EvidenceStore]]:
    """`NAME=DIRECTORY[:LIMIT]` items as named stores; a limit keeps the leading decisions."""
    stores = []
    for item in items:
        name, _, location = item.partition("=")
        directory, _, limit = location.partition(":")
        stores.append((name, EvidenceStore(directory, int(limit) if limit else None)))
    return stores


def input_columns(stores: list[EvidenceStore]) -> dict:
    """Model inputs across stores; only indexed rows materialize."""
    names = {k: v[0] for k, v in CODED.items()} | FLAGS | {"refs": "entity_reference_indices"}
    columns = {
        name: SegmentedArray([getattr(store, key) for store in stores])
        for key, name in names.items() if key != "ent"
    }
    columns["entity_tokens"] = TokenRows.concatenate([store.ent for store in stores])
    columns["candidate_offsets"] = SegmentedOffsets([store.offsets.view(np.uint64) for store in stores])
    return columns


def input_codes(store: EvidenceStore, decisions: np.ndarray, candidates: np.ndarray | slice) -> tuple[dict, dict]:
    """Stored input codes of `decisions` (indices) and `candidates`, by store key: `write_store` copies
    them without decoding."""
    decision = {"ent": store.ent[decisions],
                **{key: np.asarray(getattr(store, key))[decisions] for key in INPUT_DECISION[1:]}}
    return decision, {key: np.asarray(getattr(store, key))[candidates] for key in INPUT_CANDIDATE}


def concat(parts: list[Path], output: Path) -> dict:
    """Ids unchanged; columns copied one at a time, so open files stay bounded."""
    parts = [Path(p) for p in parts]
    if not parts:
        raise ValueError("an evidence join needs at least one part")
    metas = [_metadata(p) for p in parts]
    first = metas[0]
    if any(m["columns"] != first["columns"] or m["reference"] != first["reference"] for m in metas):
        raise ValueError("evidence store parts differ in columns")

    names = (*INPUT_DECISION, "ent_values", "ent_pages", *INPUT_CANDIDATE, *first["columns"])

    def mapped(part):
        offsets = np.load(part / "offsets.npy", mmap_mode="r")
        columns = ((name, np.load(part / f"{name}.npy", mmap_mode="r")) for name in names)
        return offsets, columns

    return _write_blocks(output, map(mapped, parts), [m["source"] for m in metas], first["reference"])


__all__ = ["CANDIDATE_COLUMNS", "CODED", "DECISION_COLUMNS", "EvidenceStore", "concat", "encode",
           "input_codes", "input_columns", "lookup", "named_stores", "visit_share_rows", "write_store"]
