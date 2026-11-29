import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

import splendor_ai.preparation.cache as cache_module
import splendor_ai.preparation.composition as composition_module
from splendor_ai.eat.features import extract_feature_columns
from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_WIDTH,
    CANDIDATE_WIDTH,
    ENTITY_WIDTH,
)
from splendor_ai.preparation.cache import (
    open_prepared_cache,
    prepare_training_cache,
)
from splendor_ai.artifacts.identity import canonical_json_bytes
from splendor_ai.sources.payload import read_decisions
from splendor_ai.preparation.sampling import resolve_sampling, select_retained_rows
from splendor_ai.preparation.split import assign_groups, resolve_split
from splendor_ai.sources.supervised import (
    generate_supervised_source,
    open_supervised_source,
)
from splendor_ai.training.objective import expand_policy_targets
from tests.helpers import cache_column, cache_columns, teacher

CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")
TRAIN_ONLY = {
    "contract": "sml-group-split-v2",
    "seed": 123,
    "train_weight": 1,
    "validation_weight": 0,
    "test_weight": 0,
}


def source_request(group_count: int = 1) -> dict:
    return {
        "contract": "sml-supervised-generation-v1",
        "max_game_plies": 120,
        "start_source": {"kind": "initial_setup"},
        "execution_root": 991,
        "matchups": [
            {"teacher_a": teacher(), "teacher_b": teacher(), "group_count": group_count}
        ],
    }


def test_split_golden_assignments() -> None:
    split = resolve_split(
        {
            "contract": "sml-group-split-v2",
            "seed": 123,
            "train_weight": 7,
            "validation_weight": 2,
            "test_weight": 1,
        }
    )
    source = {"kind": "initial_setup"}
    np.testing.assert_array_equal(assign_groups(split, None, source, [0, 4, 10]), [0, 1, 2])


def test_split_supplied_uint64_addresses_preserve_order_and_multiplicity() -> None:
    split = resolve_split({
        "contract": "sml-group-split-v2",
        "seed": 2**64 - 1,
        "train_weight": 2**32 - 1,
        "validation_weight": 2**32 - 2,
        "test_weight": 2**32 - 3,
    })
    source = {
        "kind": "supplied_states",
        "artifact": {"kind": "sml-start-state-set-v2", "payload_sha256": "a" * 64},
    }
    # Pinned against the complete canonical-JSON SHA-256 address, not the batch implementation.
    coordinates = np.array([[0, 9, 10], [2**63, 2**64 - 1, 9]], dtype=np.uint64)
    np.testing.assert_array_equal(
        assign_groups(split, None, source, coordinates), [[2, 0, 1], [0, 0, 0]]
    )


def test_split_resolution_is_idempotent_and_rejects_noncanonical_seed_strings() -> None:
    raw = {
        "contract": "sml-group-split-v2",
        "seed": (1 << 64) - 1,
        "train_weight": 7,
        "validation_weight": 2,
        "test_weight": 1,
    }
    resolved = resolve_split(raw)
    assert resolve_split(resolved) == resolved
    assert resolve_split({**raw, "seed": 0}) == resolve_split({**raw, "seed": "0"})

    for seed in ("", "00", "01", "+1", "-1", " 1", "١"):
        with pytest.raises(ValueError, match="canonical uint64"):
            resolve_split({**raw, "seed": seed})
    with pytest.raises(ValueError, match="outside uint64"):
        resolve_split({**raw, "seed": str(1 << 64)})
    with pytest.raises(ValueError, match="train_weight must be a uint32"):
        resolve_split({**raw, "train_weight": "7"})


def test_prepare_cache_preserves_alignment_and_batches_ragged_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    monkeypatch.setattr(cache_module, "_PREPARATION_CHUNK_ROWS", 1)
    cache = prepare_training_cache(
        [source.root],
        resolve_split(TRAIN_ONLY),
        tmp_path / "cache",
        catalog_path=CATALOG,
    )

    assert cache.manifest["row_count"] == read_decisions(source.decision_parts).num_rows
    assert cache.manifest["split_row_counts"] == {
        "train": read_decisions(source.decision_parts).num_rows,
        "validation": 0,
        "test": 0,
    }
    assert cache.rows("train").tolist() == list(range(read_decisions(source.decision_parts).num_rows))
    counts = np.diff(cache_column(cache, "candidate_offsets"))
    assert counts.tolist() == read_decisions(source.decision_parts)["candidate_count"].to_pylist()
    source_targets = np.asarray(
        read_decisions(source.decision_parts)["policy_target"].combine_chunks().values.to_numpy(),
        dtype=np.float32,
    )
    assert np.array_equal(cache_column(cache, "policy_targets"), source_targets)
    # Native dense rows are the oracle, not a different read of the same cache.
    # Repeat and reorder decisions from different extraction chunks.
    selected = np.array([len(counts) - 1, 0, len(counts) - 1])
    native, _ = extract_feature_columns(
        read_decisions(source.decision_parts).take(selected), CATALOG, 120
    )
    packed = cache.batch(selected)
    for name, expected in native.items():
        if name == "candidate_offsets":
            continue
        if name == "entity_masks":
            np.testing.assert_array_equal(packed["entity_pad_index"], np.flatnonzero(expected))
            continue
        if name == "entity_tokens":
            expected = expected[native["entity_masks"]]
        np.testing.assert_array_equal(packed[name], expected, strict=True)

    batch_rows = np.asarray([0, 1], dtype=np.int64)
    batch = cache.batch(batch_rows)
    assert batch["entity_tokens"].shape[1] == ENTITY_WIDTH
    batch_counts = counts[batch_rows]
    width = int(batch_counts.max())
    total_candidates = int(batch_counts.sum())
    assert batch["candidate_action_tokens"].shape == (total_candidates, CANDIDATE_WIDTH)
    assert batch["entity_reference_indices"].shape == (
        total_candidates,
        CANDIDATE_REFERENCE_WIDTH,
    )
    assert batch["policy_targets"].shape == (total_candidates,)
    assert batch["action_masks"].shape == (2, width)
    assert batch["action_masks"].sum(axis=1).tolist() == batch_counts.tolist()

    expected_candidates = np.zeros(
        (len(batch_rows), width, CANDIDATE_WIDTH),
        dtype=cache_column(cache, "candidate_action_tokens").dtype,
    )
    expected_references = np.full(
        (len(batch_rows), width, CANDIDATE_REFERENCE_WIDTH),
        -1,
        dtype=cache_column(cache, "entity_reference_indices").dtype,
    )
    packed_candidates = []
    packed_references = []
    packed_policy_targets = []
    offsets = cache_column(cache, "candidate_offsets")
    for output_row, cache_row in enumerate(batch_rows):
        begin = int(offsets[cache_row])
        end = int(offsets[cache_row + 1])
        count = end - begin
        packed_candidates.append(cache_column(cache, "candidate_action_tokens")[begin:end])
        packed_references.append(cache_column(cache, "entity_reference_indices")[begin:end])
        packed_policy_targets.append(cache_column(cache, "policy_targets")[begin:end])
        expected_candidates[output_row, :count] = packed_candidates[-1]
        expected_references[output_row, :count] = packed_references[-1]
    assert np.array_equal(
        batch["candidate_action_tokens"],
        np.concatenate(packed_candidates, axis=0),
    )
    assert np.array_equal(
        batch["entity_reference_indices"],
        np.concatenate(packed_references, axis=0),
    )
    assert np.array_equal(
        batch["policy_targets"],
        np.concatenate(packed_policy_targets, axis=0),
    )
    expected_masks = np.arange(width, dtype=np.int64)[None, :] < batch_counts[:, None]
    assert np.array_equal(batch["action_masks"], expected_masks)
    # candidate_pad_index is the whole packing contract: it must place every
    # packed row on the padded grid the model's logits and targets live on.
    placed_candidates = np.zeros_like(expected_candidates).reshape(-1, CANDIDATE_WIDTH)
    placed_candidates[batch["candidate_pad_index"]] = batch["candidate_action_tokens"]
    placed_references = np.full_like(expected_references, -1).reshape(
        -1, CANDIDATE_REFERENCE_WIDTH
    )
    placed_references[batch["candidate_pad_index"]] = batch[
        "entity_reference_indices"
    ]
    assert np.array_equal(
        placed_candidates.reshape(expected_candidates.shape), expected_candidates
    )
    assert np.array_equal(
        placed_references.reshape(expected_references.shape), expected_references
    )


def _expected_padded_policy_targets(cache, row_indices: np.ndarray) -> np.ndarray:
    """The padded policy-target grid, built straight from candidate_offsets and the
    flat cache arrays -- independent of PreparedCache.batch and the expansion."""
    offsets = cache_column(cache, "candidate_offsets")
    counts = (offsets[row_indices + 1] - offsets[row_indices]).astype(np.int64)
    padded = np.zeros(
        (len(row_indices), int(counts.max())),
        dtype=cache_column(cache, "policy_targets").dtype,
    )
    for output_row, cache_row in enumerate(row_indices):
        begin = int(offsets[cache_row])
        end = int(offsets[cache_row + 1])
        padded[output_row, : end - begin] = cache_column(cache, "policy_targets")[begin:end]
    return padded


def _assert_packed_batch_places_every_candidate(cache, row_indices: np.ndarray) -> None:
    batch = cache.batch(row_indices)
    expanded = expand_policy_targets(
        {
            name: torch.from_numpy(batch[name])
            for name in (
                "candidate_action_tokens",
                "candidate_pad_index",
                "policy_targets",
                "action_masks",
            )
        }
    )
    expected = _expected_padded_policy_targets(cache, row_indices)
    assert expanded["policy_targets"].numpy().tobytes() == expected.tobytes()
    # Packed rows stay packed; only the targets take the padded layout.
    assert expanded["candidate_action_tokens"].shape[0] == len(
        batch["candidate_pad_index"]
    )


def test_packed_batch_pads_to_the_batch_maximum_candidate_width(
    tmp_path: Path,
) -> None:
    source = generate_supervised_source(
        source_request(group_count=5), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root],
        resolve_split(TRAIN_ONLY),
        tmp_path / "cache",
        catalog_path=CATALOG,
    )
    counts = np.diff(cache_column(cache, "candidate_offsets"))
    widest_row = int(counts.argmax())
    row_indices = np.asarray(
        sorted({0, widest_row, cache.manifest["row_count"] - 1}), dtype=np.int64
    )
    batch = cache.batch(row_indices)
    assert batch["action_masks"].shape[1] == int(counts.max())
    _assert_packed_batch_places_every_candidate(cache, row_indices)


def test_packed_batch_final_partial_batch_smaller_than_configured_batch_size(
    tmp_path: Path,
) -> None:
    configured_batch_size = 32
    source = generate_supervised_source(
        source_request(group_count=5), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root],
        resolve_split(TRAIN_ONLY),
        tmp_path / "cache",
        catalog_path=CATALOG,
    )
    row_count = cache.manifest["row_count"]
    final_batch_start = (row_count // configured_batch_size) * configured_batch_size
    row_indices = np.arange(final_batch_start, row_count, dtype=np.int64)
    assert 0 < len(row_indices) < configured_batch_size
    _assert_packed_batch_places_every_candidate(cache, row_indices)


def test_packed_batch_single_row_batch(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root],
        resolve_split(TRAIN_ONLY),
        tmp_path / "cache",
        catalog_path=CATALOG,
    )
    row_indices = np.asarray([0], dtype=np.int64)
    batch = cache.batch(row_indices)
    assert batch["action_masks"].shape[0] == 1
    assert np.all(batch["action_masks"])
    _assert_packed_batch_places_every_candidate(cache, row_indices)


@pytest.mark.parametrize(
    "mismatched_field", ["candidate_action_tokens", "policy_targets"]
)
def test_policy_target_expansion_rejects_packed_columns_that_disagree(
    mismatched_field: str,
) -> None:
    """A decision row with zero candidates can never reach the expansion: cache
    validation (open_prepared_cache) rejects any row whose candidate_offsets diff is
    <= 0 with "prepared cache candidate offsets are invalid", so PreparedCache.batch
    never emits a row with no candidates and action_masks is never all-False for a
    row. What remains reachable is a packed column disagreeing with the padded
    positions, which this exercises directly on a hand-built batch.
    """
    packed = {
        "candidate_action_tokens": torch.zeros(
            (5, CANDIDATE_WIDTH), dtype=torch.float32
        ),
        "candidate_pad_index": torch.tensor([0, 1, 3, 4, 5], dtype=torch.int64),
        "policy_targets": torch.zeros((5,), dtype=torch.float32),
        "action_masks": torch.tensor([[True, True, False], [True, True, True]]),
    }
    packed[mismatched_field] = packed[mismatched_field][:-1]
    with pytest.raises(ValueError):
        expand_policy_targets(packed)


def test_multi_source_cache_streams_bounded_chunks_and_discards_failed_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_published = generate_supervised_source(
        source_request(), tmp_path / "source-a", catalog_path=CATALOG
    )
    first = open_supervised_source(first_published.root)
    second_request = source_request()
    second_request["execution_root"] += 1
    second_published = generate_supervised_source(
        second_request, tmp_path / "source-b", catalog_path=CATALOG
    )
    second = open_supervised_source(second_published.root)
    split = resolve_split(TRAIN_ONLY)
    first_only = prepare_training_cache(
        [first.root], split, tmp_path / "cache-a", catalog_path=CATALOG
    )
    second_only = prepare_training_cache(
        [second.root], split, tmp_path / "cache-b", catalog_path=CATALOG
    )
    prepared_rows: list[int] = []
    released_parts: list[int] = []
    prepare_chunk = cache_module._prepare_chunk

    class TrackedPart(dict[str, np.ndarray]):
        def __del__(self) -> None:
            released_parts.append(1)

    def record_chunk(*args, **kwargs):
        assert len(released_parts) == len(prepared_rows)
        decisions = args[2] if len(args) > 2 else kwargs["decisions"]
        prepared_rows.append(decisions.num_rows)
        extracted, part = prepare_chunk(*args, **kwargs)
        return TrackedPart(extracted), part

    monkeypatch.setattr(cache_module, "_prepare_chunk", record_chunk)
    monkeypatch.setattr(cache_module, "_PREPARATION_CHUNK_ROWS", 1)
    cache = prepare_training_cache(
        [first.root, second.root], split, tmp_path / "cache", catalog_path=CATALOG
    )

    assert prepared_rows
    assert max(prepared_rows) == 1
    assert len(released_parts) == len(prepared_rows)

    source_index = cache_column(cache, "source_index")
    boundary = len(cache_column(first_only, "source_index"))
    assert len(source_index) == boundary + len(cache_column(second_only, "source_index"))
    assert source_index[:boundary].tolist() == [0] * boundary
    assert source_index[boundary:].tolist() == [1] * (len(source_index) - boundary)
    first_starts = set(first.episodes["start_coordinate"].to_pylist())
    second_starts = set(second.episodes["start_coordinate"].to_pylist())
    assert first_starts and not first_starts & second_starts
    row_starts = cache_column(cache, "start_coordinate")
    assert set(row_starts[:boundary].tolist()) <= first_starts
    assert set(row_starts[boundary:].tolist()) <= second_starts

    offsets = cache_column(cache, "candidate_offsets")
    assert int(offsets[boundary]) == int(cache_column(first_only, "candidate_offsets")[-1])
    packed = (
        "candidate_action_tokens",
        "entity_reference_indices",
        "eligible_nobles",
        "policy_targets",
    )
    for begin, reference in ((0, first_only), (boundary, second_only)):
        rows = len(cache_column(reference, "source_index"))
        assert np.array_equal(cache_column(cache, "pool_card_tokens"), cache_column(reference, "pool_card_tokens"))
        for name, expected in cache_columns(reference).items():
            if name in packed or name in {"candidate_offsets", "source_index", "pool_card_tokens"}:
                continue
            assert np.array_equal(cache_column(cache, name)[begin : begin + rows], expected), name
        assert np.array_equal(
            offsets[begin : begin + rows + 1] - offsets[begin],
            cache_column(reference, "candidate_offsets"),
        )
        candidates = slice(int(offsets[begin]), int(offsets[begin + rows]))
        for name in packed:
            assert np.array_equal(
                cache_column(cache, name)[candidates], cache_column(reference, name)
            ), name

    failing_cache_root = tmp_path / "failing-cache"
    calls = 0

    def fail_after_first_chunk(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected extraction failure")
        return prepare_chunk(*args, **kwargs)

    monkeypatch.setattr(cache_module, "_prepare_chunk", fail_after_first_chunk)
    with pytest.raises(RuntimeError, match="injected extraction failure"):
        prepare_training_cache(
            [first.root, second.root],
            split,
            failing_cache_root,
            catalog_path=CATALOG,
        )
    # Neither a partial segment nor a window survives the failure.
    assert [item for item in failing_cache_root.rglob("*") if item.is_file()] == []


def test_routed_sources_sharing_start_provenance_are_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two teachers over the same start states are the same games in both splits."""
    train_request = source_request(group_count=2)
    holdout_request = source_request(group_count=2)
    holdout_request["matchups"][0]["teacher_a"] = teacher(depth=3)
    train = generate_supervised_source(
        train_request, tmp_path / "train", catalog_path=CATALOG
    )
    holdout = generate_supervised_source(
        holdout_request, tmp_path / "holdout", catalog_path=CATALOG
    )
    shared = set(
        open_supervised_source(train.root).episodes["start_coordinate"].to_pylist()
    ) & set(
        open_supervised_source(holdout.root).episodes["start_coordinate"].to_pylist()
    )
    assert shared
    split = {
        "contract": "sml-group-split-v2",
        "seed": 123,
        "train_weight": 0,
        "validation_weight": 0,
        "test_weight": 0,
        "routes": [
            {"payload_sha256": train.artifact_ref["payload_sha256"], "split": "train"},
            {"payload_sha256": holdout.artifact_ref["payload_sha256"], "split": "test"},
        ],
    }

    with monkeypatch.context() as unchecked:
        unchecked.setattr(composition_module, "_validate_split_provenance", lambda *_: None)
        leaked = prepare_training_cache(
            [train.root, holdout.root], split, tmp_path / "cache", catalog_path=CATALOG
        )
    starts, codes = cache_column(leaked, "start_coordinate"), cache_column(leaked, "split")
    assert set(starts[codes == 0].tolist()) & set(starts[codes == 2].tolist())

    # The leaked cache has this preparation's own key, so reuse must not return it.
    with pytest.raises(ValueError, match="more than one split"):
        prepare_training_cache(
            [train.root, holdout.root], split, tmp_path / "cache", catalog_path=CATALOG
        )


def test_cache_reuse_and_rebuild_keep_key_and_semantics(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache_root = tmp_path / "cache"
    first = prepare_training_cache(
        [source.root], TRAIN_ONLY, cache_root, catalog_path=CATALOG
    )
    expected = {name: np.array(value) for name, value in cache_columns(first).items()}
    reused = prepare_training_cache(
        [source.root], TRAIN_ONLY, cache_root, catalog_path=CATALOG
    )
    assert reused.root == first.root

    shutil.rmtree(first.root)
    rebuilt = prepare_training_cache(
        [source.root], TRAIN_ONLY, cache_root, catalog_path=CATALOG
    )
    assert rebuilt.cache_key == first.cache_key
    for name, value in cache_columns(rebuilt).items():
        assert np.array_equal(value, expected[name])


def test_sliding_window_extracts_only_its_new_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A window sharing sources with a prepared one reuses their segments untouched and
    extracts only the sources it adds, with the rows a fresh preparation gives."""
    sources = []
    for offset in range(3):
        request = source_request()
        request["execution_root"] += offset
        sources.append(
            generate_supervised_source(request, tmp_path / f"source-{offset}", catalog_path=CATALOG)
        )
    split = resolve_split(TRAIN_ONLY)
    cache_root = tmp_path / "cache"
    first = prepare_training_cache(
        [sources[0].root, sources[1].root], split, cache_root, catalog_path=CATALOG
    )
    shared = cache_root / "segments" / first.manifest["segments"][1]
    shared_files = {item.name: item.stat().st_mtime_ns for item in shared.iterdir()}
    extracted: list[str] = []
    prepare_chunk = cache_module._prepare_chunk

    def record_source(source, *args, **kwargs):
        extracted.append(source.manifest["payload_sha256"])
        return prepare_chunk(source, *args, **kwargs)

    monkeypatch.setattr(cache_module, "_prepare_chunk", record_source)
    window = prepare_training_cache(
        [sources[1].root, sources[2].root], split, cache_root, catalog_path=CATALOG
    )
    assert set(extracted) == {sources[2].manifest["payload_sha256"]}
    assert {item.name: item.stat().st_mtime_ns for item in shared.iterdir()} == shared_files
    monkeypatch.setattr(cache_module, "_prepare_chunk", prepare_chunk)
    fresh = prepare_training_cache(
        [sources[1].root, sources[2].root], split, tmp_path / "fresh", catalog_path=CATALOG
    )
    for name, value in cache_columns(fresh).items():
        assert np.array_equal(cache_column(window, name), value), name


@pytest.mark.parametrize("corruption", ["truncated_segment_array", "invalid_window_manifest"])
def test_cache_rebuilds_structural_corruption(
    tmp_path: Path, corruption: str
) -> None:
    source = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache_root = tmp_path / "cache"
    first = prepare_training_cache(
        [source.root], TRAIN_ONLY, cache_root, catalog_path=CATALOG
    )
    expected = {name: np.array(value) for name, value in cache_columns(first).items()}
    if corruption == "truncated_segment_array":
        segment = cache_root / "segments" / first.manifest["segments"][0]
        (segment / "entity_tokens.npy").write_bytes(b"")
    else:
        (first.root / "manifest.json").write_text("null")

    rebuilt = prepare_training_cache(
        [source.root], TRAIN_ONLY, cache_root, catalog_path=CATALOG
    )
    assert rebuilt.root == first.root
    assert rebuilt.cache_key == first.cache_key
    for name, value in cache_columns(rebuilt).items():
        assert np.array_equal(value, expected[name])


def test_both_orientations_of_each_group_share_one_enabled_split(
    tmp_path: Path,
) -> None:
    published = generate_supervised_source(
        source_request(group_count=2), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    coordinates = source.episodes["start_coordinate"].to_pylist()[::2]
    for seed in range(1000):
        candidate = {
            "contract": "sml-group-split-v2",
            "seed": seed,
            "train_weight": 1,
            "validation_weight": 1,
            "test_weight": 0,
        }
        resolved = resolve_split(candidate)
        assigned = assign_groups(
            resolved, source.manifest["payload_sha256"], source.manifest["start_source"], coordinates
        )
        if set(assigned) == {0, 1}:
            break
    else:
        raise AssertionError("failed to find a two-split seed")

    cache = prepare_training_cache(
        [source.root], candidate, tmp_path / "cache", catalog_path=CATALOG
    )
    decision_counts = source.episodes["decision_count"].to_pylist()
    position = 0
    for group in range(2):
        group_rows = sum(decision_counts[group * 2 : group * 2 + 2])
        assert np.all(
            cache_column(cache, "split")[position : position + group_rows] == assigned[group]
        )
        position += group_rows
    assert cache.manifest["split_row_counts"]["train"] > 0
    assert cache.manifest["split_row_counts"]["validation"] > 0


def test_preparation_rejects_duplicate_sources(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    with pytest.raises(ValueError, match="duplicate-free"):
        prepare_training_cache(
            [source.root, source.root],
            TRAIN_ONLY,
            tmp_path / "cache",
            catalog_path=CATALOG,
        )


def test_preparation_excludes_max_game_plies_episodes(tmp_path: Path) -> None:
    request = source_request()
    request["max_game_plies"] = 2
    published = generate_supervised_source(
        request, tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)

    assert source.episodes["terminal_reason"].to_pylist() == [1, 1]
    assert source.episodes["winner_seat"].to_pylist() == [None, None]
    with pytest.raises(ValueError, match="no ordinary-terminal rows"):
        prepare_training_cache(
            [source.root], TRAIN_ONLY, tmp_path / "cache", catalog_path=CATALOG
        )


def test_group_level_eligibility_drops_the_whole_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = generate_supervised_source(
        source_request(group_count=2), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    reasons = source.episodes["terminal_reason"].to_pylist()
    winners = source.episodes["winner_seat"].to_pylist()
    # Group 0's orientation-1 episode times out; its seat-swapped twin (orientation
    # 0) is still ordinary-terminal, but group-level eligibility must drop the
    # *entire* group 0, not just its non-terminal half.
    reasons[1] = 1
    winners[1] = None
    episodes = source.episodes.set_column(
        source.episodes.schema.get_field_index("terminal_reason"),
        "terminal_reason",
        pa.array(reasons, type=pa.uint8()),
    ).set_column(
        source.episodes.schema.get_field_index("winner_seat"),
        "winner_seat",
        pa.array(winners, type=pa.uint8()),
    )
    mixed = replace(source, episodes=episodes)
    monkeypatch.setattr(cache_module, "open_pv_source", lambda _path: mixed)

    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY, tmp_path / "cache", catalog_path=CATALOG
    )
    kept = read_decisions(source.decision_parts).filter(
        pa.array(
            [group_id == 1 for group_id in read_decisions(source.decision_parts)["group_id"].to_pylist()],
            type=pa.bool_(),
        )
    )
    assert cache.manifest["row_count"] == kept.num_rows
    assert kept.num_rows > 0
    assert set(cache_column(cache, "orientation").tolist()) == {0, 1}
    assert np.array_equal(
        cache_column(cache, "decision_ordinal"),
        np.asarray(kept["decision_ordinal"].to_pylist(), dtype=np.uint32),
    )
    assert np.all(cache_column(cache, "source_index") == 0)


def test_prepared_cache_wdl_target_reflects_draw_win_and_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = generate_supervised_source(
        source_request(group_count=2), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    winners = source.episodes["winner_seat"].to_pylist()
    group_ids = source.episodes["group_id"].to_pylist()
    orientations = source.episodes["orientation"].to_pylist()
    for index, (group_id, orientation) in enumerate(zip(group_ids, orientations)):
        if group_id == 0 and orientation == 0:
            winners[index] = 0
        elif group_id == 0 and orientation == 1:
            winners[index] = None
    episodes = source.episodes.set_column(
        source.episodes.schema.get_field_index("winner_seat"),
        "winner_seat",
        pa.array(winners, type=pa.uint8()),
    )
    edited = replace(source, episodes=episodes)
    monkeypatch.setattr(cache_module, "open_pv_source", lambda _path: edited)

    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY, tmp_path / "cache", catalog_path=CATALOG
    )

    current_player = np.asarray(
        read_decisions(source.decision_parts)["observation"]
        .combine_chunks()
        .field("current_player")
        .to_pylist()
    )
    decision_group_id = np.asarray(read_decisions(source.decision_parts)["group_id"].to_pylist())
    decision_orientation = np.asarray(read_decisions(source.decision_parts)["orientation"].to_pylist())

    drawn = (decision_group_id == 0) & (decision_orientation == 1)
    winner_is_acting = (
        (decision_group_id == 0) & (decision_orientation == 0) & (current_player == 0)
    )
    winner_is_opponent = (
        (decision_group_id == 0) & (decision_orientation == 0) & (current_player == 1)
    )
    assert drawn.any()
    assert winner_is_acting.any()
    assert winner_is_opponent.any()
    assert np.all(cache_column(cache, "wdl_target")[drawn] == 1)
    assert np.all(cache_column(cache, "wdl_target")[winner_is_acting] == 2)
    assert np.all(cache_column(cache, "wdl_target")[winner_is_opponent] == 0)


def test_open_cache_rejects_unnamed_file(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY, tmp_path / "cache", catalog_path=CATALOG
    )
    (cache.root / "extra.npy").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="unnamed"):
        open_prepared_cache(cache.root)


def test_split_route_hit_bypasses_weights_even_at_zero_weight() -> None:
    digest = "c" * 64
    split = resolve_split(
        {
            "contract": "sml-group-split-v2",
            "seed": 5,
            "train_weight": 1,
            "validation_weight": 0,
            "test_weight": 0,
            "routes": [{"payload_sha256": digest, "split": "validation"}],
        }
    )
    np.testing.assert_array_equal(
        assign_groups(split, digest, {"kind": "initial_setup"}, [7, 7, 0, 2**64 - 1]),
        [1, 1, 1, 1],
    )


def test_split_route_miss_still_follows_the_weighted_hash() -> None:
    with_route = resolve_split(
        {
            "contract": "sml-group-split-v2",
            "seed": 999,
            "train_weight": 3,
            "validation_weight": 1,
            "test_weight": 1,
            "routes": [{"payload_sha256": "a" * 64, "split": "test"}],
        }
    )
    without_routes = resolve_split(
        {
            "contract": "sml-group-split-v2",
            "seed": 999,
            "train_weight": 3,
            "validation_weight": 1,
            "test_weight": 1,
        }
    )
    source = {"kind": "initial_setup"}
    unrouted_digest = "b" * 64
    np.testing.assert_array_equal(
        assign_groups(with_route, unrouted_digest, source, [42, 0, 42]),
        assign_groups(without_routes, None, source, [42, 0, 42]),
    )


def test_split_rejects_duplicate_route_digests() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        resolve_split(
            {
                "contract": "sml-group-split-v2",
                "seed": 1,
                "train_weight": 1,
                "validation_weight": 0,
                "test_weight": 0,
                "routes": [
                    {"payload_sha256": "d" * 64, "split": "train"},
                    {"payload_sha256": "d" * 64, "split": "test"},
                ],
            }
        )


def test_split_rejects_missing_digest_when_routes_are_configured() -> None:
    split = resolve_split(
        {
            "contract": "sml-group-split-v2",
            "seed": 1,
            "train_weight": 1,
            "validation_weight": 0,
            "test_weight": 0,
            "routes": [{"payload_sha256": "e" * 64, "split": "train"}],
        }
    )
    with pytest.raises(ValueError, match="payload_sha256 is required"):
        assign_groups(split, None, {"kind": "initial_setup"}, [1])


def test_split_rejects_zero_weight_sum_on_the_hash_path() -> None:
    split = resolve_split(
        {
            "contract": "sml-group-split-v2",
            "seed": 1,
            "train_weight": 0,
            "validation_weight": 0,
            "test_weight": 0,
        }
    )
    with pytest.raises(ValueError, match="weights sum to zero"):
        assign_groups(split, None, {"kind": "initial_setup"}, [1])
    np.testing.assert_array_equal(
        assign_groups(split, None, {"kind": "initial_setup"}, []), np.empty(0, dtype=np.uint8)
    )


def test_prepared_cache_identity_arrays_match_source_decisions(tmp_path: Path) -> None:
    published = generate_supervised_source(
        source_request(group_count=2), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY, tmp_path / "cache", catalog_path=CATALOG
    )
    starts = {
        (row["group_id"], row["orientation"]): row["start_coordinate"]
        for row in source.episodes.select(
            ["group_id", "orientation", "start_coordinate"]
        ).to_pylist()
    }
    keys = read_decisions(source.decision_parts).select(["group_id", "orientation"]).to_pylist()
    expected_start = [starts[(row["group_id"], row["orientation"])] for row in keys]

    assert cache_column(cache, "start_coordinate").dtype == np.uint64
    assert cache_column(cache, "orientation").dtype == np.uint8
    assert cache_column(cache, "decision_ordinal").dtype == np.uint32
    assert cache_column(cache, "start_coordinate").tolist() == expected_start
    assert (
        cache_column(cache, "orientation").tolist()
        == read_decisions(source.decision_parts)["orientation"].to_pylist()
    )
    assert (
        cache_column(cache, "decision_ordinal").tolist()
        == read_decisions(source.decision_parts)["decision_ordinal"].to_pylist()
    )


def _sampling_recipe(seed: int, train: dict | None) -> dict:
    return {
        "contract": "sml-cache-sampling-v1",
        "seed": seed,
        "train": train,
        "validation": None,
        "test": None,
    }


def _identity_triples(cache) -> set[tuple[int, int, int]]:
    return set(
        zip(
            cache_column(cache, "start_coordinate").tolist(),
            cache_column(cache, "orientation").tolist(),
            cache_column(cache, "decision_ordinal").tolist(),
        )
    )


@pytest.mark.parametrize("seed", [0, 9, 10, 2**64 - 1])
@pytest.mark.parametrize("quota", [None, 0, 2, 4])
def test_sampling_preserves_canonical_rank_membership(seed: int, quota: int | None) -> None:
    # Pooled duplicates exercise stable ties; boundary values exercise decimal addresses.
    identities = [
        (coordinate, orientation, ordinal)
        for coordinate in (0, 9, 10, 2**64 - 1)
        for orientation in (0, 1)
        for ordinal in (0, 9, 10, 2**32 - 1)
    ]
    identities += identities[::7]
    np.random.default_rng(17).shuffle(identities)

    def rank(kind: str, identity: tuple[int, int, int]) -> bytes:
        coordinate, orientation, ordinal = identity
        address = {
            "contract": "sml-cache-sampling-v1",
            "seed": str(seed),
            "kind": kind,
            "start_coordinate": str(coordinate),
        }
        if kind != "group":
            address.update(orientation=orientation, decision_ordinal=ordinal)
        return hashlib.sha256(canonical_json_bytes(address)).digest()[:16]

    groups = sorted(
        {row[0] for row in identities},
        key=lambda coordinate: (rank("group", (coordinate, 0, 0)), coordinate),
    )
    groups = groups if quota is None else groups[:quota]
    eligible = [i for i, row in enumerate(identities) if row[0] in groups]
    games = {identities[i][:2] for i in eligible}
    anchors = {
        min(
            (i for i in eligible if identities[i][:2] == game),
            key=lambda i: (rank("anchor", identities[i]), identities[i][2], i),
        )
        for game in games
    }
    fill = sorted(
        set(eligible) - anchors,
        key=lambda i: (rank("row", identities[i]), identities[i], i),
    )
    # Strided, read-only columns must reach native code without scalar conversion.
    columns = [
        np.asarray([row[field] for row in identities for _ in range(2)], dtype=dtype)[::2]
        for field, dtype in enumerate((np.uint64, np.uint8, np.uint32))
    ]
    for column in columns:
        column.flags.writeable = False
    for budget in (None, 0, len(anchors), len(anchors) + 1, len(eligible), len(eligible) + 1):
        recipe = resolve_sampling(_sampling_recipe(seed, {"group_quota": quota, "row_budget": budget}))
        if budget is not None and budget < len(anchors):
            with pytest.raises(ValueError, match="train split row_budget is below"):
                select_retained_rows(recipe, "train", *columns)
        elif budget is not None and budget > len(eligible):
            with pytest.raises(ValueError, match="train split row_budget exceeds"):
                select_retained_rows(recipe, "train", *columns)
        else:
            chosen = set(eligible) if budget is None else anchors | set(fill[:budget - len(anchors)])
            expected = np.array([i in chosen for i in range(len(identities))])
            np.testing.assert_array_equal(select_retained_rows(recipe, "train", *columns), expected)


def test_sampling_empty_rows_and_infeasible_group_quota() -> None:
    columns = (np.array([], dtype=np.uint64), np.array([], dtype=np.uint8),
               np.array([], dtype=np.uint32))
    recipe = resolve_sampling(_sampling_recipe(0, {"group_quota": 0, "row_budget": 0}))
    np.testing.assert_array_equal(select_retained_rows(recipe, "train", *columns), [])
    recipe["train"]["group_quota"] = 1
    with pytest.raises(ValueError, match="train split has fewer admissible groups"):
        select_retained_rows(recipe, "train", *columns)


def test_sampling_nests_groups_anchors_and_fill_by_construction(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(group_count=8), tmp_path / "source", catalog_path=CATALOG
    )
    seed = 20260822111

    def cache_for(name: str, group_quota: int, row_budget: int | None):
        return prepare_training_cache(
            [source.root],
            TRAIN_ONLY,
            tmp_path / name,
            sampling=_sampling_recipe(
                seed, {"group_quota": group_quota, "row_budget": row_budget}
            ),
            catalog_path=CATALOG,
        )

    # 1) group_quota nesting: with no row_budget every row of a retained group is
    # kept, and group ranking never depends on the quota, so a smaller quota's
    # retained groups (and therefore rows) are an exact subset of a larger quota's.
    small_quota, large_quota = 2, 5
    small_groups = cache_for("small-groups", small_quota, None)
    large_groups = cache_for("large-groups", large_quota, None)
    small_starts = set(cache_column(small_groups, "start_coordinate").tolist())
    large_starts = set(cache_column(large_groups, "start_coordinate").tolist())
    assert len(small_starts) == small_quota
    assert len(large_starts) == large_quota
    assert small_starts <= large_starts
    assert _identity_triples(small_groups) <= _identity_triples(large_groups)

    # 2) anchors are stable across group_quota: a game's anchor depends only on
    # (seed, game identity), never on how many *other* groups are also retained.
    # row_budget == 2 * group_quota forces zero fill, isolating the anchor rows.
    small_anchors = cache_for("small-anchors", small_quota, 2 * small_quota)
    large_anchors = cache_for("large-anchors", large_quota, 2 * large_quota)
    assert len(_identity_triples(small_anchors)) == 2 * small_quota
    assert _identity_triples(small_anchors) <= _identity_triples(large_anchors)

    # 3) fill nesting at a *fixed* group_quota: the fill candidate pool (non-anchor
    # rows of the retained groups) never depends on row_budget, so a smaller
    # budget's rows are a strict prefix of a larger budget's.
    fixed_quota = 3
    anchor_count = 2 * fixed_quota
    unrestricted = cache_for("unrestricted", fixed_quota, None)
    total_available = unrestricted.manifest["row_count"]
    small_budget = anchor_count + min(5, total_available - anchor_count)
    large_budget = anchor_count + min(15, total_available - anchor_count)
    assert anchor_count <= small_budget <= large_budget <= total_available
    budget_small = cache_for("budget-small", fixed_quota, small_budget)
    budget_large = cache_for("budget-large", fixed_quota, large_budget)
    assert budget_small.manifest["row_count"] == small_budget
    assert budget_large.manifest["row_count"] == large_budget
    assert _identity_triples(budget_small) <= _identity_triples(budget_large)
    assert _identity_triples(budget_small) <= _identity_triples(unrestricted)


def test_sampling_realises_exact_group_and_row_counts(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(group_count=8), tmp_path / "source", catalog_path=CATALOG
    )
    group_quota = 4
    seed = 5150

    unrestricted = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "unrestricted",
        sampling=_sampling_recipe(
            seed, {"group_quota": group_quota, "row_budget": None}
        ),
        catalog_path=CATALOG,
    )
    total_available = unrestricted.manifest["row_count"]
    row_budget = 2 * group_quota + min(20, total_available - 2 * group_quota)

    cache = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "cache",
        sampling=_sampling_recipe(
            seed, {"group_quota": group_quota, "row_budget": row_budget}
        ),
        catalog_path=CATALOG,
    )
    assert cache.manifest["row_count"] == row_budget
    assert cache.manifest["split_row_counts"]["train"] == row_budget
    assert len(set(cache_column(cache, "start_coordinate").tolist())) == group_quota


def test_sampling_guarantees_at_least_one_row_per_retained_game(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(group_count=8), tmp_path / "source", catalog_path=CATALOG
    )
    group_quota = 5
    row_budget = 2 * group_quota  # exactly one anchor row per game, zero fill
    cache = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "cache",
        sampling=_sampling_recipe(
            271828, {"group_quota": group_quota, "row_budget": row_budget}
        ),
        catalog_path=CATALOG,
    )
    assert cache.manifest["row_count"] == row_budget
    games = set(
        zip(
            cache_column(cache, "start_coordinate").tolist(),
            cache_column(cache, "orientation").tolist(),
        )
    )
    assert len(games) == row_budget
    assert len(set(cache_column(cache, "start_coordinate").tolist())) == group_quota


def test_sampling_is_deterministic_across_independent_runs(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(group_count=8), tmp_path / "source", catalog_path=CATALOG
    )
    group_quota = 4
    seed = 8675309

    unrestricted = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "unrestricted",
        sampling=_sampling_recipe(
            seed, {"group_quota": group_quota, "row_budget": None}
        ),
        catalog_path=CATALOG,
    )
    total_available = unrestricted.manifest["row_count"]
    row_budget = 2 * group_quota + min(20, total_available - 2 * group_quota)
    recipe = _sampling_recipe(
        seed, {"group_quota": group_quota, "row_budget": row_budget}
    )

    first = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "cache-a",
        sampling=recipe,
        catalog_path=CATALOG,
    )
    second = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "cache-b",
        sampling=recipe,
        catalog_path=CATALOG,
    )
    assert first.cache_key == second.cache_key
    for name in ("start_coordinate", "orientation", "decision_ordinal", "split"):
        assert np.array_equal(cache_column(first, name), cache_column(second, name))


def test_sampling_rejects_infeasible_quotas_and_budgets(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(group_count=2), tmp_path / "source", catalog_path=CATALOG
    )

    with pytest.raises(ValueError, match="fewer admissible groups"):
        prepare_training_cache(
            [source.root],
            TRAIN_ONLY,
            tmp_path / "cache-a",
            sampling=_sampling_recipe(1, {"group_quota": 3, "row_budget": None}),
            catalog_path=CATALOG,
        )
    with pytest.raises(ValueError, match="below the number of retained games"):
        prepare_training_cache(
            [source.root],
            TRAIN_ONLY,
            tmp_path / "cache-b",
            sampling=_sampling_recipe(1, {"group_quota": 2, "row_budget": 3}),
            catalog_path=CATALOG,
        )
    total = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "cache-c",
        sampling=_sampling_recipe(1, {"group_quota": 2, "row_budget": None}),
        catalog_path=CATALOG,
    ).manifest["row_count"]
    with pytest.raises(ValueError, match="exceeds the number of retained rows"):
        prepare_training_cache(
            [source.root],
            TRAIN_ONLY,
            tmp_path / "cache-d",
            sampling=_sampling_recipe(1, {"group_quota": 2, "row_budget": total + 1}),
            catalog_path=CATALOG,
        )


def test_fixed_row_sampling_rejects_more_than_sixty_percent_of_one_game(
    tmp_path: Path,
) -> None:
    published = generate_supervised_source(
        source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    columns = composition_module._planning_columns(source)
    eligible = composition_module.eligible_group_mask(source)[columns["group_id"]]
    retain = np.zeros(len(eligible), dtype=np.bool_)
    for episode in source.episodes.select(
        ["group_id", "orientation", "decision_count"]
    ).to_pylist():
        rows = np.flatnonzero(
            eligible
            & (columns["group_id"] == episode["group_id"])
            & (columns["orientation"] == episode["orientation"])
        )
        count = (
            1
            if episode["orientation"]
            else (3 * episode["decision_count"] + 4) // 5 + 1
        )
        retain[rows[:count]] = True
    split = resolve_split(TRAIN_ONLY)
    assignment = composition_module.split_sources([source], split)[0]
    plan = composition_module.SourcePlan(
        admitted=eligible,
        admitted_candidate_count=int(columns["candidate_count"][eligible].sum()),
        retain=retain,
        group_id=columns["group_id"][retain],
        orientation=columns["orientation"][retain],
        row_count=int(np.count_nonzero(retain)),
        split=assignment,
        winner_seats=np.zeros_like(assignment.start_coordinates, dtype=np.int16),
    )
    sampling = resolve_sampling(
        _sampling_recipe(7, {"group_quota": 1, "row_budget": plan.row_count})
    )

    with pytest.raises(ValueError, match="more than 60%"):
        composition_module._validate_sampling_postconditions([source], [plan], sampling)


def test_split_sampling_seed_override_freezes_holdout_selection() -> None:
    starts = np.arange(20, dtype=np.uint64)
    orientations = np.zeros(20, dtype=np.uint8)
    ordinals = np.zeros(20, dtype=np.uint32)
    override = resolve_sampling(
        {
            "contract": "sml-cache-sampling-v1",
            "seed": 11,
            "train": None,
            "validation": {"group_quota": 5, "row_budget": None, "seed": 99},
            "test": None,
        }
    )
    top_level = resolve_sampling(
        {
            "contract": "sml-cache-sampling-v1",
            "seed": 99,
            "train": None,
            "validation": {"group_quota": 5, "row_budget": None},
            "test": None,
        }
    )

    assert override["validation"]["seed"] == "99"
    assert np.array_equal(
        select_retained_rows(override, "validation", starts, orientations, ordinals),
        select_retained_rows(top_level, "validation", starts, orientations, ordinals),
    )


def test_unset_split_seed_preserves_v1_resolved_identity() -> None:
    resolved = resolve_sampling(
        {
            "contract": "sml-cache-sampling-v1",
            "seed": 17,
            "train": {"group_quota": 3, "row_budget": 9},
            "validation": {"group_quota": 2, "row_budget": None},
            "test": None,
        }
    )

    assert resolved == {
        "contract": "sml-cache-sampling-v1",
        "seed": "17",
        "train": {"group_quota": 3, "row_budget": 9},
        "validation": {"group_quota": 2, "row_budget": None},
        "test": None,
    }


def test_split_seed_resolved_sampling_is_idempotent() -> None:
    resolved = resolve_sampling(
        {
            "contract": "sml-cache-sampling-v1",
            "seed": 17,
            "train": {"group_quota": 3, "row_budget": 9},
            "validation": {"group_quota": 2, "row_budget": None, "seed": 23},
            "test": None,
        }
    )

    assert resolve_sampling(resolved) == resolved


def test_cache_with_split_seed_reopens_with_same_identity(tmp_path: Path) -> None:
    source = generate_supervised_source(
        source_request(group_count=2), tmp_path / "source", catalog_path=CATALOG
    )
    sampling = {
        "contract": "sml-cache-sampling-v1",
        "seed": 17,
        "train": {"group_quota": 2, "row_budget": None, "seed": 23},
        "validation": None,
        "test": None,
    }
    cache = prepare_training_cache(
        [source.root],
        TRAIN_ONLY,
        tmp_path / "cache",
        sampling=sampling,
        catalog_path=CATALOG,
    )

    reopened = open_prepared_cache(cache.root, cache.cache_key)

    assert reopened.cache_key == cache.cache_key
    assert reopened.manifest["inputs"]["sampling"]["train"]["seed"] == "23"
