from pathlib import Path

import numpy as np
import pytest

from splendor_ai.preparation.policy_targets import (
    NOISE_CLEANED_POLICY_TARGET_CONTRACT,
    REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
    noise_cleaned_targets,
    reference_softened_targets,
)

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from splendor_ai.training.checkpoint import export_onnx_model
from splendor_ai.preparation.cache import prepare_training_cache
from splendor_ai.sources.payload import read_decisions
from splendor_ai.sources.self_play import generate_self_play_source
from tests.helpers import TRAIN_ONLY_SPLIT, cache_column, cache_columns

CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def test_noisy_rows_train_on_effective_counts_at_the_clean_support_boundary() -> None:
    rows = [
        # (stored target, raw visits, noise visits, expected target)
        ([0.5, 0.5], [8, 8], [0, 0], [0.5, 0.5]),  # no noise: stored, even if visits differ
        ([0.75, 0.25], [12, 4], [10, 0], [2 / 6, 4 / 6]),  # clean 6 >= ceil(16/8) = 2
        ([0.9375, 0.0625], [15, 1], [14, 0], [0.5, 0.5]),  # clean 2 == 2: still clean
        ([1.0, 0.0], [17, 0], [16, 0], [1.0, 0.0]),  # clean 1 < ceil(17/8) = 3: raw
        ([0.25, 0.75], [0, 0], [0, 0], [0.25, 0.75]),  # resolved root without visits
    ]
    offsets = np.cumsum([0] + [len(row[0]) for row in rows])
    flat = [np.concatenate([row[index] for row in rows]) for index in range(4)]
    targets = noise_cleaned_targets(flat[0].astype(np.float32), offsets, flat[1], flat[2])
    np.testing.assert_allclose(targets, flat[3], atol=1e-7)


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    return float(-(p[p > 0] * np.log(p[p > 0])).sum())


def test_softening_lifts_only_narrow_rows_to_the_reference_share_without_reordering() -> None:
    """Visits [6, 3, 1, 0] with 2 noise visits on the first: a broad reference lifts the row
    to its share by mixing toward uniform, keeps the strict order and reaches the zero-count
    candidate; a row already broader than its floor keeps its cleaned counts; an ineligible
    row keeps its stored target; a row whose noise leaves no clean support softens its raw
    visits."""
    visits = np.array([6, 3, 1, 0, 5, 5, 1, 0, 8, 0], dtype=np.uint64)
    noise = np.array([2, 0, 0, 0, 0, 0, 0, 0, 8, 0], dtype=np.uint64)
    stored = np.array([0.6, 0.3, 0.1, 0.0, 1.0, 0.0, 0.5, 0.5, 1.0, 0.0], dtype=np.float32)
    offsets = np.array([0, 4, 6, 8, 10])
    reference = np.array([np.log(4.0), 0.1, 9.0, np.log(2.0)])
    targets, mix = reference_softened_targets(
        stored, offsets, visits, noise, np.array([True, True, False, True]), reference, 0.9
    )
    assert abs(_entropy(targets[8:]) - 0.9 * np.log(2.0)) < 1e-5
    assert targets[8] > targets[9] > 0
    first = targets[:4]
    assert abs(_entropy(first) - 0.9 * np.log(4.0)) < 1e-5
    assert first[0] > first[1] > first[2] > first[3] > 0
    assert 0 < mix[0] < 1
    np.testing.assert_allclose(targets[4:6], [0.5, 0.5])
    assert mix[1] == 0.0
    np.testing.assert_array_equal(targets[6:8], stored[6:8])
    assert np.isnan(mix[2])


def test_softened_preparation_matches_the_reference_on_each_eligible_row(
    checkpoint, tmp_path: Path
) -> None:
    """Each unresolved full-search MAIN row reaches max(H(C), ratio · H_ref) for the frozen
    reference's policy on that row's own features, without reordering its effective counts;
    every other row keeps its stored target."""
    import torch

    from splendor_ai.training.network import EatTrainingNetwork
    from splendor_ai.training.reference_entropy import policy_target_reference

    source = _noisy_source(checkpoint, tmp_path)
    target = {
        "contract": REFERENCE_SOFTENED_POLICY_TARGET_CONTRACT,
        "reference": checkpoint.artifact_ref,
        "entropy_ratio": 1.0,
    }
    locations = {checkpoint.artifact_ref["payload_sha256"]: checkpoint.root}
    softened = prepare_training_cache(
        [source.root],
        TRAIN_ONLY_SPLIT,
        tmp_path / "cache",
        policy_target_contract=target,
        reference_entropy=policy_target_reference(target, locations, device_type="cpu"),
        catalog_path=CATALOG,
    )
    rows = np.arange(softened.manifest["row_count"])
    with torch.inference_mode():
        batch = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in softened.batch(rows).items()}
        logits, _ = EatTrainingNetwork(checkpoint.model().eval()).outputs(batch)
        logp = torch.log_softmax(
            logits.double().masked_fill(~batch["action_masks"], float("-inf")), -1
        )
        reference = (-(logp.exp() * logp).masked_fill(~batch["action_masks"], 0).sum(-1)).numpy()

    by_row = _rows_by_key(source)
    offsets = np.asarray(cache_column(softened, "candidate_offsets"), dtype=np.int64)
    softened_rows = 0
    for index, key in enumerate(_cache_keys(softened)):
        row = by_row[key]
        actual = cache_column(softened, "policy_targets")[offsets[index] : offsets[index + 1]]
        eligible = (
            row["decision_phase"] == 0 and row["full_search"] and not row["root_resolved"]
            and len(actual) > 1
        )
        if not eligible:
            np.testing.assert_array_equal(actual, np.asarray(row["policy_target"], np.float32))
            continue
        visits = np.asarray(row["visit_counts"], dtype=np.int64)
        clean = visits - np.asarray(row["noise_visit_counts"], dtype=np.int64)
        effective = clean if clean.sum() >= max(1, -(-int(visits.sum()) // 8)) else visits
        cleaned = effective / effective.sum()
        floor = max(_entropy(cleaned), min(reference[index], np.log(len(actual))))
        softened_rows += _entropy(cleaned) < floor - 1e-6
        assert abs(_entropy(actual) - floor) < 1e-5
        order = np.argsort(-cleaned, kind="stable")
        assert np.all(np.diff(actual[order].astype(np.float64)) <= 1e-7)
    assert softened_rows > 0


def _noisy_source(checkpoint, tmp_path: Path):
    model = export_onnx_model(checkpoint, tmp_path / "generator")
    return generate_self_play_source(
        {
            "contract": "sml-self-play-generation-v3",
            "max_game_plies": 240,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 816,
            "group_count": 1,
            "generator": model.artifact_ref,
            "search": {
                "contract": "sml-puct-v12",
                "simulation_budget": 16,
                "c_puct": 1.5,
                "prior_temperature": 1.0,
                "fpu_reduction": 0.0,
                "root_noise": {"alpha": 0.3, "epsilon": 0.5},
                "move_selection": {"temperature": 0.0, "opening": None},
                "reuse_tree": True,
                "cleanup": {"minimum_visits": 2, "additional_simulations": 0},
                "model_simulations": 0,
                "proof": None,
            },
            "playout_cap": None,
            "loop": None,
        },
        model,
        tmp_path / "self-play",
        catalog_path=CATALOG,
    )


def _rows_by_key(source) -> dict:
    starts = dict(
        zip(
            source.episodes["group_id"].to_pylist(),
            source.episodes["start_coordinate"].to_pylist(),
        )
    )
    return {
        (starts[row["group_id"]], row["orientation"], row["decision_ordinal"]): row
        for row in read_decisions(source.decision_parts).to_pylist()
    }


def _cache_keys(cache):
    return zip(
        cache_column(cache, "start_coordinate").tolist(),
        cache_column(cache, "orientation").tolist(),
        cache_column(cache, "decision_ordinal").tolist(),
    )


def test_noise_cleaned_preparation_changes_only_noisy_rows(
    checkpoint, tmp_path: Path
) -> None:
    source = _noisy_source(checkpoint, tmp_path)
    stored = prepare_training_cache(
        [source.root], TRAIN_ONLY_SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    cleaned = prepare_training_cache(
        [source.root],
        TRAIN_ONLY_SPLIT,
        tmp_path / "cache",
        policy_target_contract=NOISE_CLEANED_POLICY_TARGET_CONTRACT,
        catalog_path=CATALOG,
    )
    assert cleaned.cache_key != stored.cache_key
    for name, values in cache_columns(stored).items():
        if name != "policy_targets":
            assert np.array_equal(values, cache_column(cleaned, name)), name

    by_row = _rows_by_key(source)
    offsets = np.asarray(cache_column(stored, "candidate_offsets"), dtype=np.int64)
    noisy = 0
    for index, key in enumerate(_cache_keys(stored)):
        row = by_row[key]
        span = slice(offsets[index], offsets[index + 1])
        expected = np.asarray(row["policy_target"], dtype=np.float64)
        if row["noise_visit_total"] > 0:
            noisy += 1
            visits = np.asarray(row["visit_counts"], dtype=np.int64)
            clean = visits - np.asarray(row["noise_visit_counts"], dtype=np.int64)
            minimum = max(1, -(-int(visits.sum()) // 8))
            effective = clean if clean.sum() >= minimum else visits
            expected = effective / effective.sum()
            # Zero-temperature search selects a greatest effective count: native parity.
            assert expected[cache_column(stored, "selected_action_index")[index]] == expected.max()
        np.testing.assert_allclose(cache_column(cleaned, "policy_targets")[span], expected, atol=1e-6)
    assert noisy > 0


def test_noise_cleaned_preparation_rejects_supervised_sources(
    checkpoint, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="require self-play sources"):
        prepare_training_cache(
            [checkpoint.root.parents[1] / "source"],
            TRAIN_ONLY_SPLIT,
            tmp_path / "cache",
            policy_target_contract=NOISE_CLEANED_POLICY_TARGET_CONTRACT,
            catalog_path=CATALOG,
        )
