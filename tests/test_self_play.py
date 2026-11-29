import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from splendor_ai.bindings import derive64
from splendor_ai.bindings._cppsml import ARENA_TERMINAL_REASONS
from splendor_ai.training.checkpoint import export_onnx_model
from splendor_ai.arena.play import run_arena
from splendor_ai.preparation.cache import prepare_training_cache
from splendor_ai.preparation.composition import eligible_group_mask
from splendor_ai.sources.payload import read_decisions
from splendor_ai.policies.search import resolve_playout_cap, resolve_search
from splendor_ai.sources.self_play import (
    generate_self_play_source,
    open_self_play_source,
)
from splendor_ai.starts.states import import_start_state_set
from splendor_ai.sources.supervised import open_supervised_source
from tests.helpers import TRAIN_ONLY_SPLIT, cache_column


CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def test_lockstep_concurrency_preserves_discrete_self_play_results(
    checkpoint, tmp_path: Path
) -> None:
    """Execution parallelism does not move any root's discrete search path.

    This is the falsifier for the scheduler's structural claim: seeds stay addressed, no state
    crosses episodes, and rows are emitted in contract order. The evaluator's floating-point
    `root_value` may vary slightly with batch shape, which `docs/specs/search.md` does not
    require to be bit-identical across runtimes or hardware.
    """
    model = export_onnx_model(checkpoint, tmp_path / "generator")
    request = {
        "contract": "sml-self-play-generation-v3",
        "max_game_plies": 24,
        "start_source": {"kind": "initial_setup"},
        "execution_root": 4242,
        "group_count": 4,
        "generator": model.artifact_ref,
        "search": {
            "contract": "sml-puct-v12",
            "simulation_budget": 8,
            "c_puct": 1.5,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.25,
            "root_noise": {"alpha": 0.3, "epsilon": 0.25},
            "move_selection": {"temperature": 1.0, "opening": None},
            "reuse_tree": True,
            "cleanup": None,
            "model_simulations": 8,
            "proof": None,
        },
        "playout_cap": None,
        "loop": None,
    }
    executions = [(1, 1), (3, 2), (2, 3)]
    sources = [
        generate_self_play_source(
            request,
            model,
            tmp_path / f"self-play-{concurrent_games}-{parallel_workers}",
            catalog_path=CATALOG,
            concurrent_games=concurrent_games,
            parallel_workers=parallel_workers,
        )
        for concurrent_games, parallel_workers in executions
    ]
    unbatched = sources[0]
    assert unbatched.episodes.num_rows == 8
    assert read_decisions(unbatched.decision_parts).num_rows > 8
    # Row order is the source contract's, independent of episode completion order.
    assert unbatched.episodes["group_id"].to_pylist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert unbatched.episodes["orientation"].to_pylist() == [0, 1] * 4
    evaluator_fields = {"root_value", "root_priors", "root_evaluator_value", "mean_action_values"}
    discrete_fields = [
        name
        for name in read_decisions(unbatched.decision_parts).schema.names
        if name not in evaluator_fields
    ]
    for batched in sources[1:]:
        assert batched.episodes.equals(unbatched.episodes)
        assert read_decisions(batched.decision_parts).select(discrete_fields).equals(
            read_decisions(unbatched.decision_parts).select(discrete_fields)
        )
        for field in evaluator_fields:
            np.testing.assert_allclose(
                np.concatenate(
                    [
                        np.atleast_1d(np.asarray(value, dtype=float))
                        for value in read_decisions(batched.decision_parts)[field].to_pylist()
                    ]
                ),
                np.concatenate(
                    [
                        np.atleast_1d(np.asarray(value, dtype=float))
                        for value in read_decisions(unbatched.decision_parts)[field].to_pylist()
                    ]
                ),
                rtol=1e-5,
                atol=1e-6,
            )


def test_self_play_rejects_invalid_concurrency(checkpoint, tmp_path: Path) -> None:
    model = export_onnx_model(checkpoint, tmp_path / "generator")
    request = {
        "contract": "sml-self-play-generation-v3",
        "max_game_plies": 2,
        "start_source": {"kind": "initial_setup"},
        "execution_root": 7,
        "group_count": 1,
        "generator": model.artifact_ref,
        "search": {
            "contract": "sml-puct-v12",
            "simulation_budget": 1,
            "c_puct": 1.5,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.25,
            "root_noise": None,
            "move_selection": {"temperature": 0.0, "opening": None},
            "reuse_tree": True,
            "cleanup": None,
            "model_simulations": 0,
            "proof": None,
        },
        "playout_cap": None,
        "loop": None,
    }
    with pytest.raises(ValueError, match="concurrent_games must be a positive uint16"):
        generate_self_play_source(
            request,
            model,
            tmp_path / "self-play",
            catalog_path=CATALOG,
            concurrent_games=0,
        )
    with pytest.raises(ValueError, match="parallel_workers must be a positive uint16"):
        generate_self_play_source(
            request,
            model,
            tmp_path / "self-play",
            catalog_path=CATALOG,
            parallel_workers=0,
        )


def test_prepared_self_play_rows_retain_optional_root_values(
    checkpoint, tmp_path: Path
) -> None:
    model = export_onnx_model(checkpoint, tmp_path / "generator")
    source = generate_self_play_source(
        {
            "contract": "sml-self-play-generation-v3",
            "max_game_plies": 240,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 815,
            "group_count": 1,
            "generator": model.artifact_ref,
            "search": {
                "contract": "sml-puct-v12",
                "simulation_budget": 1,
                "c_puct": 1.5,
                "prior_temperature": 1.0,
                "fpu_reduction": 0.25,
                "root_noise": None,
                "move_selection": {"temperature": 0.0, "opening": None},
                "reuse_tree": True,
                "cleanup": None,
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
    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY_SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    assert np.all(cache_column(cache, "has_root_value"))
    # Only ordinary-terminal games are retained; match rows by their coordinates.
    decisions = read_decisions(source.decision_parts).select(
        ["group_id", "orientation", "decision_ordinal", "root_value"]
    ).to_pylist()
    coordinates = dict(
        zip(
            source.episodes["group_id"].to_pylist(),
            source.episodes["start_coordinate"].to_pylist(),
        )
    )
    by_coordinate = {
        (coordinates[row["group_id"]], row["orientation"], row["decision_ordinal"]): row[
            "root_value"
        ]
        for row in decisions
    }
    retained = [
        by_coordinate[(int(start), int(orientation), int(ordinal))]
        for start, orientation, ordinal in zip(
            cache_column(cache, "start_coordinate"),
            cache_column(cache, "orientation"),
            cache_column(cache, "decision_ordinal"),
        )
    ]
    assert 0 < len(retained) <= len(decisions)
    assert np.array_equal(
        cache_column(cache, "root_value"), np.asarray(retained, dtype=np.float32)
    )


_CAPPED_SEARCH = {
    "contract": "sml-puct-v12",
    "simulation_budget": 8,
    "c_puct": 1.5,
    "prior_temperature": 1.0,
    "fpu_reduction": 0.0,
    "root_noise": {"alpha": 0.3, "epsilon": 0.25},
    "move_selection": {"temperature": 1.0, "opening": None},
    "reuse_tree": True,
    "cleanup": {"minimum_visits": 4, "additional_simulations": 0},
    "model_simulations": 8,
    "proof": None,
}
_PLAYOUT_CAP = {
    "full_search_probability": 0.5,
    "fast_search": {
        "simulation_budget": 2,
        "model_simulations": 1,
        "cleanup": {"minimum_visits": 1, "additional_simulations": 0},
    },
}


@pytest.mark.parametrize(
    ("probability", "fast", "message"),
    [
        (0.0, {}, r"\(0, 1\)"),
        (1.0, {}, r"\(0, 1\)"),
        (0.5, {"simulation_budget": 8}, "below the full one"),
        (0.5, {"simulation_budget": 0}, "positive and below the full one"),
        (0.5, {"model_simulations": 9}, "no more model simulations"),
        (0.5, {"cleanup": None}, "exactly when the full one does"),
        (0.5, {"cleanup": {"minimum_visits": 5, "additional_simulations": 0}}, "no larger"),
        (0.5, {"cleanup": {"minimum_visits": 4, "additional_simulations": 1}}, "no larger"),
    ],
)
def test_playout_cap_shrinks_its_full_search(
    probability: float, fast: dict, message: str
) -> None:
    search = resolve_search(_CAPPED_SEARCH)
    # The largest cap the full search admits resolves to itself.
    largest = {
        "full_search_probability": 0.99,
        "fast_search": {
            "simulation_budget": 7,
            "model_simulations": 8,
            "cleanup": {"minimum_visits": 4, "additional_simulations": 0},
        },
    }
    assert resolve_playout_cap(largest, search) == largest
    raw = {
        "full_search_probability": probability,
        "fast_search": {**largest["fast_search"], **fast},
    }
    with pytest.raises(ValueError, match=message):
        resolve_playout_cap(raw, search)


def test_playout_cap_needs_puct() -> None:
    gumbel = resolve_search(
        {
            "contract": "sml-gumbel-alphazero-v8",
            "simulation_budget": 8,
            "max_considered_candidates": 4,
            "improvement_scale": 1.0,
            "reuse_tree": True,
            "model_simulations": 1,
            "proof": None,
        }
    )
    with pytest.raises(ValueError, match="needs a PUCT"):
        resolve_playout_cap(_PLAYOUT_CAP, gumbel)


def test_playout_cap_draws_turn_classes_searches_fast_turns_cleanly_and_trains_full_rows(
    checkpoint, tmp_path: Path
) -> None:
    model = export_onnx_model(checkpoint, tmp_path / "generator")
    source = generate_self_play_source(
        {
            "contract": "sml-self-play-generation-v3",
            "max_game_plies": 240,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 817,
            "group_count": 2,
            "generator": model.artifact_ref,
            "search": _CAPPED_SEARCH,
            "playout_cap": _PLAYOUT_CAP,
            "loop": None,
        },
        model,
        tmp_path / "self-play",
        catalog_path=CATALOG,
    )
    rows = read_decisions(source.decision_parts)
    seeds = dict(
        zip(
            zip(
                source.episodes["group_id"].to_pylist(),
                source.episodes["orientation"].to_pylist(),
            ),
            source.episodes["episode_seed"].to_pylist(),
        )
    )
    fast_cleanup = 0
    for row in rows.select(
        [
            "group_id",
            "orientation",
            "observation",
            "decision_phase",
            "full_search",
            "noise_visit_total",
            "completed_simulations",
            "model_simulations",
            "candidate_count",
        ]
    ).to_pylist():
        # Every turn draws its class from its turn seed, so MAIN and CLEANUP share it.
        observation = row["observation"]
        policy = derive64(
            seeds[(row["group_id"], row["orientation"])],
            "policy",
            [observation["current_player"]],
        )
        turn = derive64(policy, "decision", [observation["game_ply"]])
        draw = ((derive64(turn, "playout-cap") >> 12) + 0.5) * 2.0**-52
        assert row["full_search"] == (draw < 0.5)
        if not row["full_search"]:
            assert row["noise_visit_total"] == 0
            assert row["model_simulations"] <= 1
            # A fast MAIN spends at most its budget; a fast CLEANUP its one visit per choice.
            limit = 2 if row["decision_phase"] == 0 else row["candidate_count"]
            assert row["completed_simulations"] <= limit
            fast_cleanup += row["decision_phase"] != 0
    assert fast_cleanup > 0
    full = rows["full_search"].to_numpy(zero_copy_only=False)
    assert 0 < np.count_nonzero(full) < rows.num_rows
    cache = prepare_training_cache(
        [source.root], TRAIN_ONLY_SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    admissible = eligible_group_mask(source)[rows["group_id"].to_numpy()]
    assert len(cache.rows("train")) == int(np.count_nonzero(admissible & full))


@pytest.mark.parametrize(
    "search",
    [
        {
            "contract": "sml-puct-v12",
            "simulation_budget": 1,
            "c_puct": 1.5,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.25,
            "root_noise": {"alpha": 0.3, "epsilon": 0.25},
            "move_selection": {
                "temperature": 0.0,
                "opening": {"turns": 1, "temperature": 1.0},
            },
            "reuse_tree": True,
            "cleanup": None,
            "model_simulations": 1,
            "proof": None,
        },
        {
            "contract": "sml-gumbel-alphazero-v8",
            "simulation_budget": 1,
            "max_considered_candidates": 4,
            "improvement_scale": 1.0,
            "reuse_tree": True,
            "model_simulations": 1,
            "proof": None,
        },
    ],
)
def test_native_search_publishes_self_play_source(
    checkpoint, tmp_path: Path, search: dict
) -> None:
    model = export_onnx_model(checkpoint, tmp_path / "generator")
    source = generate_self_play_source(
        {
            "contract": "sml-self-play-generation-v3",
            "max_game_plies": 2,
            "start_source": {"kind": "initial_setup"},
            "execution_root": 811,
            "group_count": 1,
            "generator": model.artifact_ref,
            "search": search,
            "playout_cap": None,
            "loop": None,
        },
        model,
        tmp_path / "self-play",
        catalog_path=CATALOG,
    )
    assert source.manifest["artifact_contract"] == "sml-self-play-pv-data-v9"
    assert source.manifest["tables"]["decisions"]["schema_id"] == (
        "sml-self-play-pv-decisions-v9"
    )
    assert source.termination_counts == {
        "target_score_equal_turns": "0",
        "max_game_plies": "2",
    }
    assert source.episodes.num_rows == 2
    assert read_decisions(source.decision_parts).num_rows == 4
    assert source.episodes.schema.names == [
        "group_id",
        "orientation",
        "start_coordinate",
        "episode_seed",
        "decision_count",
        "terminal_reason",
        "winner_seat",
        "final_prestige",
        "purchased_cards",
        "start_game_ply",
        "turn_count",
    ]
    # Two turns reach the cap; a turn's MAIN and CLEANUP share its ordinal.
    assert source.episodes["start_game_ply"].to_pylist() == [0, 0]
    assert source.episodes["turn_count"].to_pylist() == [2, 2]
    for row in read_decisions(source.decision_parts).select(
        ["observation", "turn_ordinal"]
    ).to_pylist():
        assert row["turn_ordinal"] == row["observation"]["game_ply"]
    supervised = open_supervised_source(checkpoint.root.parents[1] / "source")
    # Parquet reads list children back under its compliant name, "element".
    search_fields = [
        pa.field(
            "visit_counts",
            pa.list_(pa.field("element", pa.uint64(), nullable=False)),
            nullable=False,
        ),
        pa.field(
            "noise_visit_counts",
            pa.list_(pa.field("element", pa.uint64(), nullable=False)),
            nullable=False,
        ),
        pa.field("root_visit_total", pa.uint64(), nullable=False),
        pa.field("noise_visit_total", pa.uint64(), nullable=False),
        pa.field("root_value", pa.float32(), nullable=False),
        pa.field("completed_simulations", pa.uint32(), nullable=False),
        pa.field(
            "candidate_keys",
            pa.list_(pa.field("element", pa.string(), nullable=False)),
            nullable=False,
        ),
        pa.field(
            "root_priors",
            pa.list_(pa.field("element", pa.float32(), nullable=False)),
            nullable=False,
        ),
        pa.field("model_simulations", pa.uint32(), nullable=False),
        pa.field("turn_ordinal", pa.uint32(), nullable=False),
        pa.field("full_search", pa.bool_(), nullable=False),
        pa.field("root_resolved", pa.bool_(), nullable=False),
        pa.field("root_evaluator_value", pa.float32(), nullable=False),
        pa.field(
            "mean_action_values",
            pa.list_(pa.field("element", pa.float64(), nullable=True)),
            nullable=False,
        ),
    ]
    assert list(read_decisions(source.decision_parts).schema) == [
        *list(read_decisions(supervised.decision_parts).schema),
        *search_fields,
    ]
    for row in read_decisions(source.decision_parts).select(
        [
            "candidate_count",
            "candidate_keys",
            "visit_counts",
            "noise_visit_counts",
            "root_visit_total",
            "noise_visit_total",
            "root_value",
            "completed_simulations",
            "root_priors",
            "mean_action_values",
        ]
    ).to_pylist():
        assert len(row["visit_counts"]) == row["candidate_count"]
        assert len(row["candidate_keys"]) == row["candidate_count"]
        assert len(row["noise_visit_counts"]) == row["candidate_count"]
        assert len(row["root_priors"]) == row["candidate_count"]
        # A choice has a mean value exactly when the root visited it, on the utility scale.
        assert [q is not None for q in row["mean_action_values"]] == [
            visits > 0 for visits in row["visit_counts"]
        ]
        assert all(-1 <= q <= 1 for q in row["mean_action_values"] if q is not None)
        assert abs(sum(row["root_priors"]) - 1) < 1e-4
        assert sum(row["visit_counts"]) == row["root_visit_total"]
        assert sum(row["noise_visit_counts"]) == row["noise_visit_total"]
        assert -1 <= row["root_value"] <= 1
        assert row["completed_simulations"] == search["simulation_budget"]
        if search["contract"] == "sml-gumbel-alphazero-v8":
            assert row["noise_visit_total"] == 0
    assert open_self_play_source(source.root).artifact_ref == source.artifact_ref
    assert source.episodes["winner_seat"].to_pylist() == [None, None]
    with pytest.raises(ValueError, match="no ordinary-terminal rows"):
        prepare_training_cache(
            [source.root], TRAIN_ONLY_SPLIT, tmp_path / "self-play-cache", catalog_path=CATALOG
        )

    if search["contract"] == "sml-puct-v12":
        state_schema = pa.schema(
            [
                pa.field("start_coordinate", pa.uint64(), nullable=False),
                pa.field(
                    "state",
                    read_decisions(source.decision_parts).schema.field("observation").type,
                    nullable=False,
                ),
            ]
        )
        # A mid-game start: turn ordinals count from its ply, not from setup. A start is a
        # complete world, so the observation must name every reserve.
        decisions = read_decisions(source.decision_parts)
        later = decisions.filter(
            pa.compute.and_(
                pa.compute.equal(decisions["decision_phase"], 0),
                pa.compute.equal(decisions["observation"].combine_chunks().field("game_ply"), 1),
            )
        )
        complete = [
            index
            for index, observation in enumerate(later["observation"].to_pylist())
            if all(
                reserve is None or reserve["card_id"] is not None
                for player in observation["players"]
                for reserve in player["reserves"]
            )
        ]
        authored = pa.Table.from_arrays(
            [pa.array([0], type=pa.uint64()), later["observation"].slice(complete[0], 1)],
            schema=state_schema,
        )
        starts = import_start_state_set(
            authored,
            source.manifest["max_game_plies"],
            tmp_path / "starts",
            catalog_path=CATALOG,
        )
        supplied = generate_self_play_source(
            {
                "contract": "sml-self-play-generation-v3",
                "max_game_plies": source.manifest["max_game_plies"],
                "start_source": {
                    "kind": "supplied_states",
                    "artifact": starts.artifact_ref,
                },
                "execution_root": 812,
                "group_count": 1,
                "generator": model.artifact_ref,
                "search": search,
                "playout_cap": None,
                "loop": None,
            },
            model,
            tmp_path / "supplied-self-play",
            start_states=starts,
            catalog_path=CATALOG,
        )
        assert supplied.episodes["start_coordinate"].to_pylist() == [0, 0]
        assert supplied.episodes["start_game_ply"].to_pylist() == [1, 1]
        assert supplied.episodes["turn_count"].to_pylist() == [1, 1]
        expected_state = authored["state"][0].as_py()
        supplied_rows = read_decisions(supplied.decision_parts).to_pylist()
        for orientation in (0, 1):
            first = next(row for row in supplied_rows if row["orientation"] == orientation)
            assert first["observation"] == expected_state
        for row in supplied_rows:
            assert row["turn_ordinal"] == row["observation"]["game_ply"] - 1 == 0
        arena = run_arena(
            model,
            model,
            {
                "max_game_plies": source.manifest["max_game_plies"],
                "start_source": {
                    "kind": "supplied_states",
                    "artifact": starts.artifact_ref,
                },
                "search": search,
                "arena_root": 913,
                "pair_count": 1,
            },
            start_states=starts,
            catalog_path=CATALOG,
        )
        np.testing.assert_array_equal(arena.start_coordinate, [0])
        assert arena.aggregate() == {"games": "2", "wins": "0", "draws": "2", "losses": "0"}
        np.testing.assert_array_equal(
            arena.terminal_reason,
            np.full((1, 2), ARENA_TERMINAL_REASONS.index("max_game_plies")),
        )

    tampered = tmp_path / "tampered-self-play"
    shutil.copytree(source.root, tampered)
    manifest = tampered / "manifest.json"
    payload = bytearray(manifest.read_bytes())
    payload[-2] = ord("0") if payload[-2] != ord("0") else ord("1")
    manifest.write_bytes(payload)
    with pytest.raises((ValueError, KeyError)):
        open_self_play_source(tampered)
