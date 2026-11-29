import copy
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from splendor_ai.eat.model import save_eat_checkpoint
from splendor_ai.loop.controller import run_self_play_loop
from splendor_ai.loop.monitor import run_loop_monitor
from splendor_ai.sources.payload import read_decisions
from splendor_ai.sources.self_play import open_self_play_source
from splendor_ai.sources.supervised import open_supervised_source
from splendor_ai.starts.states import import_start_state_set
from splendor_ai.training.checkpoint import (
    export_onnx_model, open_learner_checkpoint, open_model_checkpoint,
)


CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")


def _challenger_training(resolved_run: dict) -> dict:
    settings = {
        key: copy.deepcopy(resolved_run[key])
        for key in ("preparation", "model", "objective", "optimization")
    }
    del settings["optimization"]["sample_order_seed"]
    return settings


@pytest.fixture(scope="module")
def source(checkpoint):
    return open_supervised_source(checkpoint.root.parents[1] / "source")


@pytest.fixture(scope="module")
def initial_model(checkpoint, tmp_path_factory):
    return export_onnx_model(checkpoint, tmp_path_factory.mktemp("loop") / "actor")


@pytest.fixture
def loop_case(checkpoint, source, initial_model, tmp_path):
    search = {
        "contract": "sml-puct-v12",
        "simulation_budget": 1,
        "c_puct": 1.5,
        "prior_temperature": 1.0,
        "fpu_reduction": 0.25,
        "root_noise": None,
        "move_selection": {"temperature": 1.0, "opening": None},
        "reuse_tree": True,
        "cleanup": None,
        "model_simulations": 1,
        "proof": None,
    }
    loop = {
        "contract": "sml-self-play-loop-v10",
        "initial_incumbent": {
            "actor": initial_model.artifact_ref,
            "checkpoint": checkpoint.artifact_ref,
        },
        "game": {
            key: source.manifest[key]
            for key in ("game_contract", "catalog", "candidate_contract")
        },
        "max_game_plies": source.manifest["max_game_plies"],
        "loop_seed": 818,
        "generation_bound": 1,
        "self_play": {
            "start_source": {"kind": "initial_setup"},
            "group_budget": 1,
            "search": search,
            "playout_cap": None,
        },
        "replay_window_generations": 1,
        "supervised_anchor": None,
        "challenger_training": _challenger_training(checkpoint.manifest["resolved_run"]),
        "arena": {
            "mode": "monitor",
            "start_source": {"kind": "initial_setup"},
            "policy_search": {
                **search,
                "move_selection": {"temperature": 0.0, "opening": None},
            },
            "pair_count": 200,
            "gate": {"contract": "sml-promotion-gate-v2", "alpha": 0.01},
        },
    }
    locations = {
        initial_model.artifact_ref["payload_sha256"]: initial_model.root,
        checkpoint.artifact_ref["payload_sha256"]: checkpoint.root,
        source.artifact_ref["payload_sha256"]: source.root,
    }
    return {
        "loop": loop,
        "execution": {
            "run_root": tmp_path / "loop-runs",
            "checkpoint_interval_steps": 1,
            "self_play_concurrent_games": 2,
            "self_play_parallel_workers": 1,
        },
    }, locations


@pytest.fixture(scope="module")
def capped_starts(source, tmp_path_factory):
    # An opening hand with two plies left cannot reach the target score.
    observations = read_decisions(source.decision_parts)["observation"]
    state = observations[0].as_py()
    limit = source.manifest["max_game_plies"]
    state["game_ply"] = limit - 2
    schema = pa.schema([
        pa.field("start_coordinate", pa.uint64(), nullable=False),
        pa.field("state", observations.type, nullable=False),
    ])
    return import_start_state_set(
        pa.Table.from_pylist([{"start_coordinate": 0, "state": state}], schema=schema),
        limit, tmp_path_factory.mktemp("loop-starts") / "capped", catalog_path=CATALOG,
    )


def _supply(starts, locations):
    locations[starts.artifact_ref["payload_sha256"]] = starts.root
    return {"kind": "supplied_states", "artifact": starts.artifact_ref}


def test_invalid_loops_fail_before_collection(loop_case, capped_starts):
    request, locations = loop_case
    empty_split = copy.deepcopy(request)
    empty_split["loop"]["challenger_training"]["preparation"]["split"] = {
        "contract": "sml-group-split-v2",
        "seed": 4,
        "train_weight": 1,
        "validation_weight": 1,
        "test_weight": 1,
    }
    with pytest.raises(ValueError, match="empty enabled split"):
        run_self_play_loop(empty_split, locations, catalog_path=CATALOG)
    authored_order = copy.deepcopy(request)
    authored_order["loop"]["challenger_training"]["optimization"]["sample_order_seed"] = 8
    with pytest.raises(ValueError, match="sample order derives from each generation root"):
        run_self_play_loop(authored_order, locations, catalog_path=CATALOG)

    colliding = copy.deepcopy(request)
    supplied = _supply(capped_starts, locations)
    for stage in ("self_play", "arena"):
        colliding["loop"][stage]["start_source"] = supplied
    with pytest.raises(ValueError, match="reuse a start address"):
        run_self_play_loop(colliding, locations, catalog_path=CATALOG)

    mismatched_algorithm = copy.deepcopy(request)
    mismatched_algorithm["loop"]["arena"]["policy_search"] = {
        "contract": "sml-gumbel-alphazero-v8",
        "simulation_budget": 1,
        "max_considered_candidates": 1,
        "improvement_scale": 1.0,
        "reuse_tree": True,
        "model_simulations": 1,
        "proof": None,
    }
    with pytest.raises(ValueError, match="same search algorithm"):
        run_self_play_loop(
            mismatched_algorithm, locations, catalog_path=CATALOG
        )

    noisy_arena = copy.deepcopy(request)
    noisy_arena["loop"]["arena"]["policy_search"]["root_noise"] = {
        "alpha": 0.3,
        "epsilon": 0.25,
    }
    with pytest.raises(ValueError, match="clean deterministic selection"):
        run_self_play_loop(noisy_arena, locations, catalog_path=CATALOG)

    tempered_arena = copy.deepcopy(request)
    tempered_arena["loop"]["arena"]["policy_search"]["move_selection"] = {
        "temperature": 1.0,
        "opening": None,
    }
    with pytest.raises(ValueError, match="clean deterministic selection"):
        run_self_play_loop(tempered_arena, locations, catalog_path=CATALOG)

    request["loop"]["challenger_training"]["preparation"]["sampling"] = {
        "contract": "sml-cache-sampling-v1",
        "seed": 19,
        **{split: {"group_quota": None, "row_budget": None}
           for split in ("train", "validation", "test")},
    }
    with pytest.raises(ValueError, match="must not sample its replay"):
        run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert not request["execution"]["run_root"].exists()


def test_excess_capped_self_play_halts_before_fitting(loop_case, capped_starts):
    request, locations = loop_case
    request["loop"]["self_play"].update(
        start_source=_supply(capped_starts, locations), cap_halt_share=0.5,
    )
    with pytest.raises(ValueError, match="halted at generation 0: cap rate"):
        run_self_play_loop(request, locations, catalog_path=CATALOG)
    halt_path, = request["execution"]["run_root"].glob("*/halt.json")
    assert json.loads(halt_path.read_bytes())["termination_counts"]["max_game_plies"] == "2"
    assert not (halt_path.parent / "generation-00000/training").exists()
    with pytest.raises(ValueError, match="halted at generation 0: cap rate"):
        run_self_play_loop(request, locations, catalog_path=CATALOG)


def test_gate_keeps_the_incumbent_but_resumes_from_the_at_parity_challenger(
    loop_case, capped_starts, source,
):
    request, locations = loop_case
    loop = request["loop"]
    loop["supervised_anchor"] = source.artifact_ref
    loop["challenger_training"]["optimization"]["stopping"]["max_optimizer_steps"] = "2"
    loop["arena"].update(mode="gate", pair_count=800, start_source=_supply(capped_starts, locations))
    first, = run_self_play_loop(request, locations, catalog_path=CATALOG)
    record = first.manifest
    assert record["arena"]["termination_counts"]["max_game_plies"] == "1600"
    assert record["decision"] == "reject"
    assert record["resulting_incumbent"] == loop["initial_incumbent"]

    loop["generation_bound"] = 2
    reopened, second = run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert reopened.artifact_ref == first.artifact_ref
    assert second.manifest["incumbent"] == loop["initial_incumbent"]
    assert second.manifest["challenger"]["parent_checkpoint"] == record["challenger"]["checkpoint"]

    # Leave just the first interval checkpoint, as after losing the worker mid-fit.
    training = second.root.parent / "training"
    assert (training / "checkpoints/checkpoint-000000000001").is_dir()
    for path in (second.root, training / "actor", training / "latest-checkpoint", training / "selected-checkpoint"):
        shutil.rmtree(path)
    earlier, recovered = run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert earlier.artifact_ref == first.artifact_ref
    assert recovered.manifest["decision"] == "reject"
    selected = open_learner_checkpoint(training / "selected-checkpoint")
    assert selected.manifest["progress"]["optimizer_step"] == "2"
    assert selected.manifest["resolved_run"]["initialization"]["checkpoint"] == record["challenger"]["checkpoint"]


def test_monitor_evaluates_only_transferred_actors_within_its_horizon(loop_case, capped_starts):
    request, locations = loop_case
    loop = request["loop"]
    loop["generation_bound"] = 2
    loop["arena"]["start_source"] = _supply(capped_starts, locations)
    first, second = run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert first.manifest["arena"] is None and second.manifest["arena"] is None
    base = first.root.parent.parent
    (base / "generation-00004/record").mkdir(parents=True)
    (base / "monitor/generation-00009").mkdir(parents=True)
    root = request["execution"]["run_root"]
    observed, = run_loop_monitor({**loop, "generation_bound": 1}, root, locations,
                                 catalog_path=CATALOG, parallel_workers=1)
    assert observed.generation == 0
    assert observed.manifest["verdict"] == "inconclusive"
    earlier, latest = run_loop_monitor({**loop, "generation_bound": 5}, root, locations,
                                       catalog_path=CATALOG, parallel_workers=1)
    assert earlier.manifest == observed.manifest
    assert latest.generation == 1
    assert latest.manifest["actor"] == second.manifest["resulting_incumbent"]
    assert latest.manifest["reference"] == loop["initial_incumbent"]


@pytest.mark.parametrize("initial_kind", ["learner", "weights"])
def test_monitored_loop_warm_starts_and_resumes_without_an_anchor(
    checkpoint, loop_case, tmp_path, initial_kind,
):
    request, locations = loop_case
    if initial_kind == "weights":
        path = save_eat_checkpoint(tmp_path / "ppo-actor.pt", checkpoint.model())
        initial = open_model_checkpoint(path)
        actor = export_onnx_model(initial, tmp_path / "ppo-actor")
        request["loop"]["initial_incumbent"] = {
            "checkpoint": initial.artifact_ref, "actor": actor.artifact_ref,
        }
        locations[initial.artifact_ref["payload_sha256"]] = path
        locations[actor.artifact_ref["payload_sha256"]] = actor.root
    first, = run_self_play_loop(request, locations, catalog_path=CATALOG)
    challenger = open_learner_checkpoint(first.root.parent / "training/selected-checkpoint")
    assert challenger.manifest["resolved_run"]["sources"] == [first.manifest["self_play"]["artifact"]]
    inherited = int(checkpoint.manifest["progress"]["optimizer_step"]) if initial_kind == "learner" else 0
    assert {int(state["step"]) for state in challenger.optimizer_state()["state"].values()} == {inherited + 1}
    resumed, = run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert resumed.artifact_ref == first.artifact_ref


def test_playout_capped_loop_resumes_its_capped_generations(loop_case):
    request, locations = loop_case
    loop = request["loop"]
    loop.update(loop_seed=821, generation_bound=2)
    loop["self_play"]["search"].update(simulation_budget=2)
    loop["self_play"]["playout_cap"] = {
        "full_search_probability": 0.5,
        "fast_search": {"simulation_budget": 1, "model_simulations": 1, "cleanup": None},
    }
    first, second = run_self_play_loop(request, locations, catalog_path=CATALOG)
    for record in (first, second):
        published = open_self_play_source(record.root.parent / "self-play")
        assert set(read_decisions(published.decision_parts)["full_search"].to_pylist()) == {False, True}
    resumed = run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert [item.manifest for item in resumed] == [first.manifest, second.manifest]


def test_loop_records_challenger_value_means_on_the_bank_and_newest_source(loop_case, tmp_path):
    from splendor_ai.preparation.cache import prepare_training_cache
    from splendor_ai.training.network import EatTrainingNetwork

    request, locations = loop_case
    request["loop"]["generation_bound"] = 2
    first, second = run_self_play_loop(request, locations, catalog_path=CATALOG)
    base = first.root.parent.parent
    training = base / "generation-00000/training"
    first_challenger = open_learner_checkpoint(training / "selected-checkpoint")
    assert first.manifest["challenger"]["checkpoint"] == first_challenger.artifact_ref
    cache = prepare_training_cache(
        [base / "generation-00000/self-play"],
        request["loop"]["challenger_training"]["preparation"]["split"],
        tmp_path / "bank-cache",
        catalog_path=CATALOG,
    )
    rows = cache.rows("train")
    rows = rows[(cache.row_values("decision_context", rows)[:, 0] == 1)
                & (cache.candidate_counts(rows) > 1)]
    assert len(rows) > 0

    @torch.inference_mode()
    def wdl_mean(challenger):
        batch = {k: torch.from_numpy(v) for k, v in cache.batch(rows).items()}
        logits = EatTrainingNetwork(challenger.model().eval()).outputs(batch)[1]
        loss, _, win = logits.double().softmax(-1).T
        return float((win - loss).mean())

    means = json.loads((base / "generation-00001/training/value-means.json").read_bytes())
    second_challenger = open_learner_checkpoint(
        base / "generation-00001/training/selected-checkpoint"
    )
    assert means["checkpoint"] == second.manifest["challenger"]["checkpoint"]
    assert means["bank"]["source"] == first.manifest["self_play"]["artifact"]
    assert means["bank"]["rows"] == len(rows)
    assert means["bank"]["mean_value"] == pytest.approx(
        wdl_mean(second_challenger), abs=1e-6
    )
    assert means["newest"]["source"] == second.manifest["self_play"]["artifact"]
    assert means["newest"]["rows"] > 0
    events = EventAccumulator(str(base / "logs/loop")).Reload()
    assert sorted(
        (event.step, event.value) for event in events.Scalars("challenger/mean_value_bank")
    ) == [
        (0, pytest.approx(wdl_mean(first_challenger), abs=1e-6)),
        (1, pytest.approx(means["bank"]["mean_value"], abs=1e-6)),
    ]
