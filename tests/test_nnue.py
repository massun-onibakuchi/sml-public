import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch

from splendor_ai.actors.published import open_actor
from splendor_ai.arena.play import run_evaluation_arena
from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.bindings import (
    NNUE_CHOICE_ROW_CONTRACT,
    NNUE_POLICY_CONTRACT,
    NNUE_ROW_CONTRACT,
    PUCT_CONTRACT,
    game_identity,
    RAW_POLICY_CONTRACT,
    SEARCH_POLICY_CONTRACT,
)
from splendor_ai.bindings._cppsml import (
    _evaluate_nnue_policy_arrow,
    _extract_nnue_choice_rows_arrow,
    _extract_nnue_rows_arrow,
    _nnue_choice_row_table,
    _nnue_row_table,
)
from splendor_ai.loop.controller import run_self_play_loop
from splendor_ai.loop.monitor import run_loop_monitor
from splendor_ai.nnue.config import NNUE_MODEL_CONTRACT, nnue_features
from splendor_ai.nnue.model import (
    _nnue_choice_sharing as nnue_choice_sharing,
    _nnue_row_sharing as nnue_row_sharing,
)
from splendor_ai.preparation.cache import prepare_training_cache
from tests.helpers import read_decisions
from splendor_ai.sources.self_play import SELF_PLAY_REQUEST_CONTRACT, generate_self_play_source
from splendor_ai.sources.supervised import generate_supervised_source, open_supervised_source
from splendor_ai.training.checkpoint import export_nnue_checkpoint, export_onnx_model
from splendor_ai.training.contracts import resolve_training_run
from splendor_ai.training.evaluation import evaluate_checkpoint
from splendor_ai.training.fit import train_fresh
from tests.helpers import CATALOG, TRAIN_ONLY_SPLIT, teacher

MAX_GAME_PLIES = 160
CONFIG = {
    "contract": NNUE_MODEL_CONTRACT,
    "seat_offsets": 2,
    "value": {"width": 32, "hidden": [8, 8]},
    "policy": {"width": 32},
}


def _source(root: Path, execution_root: int, groups: int):
    generate_supervised_source(
        {
            "contract": "sml-supervised-generation-v1",
            "max_game_plies": MAX_GAME_PLIES,
            "start_source": {"kind": "initial_setup"},
            "execution_root": execution_root,
            "matchups": [{"teacher_a": teacher(), "teacher_b": teacher(), "group_count": groups}],
        },
        root,
        catalog_path=CATALOG,
    )
    return open_supervised_source(root)


@pytest.fixture(scope="module")
def sources(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("nnue")
    return _source(root / "a", 20261118, 2), _source(root / "b", 20261119, 2)


def frames_of(decisions: pa.Table, batch_rows: int) -> list[list[list[int]]]:
    reader = pa.RecordBatchReader.from_batches(
        decisions.schema, decisions.to_batches(max_chunksize=batch_rows))
    return _extract_nnue_rows_arrow(
        str(CATALOG), MAX_GAME_PLIES, 2, reader).read_all().column("frames").to_pylist()


def test_frames_do_not_depend_on_how_the_decision_stream_is_batched(sources) -> None:
    decisions = read_decisions(sources[0].decision_parts)
    whole = frames_of(decisions, decisions.num_rows)
    assert len(whole) == decisions.num_rows
    assert all(len(frames) == 2 for frames in whole)
    assert frames_of(decisions, 7) == whole
    # Buys and takes change the mover's rows, so frames never repeat.
    assert whole[0] != whole[1]


def test_choice_rows_follow_the_recorded_choice_order_whatever_the_batching(sources) -> None:
    decisions = read_decisions(sources[0].decision_parts)

    def extracted(batch_rows: int) -> pa.Table:
        reader = pa.RecordBatchReader.from_batches(
            decisions.schema, decisions.to_batches(max_chunksize=batch_rows))
        return _extract_nnue_choice_rows_arrow(str(CATALOG), MAX_GAME_PLIES, 2, reader).read_all()

    whole = extracted(decisions.num_rows)
    assert [len(choices) for choices in whole["choices"].to_pylist()] == (
        decisions["candidate_count"].to_pylist())
    keys = whole["action_keys"].to_pylist()
    assert all(
        selected in choices
        for selected, choices in zip(decisions["selected_action_key"].to_pylist(), keys)
    )
    assert extracted(5).equals(whole)


def test_sharing_folds_counts_as_increments_and_card_relations_by_attribute() -> None:
    table = _nnue_row_table(str(CATALOG), 2)
    sharing = nnue_row_sharing(table)
    folded = sharing.fold(torch.ones(sharing.parameters, 1)).squeeze(1).numpy()
    family = np.array(table["family"].to_pylist())
    ordered = table["ordered"].to_numpy(zero_copy_only=False)
    # Unit parameters: a count row sums to its value, a card relation to 2.
    assert np.array_equal(folded[ordered], table["value"].to_numpy()[ordered].astype(np.float32))
    assert np.all(folded[family == "card_relation"] == 2.0)
    assert np.all(folded[~ordered & (family != "card_relation")] == 1.0)

    weights = sharing.fold(torch.randn(sharing.parameters, 3, generator=torch.Generator().manual_seed(3)))
    relation = np.nonzero(family == "card_relation")[0]
    keys = list(zip(*(table[name].to_numpy()[relation] for name in (
        "seat_offset", "zone", "value", "card_tier", "card_bonus", "card_prestige"))))
    first: dict[tuple, int] = {}
    shared = 0
    for row, key in zip(relation, keys):
        if key in first:
            assert torch.equal(weights[row], weights[first[key]])
            shared += 1
        else:
            first[key] = row
    assert shared > 0
    # Same tier and colour, different prestige: one shared parameter.
    by_class = {}
    for row, key in zip(relation, keys):
        other = by_class.setdefault(key[:5], (row, key[5]))
        if other[1] != key[5]:
            assert not torch.equal(weights[row], weights[other[0]])
            break
    else:
        pytest.fail("the catalog has two prestige values in some tier and colour")


def test_choice_sharing_folds_identity_counts_as_increments() -> None:
    rows = _nnue_row_table(str(CATALOG), 2)
    identity = _nnue_choice_row_table(2)
    sharing = nnue_choice_sharing(rows, identity)
    folded = sharing.fold(torch.ones(sharing.parameters, 1)).squeeze(1).numpy()
    state = nnue_row_sharing(rows)
    assert np.array_equal(folded[:rows.num_rows], state.fold(torch.ones(state.parameters, 1)).squeeze(1).numpy())
    ordered = identity["ordered"].to_numpy(zero_copy_only=False)
    tail = folded[rows.num_rows:]
    assert np.array_equal(tail[ordered], identity["value"].to_numpy()[ordered].astype(np.float32))
    assert np.all(tail[~ordered] == 1.0)


@pytest.fixture(scope="module")
def cache(sources, tmp_path_factory: pytest.TempPathFactory):
    return prepare_training_cache(
        [source.root for source in sources], TRAIN_ONLY_SPLIT,
        tmp_path_factory.mktemp("nnue-cache"), feature_contract=nnue_features(CONFIG),
        catalog_path=CATALOG,
    )


def _bags(rows: np.ndarray, offsets: np.ndarray) -> list[list[int]]:
    return [part.tolist() for part in np.split(rows, offsets[1:])]


def test_cached_rows_of_any_segments_are_the_native_rows_of_their_decisions(sources, cache) -> None:
    decisions = pa.concat_tables(read_decisions(source.decision_parts) for source in sources)
    native = _extract_nnue_choice_rows_arrow(
        str(CATALOG), MAX_GAME_PLIES, 2,
        decisions.select(["observation", "decision_phase"]).to_reader()).read_all()
    rows = cache.rows("train")
    assert len(rows) == decisions.num_rows
    order = np.random.default_rng(7).permutation(rows)
    batch = cache.batch(order)
    frames = [native["frames"][int(row)].as_py() for row in order]
    assert _bags(batch["value_rows"], batch["value_offsets"]) == [
        frame for decision in frames for frame in decision]
    assert _bags(batch["policy_rows"], batch["policy_offsets"]) == [
        decision[0] for decision in frames]
    choices = [native["choices"][int(row)].as_py() for row in order]
    signed = (batch["entry_rows"].astype(np.int64) + 1) * batch["entry_signs"]
    flat_choices = [choice for decision in choices for choice in decision]
    assert [signed[batch["entry_choices"] == index].tolist()
            for index in range(len(flat_choices))] == flat_choices
    width = batch["action_masks"].shape[1]
    assert batch["choice_decisions"].tolist() == [
        position for position, decision in enumerate(choices) for _ in decision]
    assert np.array_equal(batch["candidate_pad_index"] // width, batch["choice_decisions"])
    targets = decisions["policy_target"].to_pylist()
    assert batch["policy_targets"].tolist() == pytest.approx(
        [value for row in order for value in targets[int(row)]])


def _run(steps: int) -> dict:
    return {
        "contract": "sml-training-run-v5",
        "sources": None,
        "preparation": {
            "feature_contract": nnue_features(CONFIG),
            "policy_target_contract": "sml-candidate-policy-target-v1",
            "value_target_contract": "sml-terminal-wdl-v1",
            "split": TRAIN_ONLY_SPLIT,
            "sampling": None,
        },
        "model": {
            "contract": NNUE_MODEL_CONTRACT,
            "resolved_config": CONFIG,
            "config_sha256": sha256_bytes(canonical_json_bytes(CONFIG)),
        },
        "initialization": {"kind": "fresh", "parameter_seed": 11},
        "objective": {"value_loss_weight": 1.0, "search_value_mix": None},
        "optimization": {
            "batch_size": 64,
            "sample_order_seed": 3,
            "adamw": {"learning_rate": 5e-3, "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": 0.0},
            "schedule": None,
            "precision": "float32",
            "gradient_accumulation": 1,
            "gradient_clipping": None,
            "stopping": {"max_epochs": steps, "max_optimizer_steps": None},
        },
    }


@pytest.fixture(scope="module")
def trained(sources, cache, tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("nnue-train")
    run = _run(12)
    run["sources"] = [source.artifact_ref for source in sources]
    return train_fresh(resolve_training_run(run), cache, root / "checkpoints", root / "logs",
                       checkpoint_interval=1000, catalog_path=CATALOG)


def test_softened_eat_targets_refuse_an_nnue_reference_at_resolution(trained) -> None:
    from splendor_ai.training.reference_entropy import policy_target_reference

    target = {"contract": "sml-reference-softened-policy-target-v1",
              "reference": trained.artifact_ref, "entropy_ratio": 1.0}
    with pytest.raises(ValueError, match="EAT reference"):
        policy_target_reference(target, {trained.artifact_ref["payload_sha256"]: trained.root},
                                device_type="cpu")


def test_reopening_nnue_checkpoint_preserves_rng(trained) -> None:
    before = torch.get_rng_state()
    trained.model()
    assert torch.equal(torch.get_rng_state(), before)


def test_the_learner_fits_an_nnue_model_to_its_targets(trained, cache, tmp_path: Path) -> None:
    metrics = evaluate_checkpoint(trained, cache, tmp_path, split="train", catalog_path=CATALOG)
    assert metrics["train/policy_cross_entropy"] < metrics["train/policy_uniform_cross_entropy"] - 0.3
    assert metrics["train/share_logloss"] < np.log(2.0)
    with pytest.raises(ValueError, match="EAT checkpoint"):
        export_onnx_model(trained, tmp_path / "onnx")


@pytest.fixture(scope="module")
def actor(sources, trained, tmp_path_factory: pytest.TempPathFactory):
    return export_nnue_checkpoint(
        trained, tmp_path_factory.mktemp("nnue-actor") / "actor", check_source=sources[0].root,
        catalog_path=CATALOG)


def test_an_exported_actor_holds_integer_networks_that_track_the_fit(sources, trained, actor) -> None:
    manifest = actor.manifest
    assert manifest["row_contract"] == NNUE_ROW_CONTRACT
    assert manifest["choice_row_contract"] == NNUE_CHOICE_ROW_CONTRACT
    assert manifest["policy"]["contract"] == NNUE_POLICY_CONTRACT
    assert manifest["source_checkpoint"] == trained.artifact_ref
    assert manifest["value"]["integer_check"]["share_abs_error_max"] < 0.02
    assert manifest["policy"]["integer_check"]["top1_flip_share"] <= 0.02
    assert manifest["policy"]["integer_check"]["kl_mean"] < 1e-3
    assert open_actor(actor.root) == actor

    decisions = read_decisions(sources[0].decision_parts)

    def integer_logits(batch_rows: int) -> list:
        reader = pa.RecordBatchReader.from_batches(
            decisions.schema, decisions.to_batches(max_chunksize=batch_rows))
        return _evaluate_nnue_policy_arrow(str(CATALOG), MAX_GAME_PLIES, str(actor.policy_path),
                                           reader).read_all().column("logits").to_pylist()

    whole = integer_logits(decisions.num_rows)
    assert [len(logits) for logits in whole] == decisions["candidate_count"].to_pylist()
    assert integer_logits(5) == whole


def test_an_actor_whose_weights_changed_is_refused(actor, tmp_path: Path) -> None:
    copy = tmp_path / "actor"
    shutil.copytree(actor.root, copy)
    weights = copy / "policy.nnue"
    weights.write_bytes(weights.read_bytes()[:-1] + b"\0")
    with pytest.raises(ValueError, match="payload is invalid"):
        open_actor(copy)


def _search(budget: int) -> dict:
    return {
        "contract": PUCT_CONTRACT, "simulation_budget": budget, "c_puct": 1.0,
        "prior_temperature": 1.0, "fpu_reduction": 0.0, "root_noise": None,
        "move_selection": {"temperature": 0.0, "opening": None}, "reuse_tree": False,
        "cleanup": None, "model_simulations": budget, "proof": None,
    }


def test_an_nnue_actor_plays_arenas_and_generates_self_play(actor, tmp_path: Path) -> None:
    search = _search(8)
    searched = {"contract": SEARCH_POLICY_CONTRACT, "model": actor.artifact_ref, "search": search,
                "belief": {"temperature": 1.0, "floor": 0.1}}
    raw = {"contract": RAW_POLICY_CONTRACT, "model": actor.artifact_ref, "selection": "sampled",
           "exploration": None, "proof": None}
    request = {"max_game_plies": MAX_GAME_PLIES, "start_source": {"kind": "initial_setup"},
               "player_a": searched, "player_b": raw, "arena_root": 5, "pair_count": 2}

    def play(concurrent, workers):
        return run_evaluation_arena(
            request, model_locations={actor.manifest["payload_sha256"]: actor}, catalog_path=CATALOG,
            concurrent_games=concurrent, parallel_workers=workers)

    # Integer inference is batch independent.
    evidence = play(2, 2)
    assert evidence == play(1, 1)
    work = evidence["work"]
    assert int(work["player_a"]["simulations"]) > 0 and int(work["player_b"]["simulations"]) == 0

    source = generate_self_play_source(
        {"contract": SELF_PLAY_REQUEST_CONTRACT, "max_game_plies": MAX_GAME_PLIES,
         "start_source": {"kind": "initial_setup"}, "execution_root": 3, "group_count": 1,
         "generator": actor.artifact_ref, "search": search, "playout_cap": None, "loop": None},
        actor.root, tmp_path / "self-play", catalog_path=CATALOG, concurrent_games=2,
        parallel_workers=1)
    assert source.manifest["source"]["generator"] == actor.artifact_ref
    assert int(source.manifest["decision_count"]) > 0


def test_nnue_loop_extends_from_its_integer_challenger_and_monitors_complete_transfers(
    actor, trained, sources, tmp_path: Path,
) -> None:
    run = _run(1)
    del run["optimization"]["sample_order_seed"]
    loop = {
        "contract": "sml-self-play-loop-v10",
        "initial_incumbent": {"actor": actor.artifact_ref, "checkpoint": trained.artifact_ref},
        "game": game_identity(),
        "max_game_plies": MAX_GAME_PLIES,
        "loop_seed": 818,
        "generation_bound": 1,
        "self_play": {
            "start_source": {"kind": "initial_setup"},
            "group_budget": 1,
            "search": _search(2),
            "playout_cap": None,
        },
        "replay_window_generations": 3,
        "supervised_anchor": sources[0].artifact_ref,
        "challenger_training": {
            key: run[key] for key in ("model", "objective", "optimization", "preparation")
        },
        "arena": {
            "mode": "monitor",
            "start_source": {"kind": "initial_setup"},
            "policy_search": _search(2),
            "pair_count": 200,
            "gate": {"contract": "sml-promotion-gate-v2", "alpha": 0.01},
        },
    }
    locations = {a.artifact_ref["payload_sha256"]: a.root for a in (actor, trained, sources[0])}
    request = {"loop": loop, "execution": {
        "run_root": tmp_path, "checkpoint_interval_steps": 1000,
        "self_play_concurrent_games": 2, "self_play_parallel_workers": 1}}
    first, = run_self_play_loop(request, locations, catalog_path=CATALOG)
    published = open_actor(first.root.parent / "training/actor")
    assert published.manifest["source_checkpoint"] == first.manifest["challenger"]["checkpoint"]

    monitor_loop = dict(loop)
    loop["generation_bound"] = 2
    resumed, second = run_self_play_loop(request, locations, catalog_path=CATALOG)
    assert resumed.artifact_ref == first.artifact_ref
    source = json.loads((second.root.parent / "self-play/manifest.json").read_bytes())
    assert source["source"]["generator"] == published.artifact_ref

    missing = tmp_path / "in-transit"
    published.policy_path.rename(missing)
    assert run_loop_monitor(monitor_loop, tmp_path, locations, catalog_path=CATALOG) == []
    missing.rename(published.policy_path)
    monitor, = run_loop_monitor(monitor_loop, tmp_path, locations, catalog_path=CATALOG)
    assert monitor.manifest["actor"]["actor"] == published.artifact_ref
