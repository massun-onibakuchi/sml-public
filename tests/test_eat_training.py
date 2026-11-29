import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from splendor_ai.bindings import GUMBEL_CONTRACT, PUCT_CONTRACT
from splendor_ai.training.checkpoint import export_onnx_model
from splendor_ai.eat.actor import open_onnx_model
from splendor_ai.arena.play import run_arena
from splendor_ai.sources.self_play import generate_self_play_source

from splendor_ai.eat.config import EAT_MODEL_CONTRACT
from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_RANGES,
    EAT_INPUT_CONTRACT,
    ENTITY_COUNT,
    ENTITY_WIDTH,
    KIND_COLUMNS,
    TIER_COLUMN_BASE,
)
from splendor_ai.preparation.cache import prepare_training_cache
from splendor_ai.sources.payload import read_decisions
from splendor_ai.sources.supervised import (
    generate_supervised_source,
    open_supervised_source,
)
from splendor_ai.artifacts.identity import canonical_json_bytes, sha256_bytes
from splendor_ai.training.checkpoint import open_learner_checkpoint
from splendor_ai.training.contracts import resolve_training_run
from splendor_ai.training.objective import expand_policy_targets
from splendor_ai.training.evaluation import evaluate_checkpoint
from splendor_ai.training.fit import resume_training, train_fresh
from splendor_ai.training.learner import PolicyValueLearner
from tests.helpers import cache_column, three_way_split
from tests.test_training import _run, _source_request


@pytest.fixture
def eat_run(tmp_path: Path):
    source = generate_supervised_source(
        _source_request(group_count=3), tmp_path / "source"
    )
    source = open_supervised_source(source.root)
    run = _run(source.artifact_ref["payload_sha256"])
    config = {
        "contract": EAT_MODEL_CONTRACT,
        "width": 16,
        "state_layers": 1,
        "attention_heads": 2,
        "feed_forward_width": 32,
        "dropout": 0.1,
    }
    run["model"] = {
        "contract": EAT_MODEL_CONTRACT,
        "resolved_config": config,
        "config_sha256": sha256_bytes(canonical_json_bytes(config)),
    }
    run["preparation"]["feature_contract"] = EAT_INPUT_CONTRACT
    run["preparation"]["split"] = three_way_split(source)
    run["optimization"]["batch_size"] = 4
    run["optimization"]["gradient_accumulation"] = 2
    run = resolve_training_run(run)
    cache = prepare_training_cache(
        [source.root],
        run["preparation"]["split"],
        tmp_path / "cache",
    )
    return run, cache


def test_eat_dropout_resume_preserves_updates_and_terminal_validation(
    eat_run, tmp_path: Path
):
    run, cache = eat_run
    selected = train_fresh(
        run,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
        data_workers=1,
    )
    resumed = resume_training(
        run,
        tmp_path / "checkpoints/checkpoint-000000000001",
        cache,
        tmp_path / "resumed",
        tmp_path / "logs",
        checkpoint_interval=1,
        data_workers=1,
    )
    for name, value in selected.model_state().items():
        torch.testing.assert_close(resumed.model_state()[name], value, rtol=0, atol=0)
    original = torch.load(
        tmp_path / "checkpoints/checkpoint-000000000002/checkpoint.ckpt",
        weights_only=False,
    )
    restored = torch.load(
        tmp_path / "resumed/checkpoint-000000000002/checkpoint.ckpt", weights_only=False
    )
    for index, state in original["optimizer_states"][0]["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                restored["optimizer_states"][0]["state"][index][name],
                value,
                rtol=0,
                atol=0,
            )
    assert restored["lr_schedulers"] == original["lr_schedulers"]
    assert restored["sml"]["progress"] == original["sml"]["progress"]
    assert restored["sml"]["progress"]["next_batch_index"] > 0
    events = EventAccumulator(
        str(tmp_path / "logs" / selected.manifest["training_identity"] / "fit")
    ).Reload()
    terminal = EventAccumulator(
        str(
            tmp_path
            / "logs"
            / f"{selected.manifest['training_identity']}-terminal-validation"
            / "version_0"
        )
    ).Reload()
    validation = evaluate_checkpoint(
        selected, cache, tmp_path / "logs", split="validation"
    )
    assert terminal.Scalars("validation/loss")[-1].value == pytest.approx(
        validation["validation/loss"]
    )
    assert np.isfinite(events.Scalars("train/loss_step")[0].value)
    metrics = evaluate_checkpoint(resumed, cache, tmp_path / "logs", split="test")
    assert all(np.isfinite(value) for value in metrics.values())
    assert open_learner_checkpoint(resumed.root).artifact_ref == resumed.artifact_ref


def test_eat_cache_batch_gathers_entity_references_per_candidate(eat_run):
    """A batch's references stay aligned with its candidates and keep their nulls.

    The candidate columns are gathered through a ragged index, so a reference that
    was gathered per row, padded, or transposed would still typecheck while naming
    an unrelated entity.
    """
    _, cache = eat_run
    rows = cache.rows("train")[:4]
    batch = cache.batch(rows)
    references = batch["entity_reference_indices"]
    offsets = cache_column(cache, "candidate_offsets")
    assert np.array_equal(
        references,
        np.concatenate(
            [
                cache_column(cache, "entity_reference_indices")[
                    offsets[row] : offsets[row + 1]
                ]
                for row in rows
            ]
        ),
    )
    assert np.any(references == -1)
    candidate_row = np.repeat(np.arange(len(rows)), batch["action_masks"].sum(axis=1))
    # References name state grid slots, so the packed entity rows go back on that grid
    # before the reference is checked: a row packed at the wrong slot would leave its
    # reference naming an unrelated entity.
    grid = np.zeros((len(rows) * ENTITY_COUNT, ENTITY_WIDTH), dtype=np.float32)
    occupied = np.zeros(len(rows) * ENTITY_COUNT, dtype=bool)
    grid[batch["entity_pad_index"]] = batch["entity_tokens"]
    occupied[batch["entity_pad_index"]] = True
    grid = grid.reshape(len(rows), ENTITY_COUNT, ENTITY_WIDTH)
    occupied = occupied.reshape(len(rows), ENTITY_COUNT)
    tier_targets = np.zeros(len(references), dtype=bool)
    for column, ranges in enumerate(CANDIDATE_REFERENCE_RANGES):
        named = references[:, column]
        present = named >= 0
        owners = candidate_row[present]
        assert occupied[owners, named[present]].all()
        # Every named row lies in one of the column's ranges and carries that range's kind.
        matched = np.zeros(int(present.sum()), dtype=bool)
        for (begin, end), kind in ranges:
            inside = (named[present] >= begin) & (named[present] < end)
            assert np.all(grid[owners[inside], named[present][inside], KIND_COLUMNS[kind]] > 0.5)
            matched |= inside
            if kind == "tier":
                tier_targets[np.flatnonzero(present)[inside]] = True
        assert matched.all()
    # Blind reservations target their tier summary rows.
    assert np.any(tier_targets)


def test_eat_fp16_empty_deck_tier_has_finite_loss_and_gradients(eat_run):
    run, cache = eat_run
    learner = PolicyValueLearner(run, "probe", 2)
    raw = cache.batch(cache.rows("train")[:3])
    batch = expand_policy_targets(
        {name: torch.from_numpy(value) for name, value in raw.items()}
    )
    tier_three = batch["pool_card_tokens"][:, TIER_COLUMN_BASE + 2] > 0.5
    assert batch["unknown_cards"][:, tier_three].any()
    batch["unknown_cards"] = batch["unknown_cards"] & ~tier_three
    # Exercise fp16's inability to represent the -1e9 mask, without requiring CUDA.
    with torch.autocast("cpu", dtype=torch.float16):
        policy, wdl = learner.network.outputs(batch)
        loss = learner.network.losses(
            batch,
            learner.resolved_run["objective"],
            use_search_value=False,
            outputs=(policy, wdl),
        )["loss"]
    assert not batch["action_masks"].all()
    assert torch.isfinite(policy).all()
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in learner.parameters()
        if parameter.grad is not None
    )


def test_eat_learner_artifact_supports_both_native_search_algorithms(
    eat_run, tmp_path: Path
):
    run, cache = eat_run
    checkpoint = train_fresh(
        run,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
        checkpoint_selection="external",
    )
    model = open_onnx_model(export_onnx_model(checkpoint, tmp_path / "onnx").root)
    supervised = open_supervised_source(tmp_path / "source")
    searches = (
        {
            "contract": PUCT_CONTRACT,
            "simulation_budget": 2,
            "c_puct": 1.0,
            "prior_temperature": 1.0,
            "fpu_reduction": 0.0,
            "reuse_tree": False,
            "cleanup": None,
            "root_noise": None,
            "move_selection": {"temperature": 0.0, "opening": None},
            "model_simulations": 2,
            "proof": None,
        },
        {
            "contract": GUMBEL_CONTRACT,
            "simulation_budget": 2,
            "max_considered_candidates": 2,
            "improvement_scale": 1.0,
            "reuse_tree": False,
            "model_simulations": 2,
            "proof": None,
        },
    )
    for search in searches:
        source = generate_self_play_source(
            {
                "contract": "sml-self-play-generation-v3",
                "max_game_plies": supervised.manifest["max_game_plies"],
                "start_source": {"kind": "initial_setup"},
                "execution_root": 812,
                "group_count": 1,
                "generator": model.artifact_ref,
                "search": search,
                "playout_cap": None,
                "loop": None,
            },
            model.root,
            tmp_path / search["contract"],
            parallel_workers=1,
        )
        np.testing.assert_allclose(
            [sum(row) for row in read_decisions(source.decision_parts)["policy_target"].to_pylist()],
            1.0,
            atol=1e-5,
        )
        assert read_decisions(source.decision_parts)["completed_simulations"].to_pylist() == [2] * len(
            read_decisions(source.decision_parts)
        )
        arena = run_arena(
            model,
            model,
            {
                "max_game_plies": supervised.manifest["max_game_plies"],
                "start_source": {"kind": "initial_setup"},
                "search": search,
                "arena_root": 913,
                "pair_count": 1,
            },
            parallel_workers=1,
        )
        assert arena.result.shape == (1, 2, 2)
        assert arena.aggregate()["games"] == "2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
@pytest.mark.parametrize("precision", ["float16-mixed", "bfloat16-mixed"])
def test_eat_cuda_clipping_and_validation(eat_run, tmp_path: Path, precision: str):
    run, cache = eat_run
    run = copy.deepcopy(run)
    run["optimization"]["precision"] = precision
    selected = train_fresh(
        resolve_training_run(run),
        cache,
        tmp_path / "gpu",
        tmp_path / "logs",
        checkpoint_interval=1,
        device_type="cuda",
    )
    assert all(torch.isfinite(value).all() for value in selected.model_state().values())
    events = EventAccumulator(
        str(
            tmp_path
            / "logs"
            / f"{selected.manifest['training_identity']}-terminal-validation"
            / "version_0"
        )
    ).Reload()
    assert np.isfinite(events.Scalars("validation/loss")[-1].value)
