import copy
import dataclasses
import json
import math
import pickle
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader

import splendor_ai.training.checkpoint as checkpoint_module
import splendor_ai.training.evaluation as evaluation_module
import splendor_ai.training.fit as fit_module
from splendor_ai.eat.config import resolve_eat_model_config
from splendor_ai.preparation.cache import prepare_training_cache
from splendor_ai.artifacts.identity import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from splendor_ai.preparation.split import assign_groups, resolve_split
from splendor_ai.sources.supervised import (
    generate_supervised_source,
    open_supervised_source,
)
from splendor_ai.training.checkpoint import open_learner_checkpoint
from splendor_ai.training.contracts import (
    resolve_training_run,
    resolve_training_settings,
    training_identity,
    training_steps,
)
from splendor_ai.training.data import (
    _collator,
    _PreparedRows,
    _RowBatches,
    _StatefulTrainingLoader,
)
from splendor_ai.training.evaluation import evaluate_checkpoint
from splendor_ai.training.fit import resume_training, train_fresh, train_warm_start
from splendor_ai.training.learner import PolicyValueLearner
from splendor_ai.training.optimization import learning_rate_at_step
from splendor_ai.training.metric_reduction import EvaluationTotals
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.objective import evaluation_metrics, joint_loss
from splendor_ai.training.row_metrics import dump_checkpoint_row_metrics
from tests.helpers import cache_column, teacher, three_way_split

CATALOG = Path("cppsml/data/sml-standard-catalog-v1/catalog.json")
SPLIT = {
    "contract": "sml-group-split-v2",
    "seed": 123,
    "train_weight": 1,
    "validation_weight": 0,
    "test_weight": 0,
}


def _source_request(*, group_count: int = 1) -> dict:
    return {
        "contract": "sml-supervised-generation-v1",
        "max_game_plies": 120,
        "start_source": {"kind": "initial_setup"},
        "execution_root": 991,
        "matchups": [
            {
                "teacher_a": teacher(),
                "teacher_b": teacher(),
                "group_count": group_count,
            }
        ],
    }


def _two_way_split(source) -> dict:
    """A train/test-only split (no validation bucket) with both buckets nonempty."""
    coordinates = source.episodes["start_coordinate"].to_pylist()[::2]
    for seed in range(1000):
        candidate = {
            "contract": "sml-group-split-v2",
            "seed": seed,
            "train_weight": 1,
            "validation_weight": 0,
            "test_weight": 1,
        }
        resolved = resolve_split(candidate)
        assigned = set(assign_groups(
            resolved, source.manifest["payload_sha256"], source.manifest["start_source"], coordinates
        ))
        if assigned == {0, 2}:
            return candidate
    raise AssertionError("failed to find a two-way split seed")


def _run(source_digest: str, *, max_steps: int | None = 2) -> dict:
    model = resolve_eat_model_config(
        {
            "contract": "sml-eat-policy-value-v6",
            "width": 16,
            "state_layers": 1,
            "attention_heads": 2,
            "feed_forward_width": 32,
            "dropout": 0.0,
        }
    )
    return {
        "contract": "sml-training-run-v5",
        "sources": [
            {
                "kind": "sml-supervised-pv-data-v3",
                "payload_sha256": source_digest,
            }
        ],
        "preparation": {
            "feature_contract": "sml-eat-semantic-v5",
            "policy_target_contract": "sml-candidate-policy-target-v1",
            "value_target_contract": "sml-terminal-wdl-v1",
            "split": SPLIT,
            "sampling": None,
        },
        "model": {
            "contract": model["contract"],
            "resolved_config": model,
            "config_sha256": sha256_bytes(canonical_json_bytes(model)),
        },
        "initialization": {"kind": "fresh", "parameter_seed": 17},
        "objective": {"value_loss_weight": 0.5, "search_value_mix": None},
        "optimization": {
            "batch_size": 25,
            "sample_order_seed": 123,
            "adamw": {
                "learning_rate": 1e-3,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.01,
            },
            "schedule": {
                "contract": "sml-cosine-decay-v1",
                "warmup_steps": 0,
                "minimum_lr_ratio": 0.1,
            },
            "precision": "float32",
            "gradient_accumulation": 1,
            "gradient_clipping": {"max_norm": 1.0},
            "stopping": {"max_epochs": 2, "max_optimizer_steps": max_steps},
        },
    }


def test_training_resolution_identity_permutation_and_schedule() -> None:
    raw = _run("0" * 64)
    raw["preparation"]["sampling"] = {
        "contract": "sml-cache-sampling-v1",
        "seed": 19,
        "train": {"group_quota": None, "row_budget": None},
        "validation": {"group_quota": None, "row_budget": None, "seed": 23},
        "test": None,
    }
    resolved = resolve_training_run(raw)
    assert resolved["initialization"]["parameter_seed"] == "17"
    assert resolved["optimization"]["sample_order_seed"] == "123"
    assert resolved["optimization"]["schedule"]["warmup_steps"] == "0"
    assert resolved["preparation"]["sampling"]["validation"]["seed"] == "23"
    assert training_identity(resolved) == training_identity(
        resolve_training_run(resolved)
    )

    sampler = _RowBatches(8, 3, 123)
    assert [batch.tolist() for batch in sampler] == [[1, 6, 4], [7, 0, 5], [2, 3]]
    sampler.set_epoch(1)
    assert np.concatenate(list(sampler)).tolist() == [6, 0, 3, 2, 1, 4, 5, 7]

    schedule = resolved["optimization"]["schedule"]
    assert learning_rate_at_step(0, 4, 1.0, schedule) == pytest.approx(1.0)
    assert learning_rate_at_step(3, 4, 1.0, schedule) == pytest.approx(0.1)
    assert training_steps(resolved, 5) == (1, 1, 2)

    invalid = _run("0" * 64, max_steps=1)
    invalid["optimization"]["schedule"]["warmup_steps"] = 1
    with pytest.raises(ValueError, match="warmup_steps"):
        training_steps(resolve_training_run(invalid), 5)


def test_resumed_loader_yields_exact_suffix_without_discarding_batches() -> None:
    class CountingCache:
        def __init__(self) -> None:
            self.calls: list[np.ndarray] = []

        def batch(self, rows) -> dict[str, np.ndarray]:
            rows = np.asarray(rows, dtype=np.int64).copy()
            self.calls.append(rows)
            return {"row": rows}

    cache = CountingCache()
    rows = np.arange(10, dtype=np.int64)
    batch_size = 3
    resume_batch_index = 2
    seed = 123
    epoch = 1
    sampler = _RowBatches(len(rows), batch_size, seed)
    sampler.set_epoch(epoch)
    expected = np.concatenate(list(sampler)).tolist()

    loader = _StatefulTrainingLoader(
        _PreparedRows(rows, cache),
        batch_size=None,
        sampler=_RowBatches(len(rows), batch_size, seed),
        collate_fn=_collator(),
        num_workers=0,
    )
    loader.load_state_dict(
        {"epoch_index": epoch, "next_batch_index": resume_batch_index}
    )

    assert loader.state_dict() == {
        "epoch_index": epoch,
        "next_batch_index": resume_batch_index,
    }
    iterator = iter(loader)
    assert cache.calls == []
    first = next(iterator)
    assert len(cache.calls) == 1
    assert np.array_equal(
        cache.calls[0],
        expected[
            resume_batch_index * batch_size : (resume_batch_index + 1) * batch_size
        ],
    )
    assert first["row"].tolist() == expected[
        resume_batch_index * batch_size : (resume_batch_index + 1) * batch_size
    ]
    assert loader.state_dict() == {
        "epoch_index": epoch,
        "next_batch_index": resume_batch_index + 1,
    }

    remaining = [value for batch in iterator for value in batch["row"].tolist()]
    assert remaining == expected[(resume_batch_index + 1) * batch_size :]
    assert np.array_equal(
        np.concatenate(cache.calls), expected[resume_batch_index * batch_size :]
    )
    assert loader.state_dict() == {"epoch_index": epoch + 1, "next_batch_index": 0}


def test_loader_batch_fetch_preserves_order_with_spawn_workers(tmp_path: Path) -> None:
    source = generate_supervised_source(
        _source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root], SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    rows = cache.rows("train")
    dataset = _PreparedRows(rows[:6][::-1], cache)
    collate = _collator()

    serialized = pickle.dumps(dataset)
    assert len(serialized) < 100_000
    restored = pickle.loads(serialized)
    assert np.array_equal(restored.rows, rows[:6][::-1])
    assert pickle.loads(pickle.dumps(collate)).__class__ is collate.__class__
    loader = DataLoader(
        dataset,
        batch_size=None,
        sampler=_RowBatches(len(dataset), 2),
        collate_fn=collate,
        num_workers=2,
        multiprocessing_context="spawn",
    )
    observed = [
        value
        for batch in loader
        for value in batch["wdl_target"].tolist()
    ]
    assert observed == cache_column(cache, "wdl_target")[rows[:6][::-1]].tolist()


def test_learner_clips_gradients_consumed_by_fused_and_unfused_optimizers() -> None:
    resolved = resolve_training_run(_run("0" * 64))
    module = PolicyValueLearner(resolved, "identity", total_steps=1)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, fused=True)
    for parameter in module.parameters():
        parameter.grad = torch.full_like(parameter, 4.0)

    module.configure_gradient_clipping(optimizer, 1.0, "norm")

    def clipped_norm(scale: torch.Tensor | float) -> float:
        return float(
            torch.linalg.vector_norm(
                torch.stack(
                    [
                        torch.linalg.vector_norm(parameter.grad / scale)
                        for parameter in module.parameters()
                    ]
                )
            )
        )

    # The fused kernel scales every gradient as it reads it, so the coefficient
    # rides in the optimizer's gradient scale instead of a second pass over the
    # gradients; what the update consumes is clipped either way.
    assert clipped_norm(optimizer.grad_scale) == pytest.approx(1.0, abs=1e-4)
    unfused = torch.optim.AdamW(module.parameters(), lr=1e-3)
    for parameter in module.parameters():
        parameter.grad = torch.full_like(parameter, 4.0)
    module.configure_gradient_clipping(unfused, 1.0, "norm")
    assert clipped_norm(1.0) == pytest.approx(1.0, abs=1e-4)
    with pytest.raises(ValueError, match="norm algorithm"):
        module.configure_gradient_clipping(optimizer, 1.0, "value")


def test_configure_gradient_clipping_raises_for_fused_optimizer_under_a_scaler() -> None:
    resolved = resolve_training_run(_run("0" * 64))
    module = PolicyValueLearner(resolved, "identity", total_steps=1)
    optimizer = torch.optim.AdamW(module.parameters(), lr=1e-3, fused=True)
    module._trainer = SimpleNamespace(
        precision_plugin=SimpleNamespace(scaler=torch.amp.GradScaler("cpu"))
    )

    with pytest.raises(RuntimeError, match="gradient scaler"):
        module.configure_gradient_clipping(optimizer, 1.0, "norm")


def test_step_metrics_are_emitted_at_the_fixed_diagnostic_cadence() -> None:
    class Experiment:
        def __init__(self) -> None:
            self.scalars: list[tuple[str, float, int]] = []

        def add_scalar(self, tag, value, *, global_step):
            self.scalars.append((tag, float(value), global_step))

    experiment = Experiment()
    logger = type("Logger", (), {"experiment": experiment})()
    trainer = type("Trainer", (), {"global_step": 0, "logger": logger})()
    optimizer = type("Optimizer", (), {"param_groups": [{"lr": 0.125}]})()
    module = PolicyValueLearner(
        resolve_training_run(_run("0" * 64)), "identity", total_steps=65
    )
    module._trainer = trainer

    for step in range(130):
        trainer.global_step = step
        module._optimizer_window_sums = {
            "loss": torch.tensor(float(step + 1)),
            "policy_loss": torch.tensor(float(step + 2)),
            "value_loss": torch.tensor(float(step + 3)),
        }
        module._optimizer_window_rows = 1
        module.on_before_optimizer_step(optimizer)
    assert len(experiment.scalars) == 3 * 4
    for offset, _tag in enumerate(
        (
            "train/loss_step",
            "train/policy_loss_step",
            "train/value_loss_step",
            "optim/learning_rate",
        )
    ):
        events = experiment.scalars[offset::4]
        assert [event[2] for event in events] == [0, 64, 128]
    assert [event[1] for event in experiment.scalars[0::4]] == pytest.approx(
        [1, 65, 129]
    )
    assert [event[1] for event in experiment.scalars[3::4]] == [0.125] * 3
    checkpoint: dict = {}
    module.on_save_checkpoint(checkpoint)
    assert "step_metric" not in repr(checkpoint)


def test_training_resolution_rejects_unsupported_feature_and_model_identity() -> None:
    unsupported = _run("0" * 64)
    unsupported["preparation"]["feature_contract"] = "sml-eat-semantic-v2"
    with pytest.raises(ValueError, match="unsupported"):
        resolve_training_run(unsupported)

    mismatch = _run("0" * 64)
    mismatch["model"]["contract"] = "sml-eat-policy-value-v9"
    with pytest.raises(ValueError, match="model identity"):
        resolve_training_run(mismatch)


@pytest.mark.parametrize("weight", [0.0, 1.0, 1.5])
def test_searched_value_mix_keeps_a_terminal_anchor(weight: float) -> None:
    raw = _run("0" * 64)
    settings = {name: raw[name] for name in ("preparation", "model", "objective", "optimization")}
    settings["objective"]["search_value_mix"] = {"weight": weight}
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        resolve_training_settings(settings)
    settings["objective"]["search_value_mix"] = {"weight": 0.75}
    resolved = resolve_training_settings(settings)
    assert resolved["objective"]["search_value_mix"] == {"weight": 0.75}


def test_searched_value_mix_is_row_scoped_and_training_only() -> None:
    raw = _run("0" * 64)
    raw["objective"]["search_value_mix"] = {"weight": 0.5}
    with pytest.raises(ValueError, match="requires a self-play source"):
        resolve_training_run(raw)

    policy_logits = torch.zeros((2, 1))
    wdl_logits = torch.tensor([[2.0, 0.0, -2.0], [2.0, 0.0, -2.0]])
    losses = joint_loss(
        policy_logits,
        wdl_logits,
        torch.ones((2, 1)),
        torch.tensor([2, 2]),
        torch.ones((2, 1), dtype=torch.bool),
        1.0,
        root_value=torch.tensor([-1.0, -1.0]),
        has_root_value=torch.tensor([True, False]),
        search_value_mix_weight=0.5,
    )
    log_probabilities = torch.log_softmax(wdl_logits, dim=-1)
    expected = torch.stack(
        (
            -0.5 * log_probabilities[0, 0] - 0.5 * log_probabilities[0, 2],
            -log_probabilities[1, 2],
        )
    )
    assert torch.allclose(losses["value_loss_rows"], expected)

    raw["sources"] = [
        {"kind": "sml-self-play-pv-data-v9", "payload_sha256": "1" * 64}
    ]
    resolved = resolve_training_run(raw)
    module = PolicyValueLearner(
        resolved,
        training_identity(resolved),
        total_steps=1,
    )
    batch = {
        "policy_targets": torch.ones((2, 1)),
        "wdl_target": torch.tensor([2, 2]),
        "action_masks": torch.ones((2, 1), dtype=torch.bool),
        "root_value": torch.tensor([-1.0, -1.0]),
        "has_root_value": torch.tensor([True, False]),
    }
    objective = resolved["objective"]
    outputs = (policy_logits, wdl_logits)
    training = module.network.losses(
        batch, objective, use_search_value=True, outputs=outputs
    )
    evaluation = module.network.losses(
        batch, objective, use_search_value=False, outputs=outputs
    )
    assert torch.allclose(training["value_loss_rows"], expected)
    assert torch.allclose(
        evaluation["value_loss_rows"],
        torch.full((2,), -log_probabilities[0, 2]),
    )


def test_cuda_checkpoint_rng_capture_uses_execution_device_after_cpu_teardown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolved = resolve_training_run(_run("0" * 64))
    module = PolicyValueLearner(
        resolved,
        training_identity(resolved),
        total_steps=2,
        execution_device_type="cuda",
    )
    expected = [torch.arange(16, dtype=torch.uint8)]
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: expected)

    checkpoint: dict = {}
    module.on_save_checkpoint(checkpoint)

    assert module.device.type == "cpu"
    assert checkpoint["sml"]["cuda_rng_states"] == expected


def test_terminal_validation_produces_a_finite_loss(
    tmp_path: Path,
) -> None:
    published = generate_supervised_source(
        _source_request(group_count=3), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    split = three_way_split(source)
    run = _run(source.manifest["payload_sha256"], max_steps=1)
    run["preparation"]["split"] = split
    resolved = resolve_training_run(run)
    cache = prepare_training_cache(
        [source.root],
        resolved["preparation"]["split"],
        tmp_path / "cache",
        catalog_path=CATALOG,
    )
    checkpoint = train_fresh(
        resolved,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )

    loss = evaluation_module.validation_loss(
        checkpoint,
        cache,
        tmp_path / "terminal-logs",
        device_type="cpu",
        data_workers=0,
    )

    assert torch.isfinite(torch.tensor(loss))


@pytest.mark.parametrize(
    ("run_recipe", "cache_recipe"),
    [
        (None, {}),
        ({}, None),
        ({"seed": 19}, {"seed": 20}),
        ({"train_row_budget": 50}, {"train_row_budget": 51}),
    ],
    ids=("run-only", "cache-only", "different-seed", "different-train-row-budget"),
)
def test_fresh_training_rejects_sampling_contract_mismatch(
    tmp_path: Path,
    run_recipe: dict[str, int] | None,
    cache_recipe: dict[str, int] | None,
) -> None:
    source = generate_supervised_source(
        _source_request(group_count=3), tmp_path / "source", catalog_path=CATALOG
    )

    def sampling_recipe(recipe: dict[str, int] | None) -> dict | None:
        if recipe is None:
            return None
        sampling = {
            "contract": "sml-cache-sampling-v1",
            "seed": 19,
            "train": {"group_quota": None, "row_budget": None},
            "validation": {"group_quota": None, "row_budget": None},
            "test": {"group_quota": None, "row_budget": None},
        }
        sampling["seed"] = recipe.get("seed", sampling["seed"])
        sampling["train"]["row_budget"] = recipe.get("train_row_budget")
        return sampling

    run = _run(source.manifest["payload_sha256"], max_steps=1)
    run["preparation"]["sampling"] = copy.deepcopy(sampling_recipe(run_recipe))
    resolved = resolve_training_run(run)
    cache = prepare_training_cache(
        [source.root],
        SPLIT,
        tmp_path / "cache",
        sampling=copy.deepcopy(sampling_recipe(cache_recipe)),
        catalog_path=CATALOG,
    )

    with pytest.raises(
        ValueError, match="prepared cache contracts do not match the training run"
    ):
        train_fresh(
            resolved,
            cache,
            tmp_path / "checkpoints",
            tmp_path / "logs",
            checkpoint_interval=1,
        )


def test_fresh_training_accepts_matching_sampling_contract(tmp_path: Path) -> None:
    source = generate_supervised_source(
        _source_request(group_count=3), tmp_path / "source", catalog_path=CATALOG
    )
    sampling = {
        "contract": "sml-cache-sampling-v1",
        "seed": 19,
        "train": {"group_quota": None, "row_budget": None},
        "validation": {"group_quota": None, "row_budget": None},
        "test": {"group_quota": None, "row_budget": None},
    }
    run = _run(source.manifest["payload_sha256"], max_steps=1)
    run["preparation"]["sampling"] = sampling
    resolved = resolve_training_run(run)
    cache = prepare_training_cache(
        [source.root],
        SPLIT,
        tmp_path / "cache",
        sampling=sampling,
        catalog_path=CATALOG,
    )
    checkpoint = train_fresh(
        resolved,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )

    assert (
        checkpoint.manifest["resolved_run"]["preparation"]["sampling"]
        == cache.manifest["inputs"]["sampling"]
    )


class _StubCheckpoint:
    root = Path("/nonexistent")


def test_unselectable_training_names_the_metrics_it_observed() -> None:
    """A run that selects nothing must say whether validation never ran or every
    loss diverged: an A100 compile path once burned a whole step budget and the
    bare message could not distinguish the two."""
    publisher = fit_module._SelectionPublisher()
    publisher.select_terminal(float("nan"), _StubCheckpoint())

    assert publisher.best_checkpoint is None
    assert len(publisher.observed_losses) == 1
    assert math.isnan(publisher.observed_losses[0])


def test_checkpoint_publish_cleans_invalid_artifact_after_reopen_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = resolve_training_run(_run("0" * 64, max_steps=1))
    destination = tmp_path / "checkpoint"
    reopen_calls: list[Path] = []

    def reject(path: str | Path):
        path = Path(path)
        reopen_calls.append(path)
        assert path.is_dir()
        assert (path / "manifest.json").is_file()
        raise ValueError("invalid published checkpoint")

    monkeypatch.setattr(checkpoint_module, "open_learner_checkpoint", reject)
    trainer = SimpleNamespace(
        save_checkpoint=lambda path: Path(path).write_bytes(b"checkpoint")
    )
    with pytest.raises(ValueError, match="invalid published checkpoint"):
        checkpoint_module.publish_checkpoint(
            trainer,
            destination,
            resolved,
            training_identity(resolved),
            {},
            progress={"epoch_index": 0, "next_batch_index": 1, "optimizer_step": 1},
        )

    assert reopen_calls == [destination]
    assert not destination.exists()


def test_fresh_training_publishes_reopenable_interval_latest_and_selected_checkpoints(
    tmp_path: Path,
) -> None:
    source = generate_supervised_source(
        _source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root], SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=3)
    # Two batches per epoch keeps the epoch-boundary progress coordinates below
    # independent of how many rows the corpus happens to produce.
    train_rows = int(cache.rows("train").size)
    run["optimization"]["batch_size"] = (train_rows + 1) // 2
    resolved = resolve_training_run(run)
    checkpoint = train_fresh(
        resolved,
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )

    log_dir = tmp_path / "logs" / training_identity(resolved) / "fit"
    events = EventAccumulator(str(log_dir)).Reload()
    scalar_tags = set(events.Tags()["scalars"])
    assert "optim/learning_rate" in scalar_tags
    assert "train/policy_loss_step" in scalar_tags
    assert "train/policy_loss_epoch" in scalar_tags
    assert "train/value_loss_step" in scalar_tags
    assert "train/value_loss_epoch" in scalar_tags
    assert "data/source_mapping/text_summary" in events.Tags()["tensors"]

    assert checkpoint.root.name == "selected-checkpoint"
    assert checkpoint.manifest["progress"] == {
        "epoch_index": 1,
        "next_batch_index": "1",
        "optimizer_step": "3",
    }
    latest = open_learner_checkpoint(
        tmp_path / "checkpoints/checkpoint-000000000003"
    )
    assert latest.root != checkpoint.root
    assert latest.artifact_ref == checkpoint.artifact_ref

    train_fresh(
        resolved,
        cache,
        tmp_path / "fresh-restart-checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )
    restarted_events = EventAccumulator(str(log_dir)).Reload()
    for tag in (
        "train/loss_step",
        "train/policy_loss_step",
        "train/value_loss_step",
        "optim/learning_rate",
    ):
        assert [event.step for event in restarted_events.Scalars(tag)] == [0]

    interval = open_learner_checkpoint(
        tmp_path / "checkpoints" / "checkpoint-000000000001"
    )
    assert interval.manifest["progress"] == {
        "epoch_index": 0,
        "next_batch_index": "1",
        "optimizer_step": "1",
    }
    resume_training(
        resolved,
        interval,
        cache,
        tmp_path / "same-log-resumed-checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )
    resumed_events = EventAccumulator(str(log_dir)).Reload()
    for tag in (
        "train/loss_step",
        "train/policy_loss_step",
        "train/value_loss_step",
        "optim/learning_rate",
    ):
        assert [event.step for event in resumed_events.Scalars(tag)] == [0]
    boundary = open_learner_checkpoint(
        tmp_path / "checkpoints" / "checkpoint-000000000002"
    )
    assert boundary.manifest["progress"] == {
        "epoch_index": 1,
        "next_batch_index": "0",
        "optimizer_step": "2",
    }
    payload = torch.load(
        checkpoint.root / "checkpoint.ckpt", map_location="cpu", weights_only=False
    )
    with pytest.raises(ValueError, match="no enabled test split"):
        evaluate_checkpoint(checkpoint, cache, tmp_path / "test-logs", split="test")

    wrong_run = copy.deepcopy(resolved)
    wrong_run["objective"]["value_loss_weight"] = 0.75
    with pytest.raises(ValueError, match="does not match"):
        resume_training(
            wrong_run,
            interval,
            cache,
            tmp_path / "rejected-resume",
            tmp_path / "rejected-logs",
            checkpoint_interval=1,
        )

    resumed = resume_training(
        resolved,
        interval,
        cache,
        tmp_path / "resumed-checkpoints",
        tmp_path / "resumed-logs",
        checkpoint_interval=1,
    )
    resumed_payload = torch.load(
        resumed.root / "checkpoint.ckpt", map_location="cpu", weights_only=False
    )
    assert resumed.manifest["progress"] == checkpoint.manifest["progress"]
    for name, value in payload["state_dict"].items():
        assert torch.equal(value, resumed_payload["state_dict"][name])

    boundary_resumed = resume_training(
        resolved,
        boundary,
        cache,
        tmp_path / "boundary-resumed-checkpoints",
        tmp_path / "boundary-resumed-logs",
        checkpoint_interval=1,
    )
    boundary_payload = torch.load(
        boundary_resumed.root / "checkpoint.ckpt",
        map_location="cpu",
        weights_only=False,
    )
    for name, value in payload["state_dict"].items():
        assert torch.equal(value, boundary_payload["state_dict"][name])

    warm_run = _run(source.manifest["payload_sha256"], max_steps=1)
    warm_run["initialization"] = {
        "kind": "warm_start",
        "checkpoint": checkpoint.artifact_ref,
    }
    warm_run["optimization"]["adamw"]["learning_rate"] = 1e-30
    warm_run["optimization"]["adamw"]["weight_decay"] = 0.0
    resolved_warm = resolve_training_run(warm_run)
    warm = train_warm_start(
        resolved_warm,
        checkpoint,
        cache,
        tmp_path / "warm-checkpoints",
        tmp_path / "warm-logs",
        checkpoint_interval=1,
    )
    warm_payload = torch.load(
        warm.root / "checkpoint.ckpt", map_location="cpu", weights_only=False
    )
    assert warm.manifest["training_identity"] != checkpoint.manifest["training_identity"]
    assert warm.manifest["progress"]["optimizer_step"] == "1"
    for name, value in payload["state_dict"].items():
        assert torch.equal(value, warm_payload["state_dict"][name])
    # Warm start continues the parent's AdamW moments and step counters under the
    # child's own hyperparameters, without writing through to the parent's state.
    parent_steps = {
        index: float(state["step"])
        for index, state in payload["optimizer_states"][0]["state"].items()
    }
    assert parent_steps and set(parent_steps.values()) == {3.0}
    warm_optimizer = warm_payload["optimizer_states"][0]
    assert {
        index: float(state["step"]) for index, state in warm_optimizer["state"].items()
    } == {index: step + 1 for index, step in parent_steps.items()}
    assert max(group["lr"] for group in warm_optimizer["param_groups"]) <= 1e-30
    parent_state = payload["optimizer_states"][0]["state"]
    for index, state in checkpoint.optimizer_state()["state"].items():
        for name, value in state.items():
            assert torch.equal(value, parent_state[index][name])
    # One AdamW step from the parent's moments: with g = (m - b1 m0) / (1 - b1),
    # v - b2 v0 must equal (1 - b2) g^2; fresh moments (m0 = v0 = 0) violate it.
    beta1, beta2 = warm_run["optimization"]["adamw"]["betas"]
    for index, state in warm_optimizer["state"].items():
        m0, v0 = parent_state[index]["exp_avg"], parent_state[index]["exp_avg_sq"]
        gradient = (state["exp_avg"] - beta1 * m0) / (1 - beta1)
        torch.testing.assert_close(
            state["exp_avg_sq"] - beta2 * v0,
            (1 - beta2) * gradient.square(),
            rtol=1e-3,
            atol=1e-6 * float(v0.max()),
        )
    mismatched_betas = copy.deepcopy(warm_run)
    mismatched_betas["optimization"]["adamw"]["betas"] = [0.8, 0.999]
    with pytest.raises(ValueError, match="different AdamW betas"):
        train_warm_start(
            resolve_training_run(mismatched_betas),
            checkpoint,
            cache,
            tmp_path / "rejected-warm-checkpoints",
            tmp_path / "rejected-warm-logs",
            checkpoint_interval=1,
        )

def test_resume_with_gradient_accumulation_does_not_republish_resumed_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = generate_supervised_source(
        _source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root], SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=2)
    run["optimization"]["gradient_accumulation"] = 2
    train_rows = len(cache.rows("train"))
    assert train_rows > 1
    run["optimization"]["batch_size"] = train_rows - 1
    resolved = resolve_training_run(run)
    checkpoint_root = tmp_path / "checkpoints"
    observed: list[dict[str, torch.Tensor]] = []
    original_losses = EatTrainingNetwork.losses

    def record_losses(self, batch, objective, *, use_search_value, outputs=None):
        losses = original_losses(
            self,
            batch,
            objective,
            use_search_value=use_search_value,
            outputs=outputs,
        )
        if use_search_value:  # training steps only
            observed.append(
                {
                    name: losses[f"{name}_rows"].detach().clone()
                    for name in ("loss", "policy_loss", "value_loss")
                }
            )
        return losses

    monkeypatch.setattr(EatTrainingNetwork, "losses", record_losses)
    selected = train_fresh(
        resolved,
        cache,
        checkpoint_root,
        tmp_path / "logs",
        checkpoint_interval=1,
    )
    assert [len(rows["loss"]) for rows in observed] == [
        train_rows - 1,
        1,
        train_rows - 1,
        1,
    ]
    initial_events = EventAccumulator(
        str(tmp_path / "logs" / training_identity(resolved) / "fit")
    ).Reload()
    for name in ("loss", "policy_loss", "value_loss"):
        # Two batches form the first epoch's single accumulated optimizer step.
        expected = [torch.cat([rows[name] for rows in observed[:2]]).mean().item()]
        actual = [
            event.value for event in initial_events.Scalars(f"train/{name}_step")
        ]
        assert actual == pytest.approx(expected)
    interval = open_learner_checkpoint(
        checkpoint_root / "checkpoint-000000000001"
    )
    shutil.rmtree(selected.root)
    shutil.rmtree(checkpoint_root / "checkpoint-000000000002")

    resumed = resume_training(
        resolved,
        interval,
        cache,
        checkpoint_root,
        tmp_path / "resumed-logs",
        checkpoint_interval=1,
    )

    assert resumed.manifest["progress"]["optimizer_step"] == "2"
    events = EventAccumulator(
        str(tmp_path / "resumed-logs" / training_identity(resolved) / "fit")
    ).Reload()
    for tag in (
        "train/loss_step",
        "train/policy_loss_step",
        "train/value_loss_step",
        "optim/learning_rate",
    ):
        assert tag not in events.Tags()["scalars"]


def test_external_checkpoint_selection_skips_validation_and_preserves_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    published = generate_supervised_source(
        _source_request(group_count=3),
        tmp_path / "source",
        catalog_path=CATALOG,
    )
    source = open_supervised_source(published.root)
    split = three_way_split(source)
    cache = prepare_training_cache(
        [source.root], split, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=None)
    run["preparation"]["split"] = split
    run["optimization"]["batch_size"] = 10_000
    run["optimization"]["stopping"]["max_epochs"] = 2
    resolved = resolve_training_run(run)

    validation_epochs: list[int] = []
    validation_step = PolicyValueLearner.validation_step

    def record_validation(self, batch, batch_idx):
        validation_epochs.append(int(self.current_epoch))
        return validation_step(self, batch, batch_idx)

    monkeypatch.setattr(PolicyValueLearner, "validation_step", record_validation)
    external = train_fresh(
        resolved,
        cache,
        tmp_path / "external-checkpoints",
        tmp_path / "external-logs",
        checkpoint_interval=1,
        checkpoint_selection="external",
    )
    assert validation_epochs == []
    assert external.root.name == "checkpoint-000000000002"
    assert not (tmp_path / "external-checkpoints/selected-checkpoint").exists()

    train_fresh(
        resolved,
        cache,
        tmp_path / "validation-checkpoints",
        tmp_path / "validation-logs",
        checkpoint_interval=1,
    )
    assert validation_epochs == [0, 1]
    validation_latest = open_learner_checkpoint(
        tmp_path / "validation-checkpoints/checkpoint-000000000002"
    )
    assert external.manifest["training_identity"] == validation_latest.manifest[
        "training_identity"
    ]
    external_state = torch.load(
        external.root / "checkpoint.ckpt", map_location="cpu", weights_only=False
    )["state_dict"]
    validation_state = torch.load(
        validation_latest.root / "checkpoint.ckpt",
        map_location="cpu",
        weights_only=False,
    )["state_dict"]
    for name, value in external_state.items():
        assert torch.equal(value, validation_state[name])

    external_interval = open_learner_checkpoint(
        tmp_path / "external-checkpoints/checkpoint-000000000001"
    )
    with pytest.raises(ValueError, match="without prior selection state"):
        resume_training(
            resolved,
            external_interval,
            cache,
            tmp_path / "rejected-resume",
            tmp_path / "rejected-resume-logs",
            checkpoint_interval=1,
        )

    resumed = resume_training(
        resolved,
        external_interval,
        cache,
        tmp_path / "external-resume",
        tmp_path / "external-resume-logs",
        checkpoint_interval=1,
        checkpoint_selection="external",
    )
    resumed_state = torch.load(
        resumed.root / "checkpoint.ckpt", map_location="cpu", weights_only=False
    )["state_dict"]
    for name, value in external_state.items():
        assert torch.equal(value, resumed_state[name])

    validation_interval = open_learner_checkpoint(
        tmp_path / "validation-checkpoints/checkpoint-000000000001"
    )
    with pytest.raises(ValueError, match="cannot resume a validation-loss checkpoint"):
        resume_training(
            resolved,
            validation_interval,
            cache,
            tmp_path / "validation-to-external-resume",
            tmp_path / "validation-to-external-resume-logs",
            checkpoint_interval=1,
            checkpoint_selection="external",
        )

    with pytest.raises(ValueError, match="selected_checkpoint_path is incompatible"):
        train_fresh(
            resolved,
            cache,
            tmp_path / "invalid-checkpoints",
            tmp_path / "invalid-logs",
            checkpoint_interval=1,
            selected_checkpoint_path=tmp_path / "invalid-selected",
            checkpoint_selection="external",
        )
    with pytest.raises(ValueError, match="checkpoint_selection must be"):
        train_fresh(
            resolved,
            cache,
            tmp_path / "unknown-checkpoints",
            tmp_path / "unknown-logs",
            checkpoint_interval=1,
            checkpoint_selection="unknown",  # type: ignore[arg-type]
        )


def test_no_validation_external_return_and_cross_mode_resume(tmp_path: Path) -> None:
    published = generate_supervised_source(
        _source_request(group_count=3),
        tmp_path / "source",
        catalog_path=CATALOG,
    )
    source = open_supervised_source(published.root)
    split = _two_way_split(source)
    cache = prepare_training_cache(
        [source.root], split, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"])
    run["preparation"]["split"] = split
    resolved = resolve_training_run(run)

    external = train_fresh(
        resolved,
        cache,
        tmp_path / "external-checkpoints",
        tmp_path / "external-logs",
        checkpoint_interval=1,
        checkpoint_selection="external",
    )
    assert external.root.name == "checkpoint-000000000002"
    assert not (tmp_path / "external-checkpoints/selected-checkpoint").exists()
    external_interval = open_learner_checkpoint(
        tmp_path / "external-checkpoints/checkpoint-000000000001"
    )
    resumed_default = resume_training(
        resolved,
        external_interval,
        cache,
        tmp_path / "default-resume-checkpoints",
        tmp_path / "default-resume-logs",
        checkpoint_interval=1,
    )
    assert resumed_default.root.name == "selected-checkpoint"

    train_fresh(
        resolved,
        cache,
        tmp_path / "default-checkpoints",
        tmp_path / "default-logs",
        checkpoint_interval=1,
    )
    default_interval = open_learner_checkpoint(
        tmp_path / "default-checkpoints/checkpoint-000000000001"
    )
    resumed_external = resume_training(
        resolved,
        default_interval,
        cache,
        tmp_path / "external-resume-checkpoints",
        tmp_path / "external-resume-logs",
        checkpoint_interval=1,
        checkpoint_selection="external",
    )
    assert resumed_external.root.name == "checkpoint-000000000002"
    assert not (tmp_path / "external-resume-checkpoints/selected-checkpoint").exists()


@pytest.mark.parametrize("learning_rate", [1e-3, 1e-30], ids=["updates", "tied-losses"])
def test_fit_selects_the_first_checkpoint_with_the_lowest_validation_loss(
    tmp_path: Path, learning_rate: float
) -> None:
    published = generate_supervised_source(
        _source_request(group_count=3), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    split = three_way_split(source)
    cache = prepare_training_cache(
        [source.root], split, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=None)
    run["preparation"]["split"] = split
    run["optimization"]["batch_size"] = len(cache.rows("train"))
    run["optimization"]["adamw"]["learning_rate"] = learning_rate
    run["optimization"]["stopping"]["max_epochs"] = 3
    root = tmp_path / "checkpoints"
    selected = train_fresh(
        resolve_training_run(run), cache, root, tmp_path / "logs", checkpoint_interval=1
    )
    epochs = [
        open_learner_checkpoint(root / f"checkpoint-{step:012d}")
        for step in (1, 2, 3)
    ]
    losses = [
        evaluation_module.validation_loss(
            epoch, cache, tmp_path / "validation", device_type="cpu", data_workers=0
        )
        for epoch in epochs
    ]
    if learning_rate == 1e-30:
        assert len(set(losses)) == 1
    best = epochs[losses.index(min(losses))]
    assert selected.manifest["progress"] == best.manifest["progress"]
    expected = best.model().state_dict()
    for name, weights in selected.model().state_dict().items():
        torch.testing.assert_close(weights, expected[name], rtol=0, atol=0)


def test_row_metrics_dump_preserves_rng(tmp_path: Path) -> None:
    published = generate_supervised_source(
        _source_request(), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [published.root], SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    checkpoint = train_fresh(
        resolve_training_run(_run(published.manifest["payload_sha256"], max_steps=1)),
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )
    backends = [torch]
    if torch.cuda.is_available():
        backends.append(torch.cuda)
    if torch.backends.mps.is_available():
        backends.append(torch.mps)
    states = [backend.get_rng_state() for backend in backends]
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        # Distinguish the caller's stream from the checkpoint initialization seed.
        torch.manual_seed(98765)
        expected = [backend.get_rng_state() for backend in backends]
        dump_checkpoint_row_metrics(
            checkpoint, cache, tmp_path / "row-metrics", split="train"
        )
        for backend, state in zip(backends, expected):
            assert torch.equal(backend.get_rng_state(), state), backend.__name__
    finally:
        for backend, state in zip(backends, states):
            backend.set_rng_state(state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


_ROW_METRIC_COLUMNS = (
    "wdl_brier",
    "wdl_logloss",
    "policy_kl",
    "policy_cross_entropy",
    "policy_target_entropy",
    "value_mae",
    "policy_accuracy",
    "wdl_accuracy",
    "behavior_agreement",
    "p_loss",
    "p_draw",
    "p_win",
)


def test_evaluation_totals_weight_rows_and_isolate_absent_and_nonfinite_groups() -> None:
    totals = EvaluationTotals(3)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        totals.update(
            {"score": torch.tensor([1.0]), "error": torch.tensor([math.nan])},
            torch.tensor([0]),
            torch.tensor([False]),
        )
        assert not any("/cleanup/" in key for key in totals.means("test"))
        totals.update(
            {"score": torch.tensor([3.0, 5.0, 9.0]), "error": torch.tensor([2.0, 0.0, 4.0])},
            torch.tensor([2, 0, 2]),
            torch.tensor([True, False, True]),
        )
    result = totals.means("test")
    assert {key: value for key, value in result.items() if key.endswith("/score")} == {
        "test/score": 4.5,
        "test/source_0/score": 3.0,
        "test/source_2/score": 6.0,
        "test/main/score": 3.0,
        "test/cleanup/score": 6.0,
    }
    assert not any("/source_1/" in key for key in result)
    assert math.isnan(result["test/error"])
    assert math.isnan(result["test/source_0/error"])
    assert result["test/source_2/error"] == result["test/cleanup/error"] == 3.0


def test_dump_checkpoint_row_metrics_reproduces_evaluate_checkpoint_aggregates(
    tmp_path: Path,
) -> None:
    published = generate_supervised_source(
        _source_request(group_count=4), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    split = _two_way_split(source)
    cache = prepare_training_cache(
        [source.root], split, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=2)
    run["preparation"]["split"] = split
    checkpoint = train_fresh(
        resolve_training_run(run),
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )

    rows = cache.rows("test")
    assert len(rows)
    destination = dump_checkpoint_row_metrics(
        checkpoint, cache, tmp_path / "row-metrics", split="test"
    )
    table = pq.read_table(destination / "row_metrics.parquet")

    assert table.column_names == [
        "start_coordinate",
        "orientation",
        "decision_ordinal",
        "wdl_brier",
        "wdl_logloss",
        "policy_kl",
        "policy_cross_entropy",
        "policy_target_entropy",
        "value_mae",
        "policy_accuracy",
        "wdl_accuracy",
        "behavior_agreement",
        "p_loss",
        "p_draw",
        "p_win",
        "wdl_target",
        "candidate_count",
        "decision_phase",
    ]
    assert table.num_rows == len(rows)
    assert np.array_equal(
        table.column("start_coordinate").to_numpy(),
        cache_column(cache, "start_coordinate")[rows],
    )
    assert np.array_equal(
        table.column("orientation").to_numpy(), cache_column(cache, "orientation")[rows]
    )
    assert np.array_equal(
        table.column("decision_ordinal").to_numpy(),
        cache_column(cache, "decision_ordinal")[rows],
    )
    assert np.array_equal(
        table.column("wdl_target").to_numpy(), cache_column(cache, "wdl_target")[rows]
    )
    offsets = cache_column(cache, "candidate_offsets")
    expected_candidate_count = offsets[rows + 1] - offsets[rows]
    assert np.array_equal(
        table.column("candidate_count").to_numpy(), expected_candidate_count
    )

    p_loss = table.column("p_loss").to_numpy()
    p_draw = table.column("p_draw").to_numpy()
    p_win = table.column("p_win").to_numpy()
    assert np.allclose(p_loss + p_draw + p_win, 1.0, atol=1e-5)

    aggregate = evaluate_checkpoint(
        checkpoint, cache, tmp_path / "aggregate-logs", split="test"
    )
    for name in _ROW_METRIC_COLUMNS:
        mean = float(np.mean(table.column(name).to_numpy(), dtype=np.float64))
        assert mean == pytest.approx(aggregate[f"test/{name}"], abs=1e-4), name
    phases = table.column("decision_phase").to_numpy()
    for phase, code in (("main", 0), ("cleanup", 1)):
        if not np.any(phases == code):
            assert not any(key.startswith(f"test/{phase}/") for key in aggregate)
            continue
        for name in _ROW_METRIC_COLUMNS:
            values = table.column(name).to_numpy()[phases == code]
            assert float(np.mean(values, dtype=np.float64)) == pytest.approx(
                aggregate[f"test/{phase}/{name}"], abs=1e-4
            ), (phase, name)

    manifest = json.loads((destination / "manifest.json").read_bytes())
    payload_sha256 = manifest.pop("payload_sha256")
    assert payload_sha256 == sha256_file(destination / "row_metrics.parquet")
    row_identity_sha256 = manifest.pop("row_identity_sha256")
    assert re.fullmatch(r"[0-9a-f]{64}", row_identity_sha256)
    expected_row_identity = sha256_bytes(
        np.core.records.fromarrays(
            [
                cache_column(cache, "start_coordinate")[rows].astype(np.uint64),
                cache_column(cache, "orientation")[rows].astype(np.uint8),
                cache_column(cache, "decision_ordinal")[rows].astype(np.uint32),
            ],
            dtype=[
                ("start_coordinate", "<u8"),
                ("orientation", "<u1"),
                ("decision_ordinal", "<u4"),
            ],
        ).tobytes()
    )
    assert row_identity_sha256 == expected_row_identity
    assert manifest == {
        "artifact_contract": "sml-checkpoint-row-metrics-v3",
        "checkpoint": {"payload_sha256": checkpoint.manifest["payload_sha256"]},
        "cache_key": cache.cache_key,
        "split": "test",
        "row_count": len(rows),
        "group_count": int(np.unique(cache_column(cache, "start_coordinate")[rows]).size),
        "model_config_sha256": checkpoint.manifest["resolved_run"]["model"][
            "config_sha256"
        ],
        "optimizer_step": checkpoint.manifest["progress"]["optimizer_step"],
    }


def test_dump_checkpoint_row_metrics_reproduces_aggregates_under_mixed_precision(
    tmp_path: Path,
) -> None:
    published = generate_supervised_source(
        _source_request(group_count=4), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    split = _two_way_split(source)
    cache = prepare_training_cache(
        [source.root], split, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=2)
    run["preparation"]["split"] = split
    run["optimization"]["precision"] = "bfloat16-mixed"
    checkpoint = train_fresh(
        resolve_training_run(run),
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )

    destination = dump_checkpoint_row_metrics(
        checkpoint, cache, tmp_path / "row-metrics", split="test"
    )
    table = pq.read_table(destination / "row_metrics.parquet")
    aggregate = evaluate_checkpoint(
        checkpoint, cache, tmp_path / "aggregate-logs", split="test"
    )
    for name in _ROW_METRIC_COLUMNS:
        mean = float(np.mean(table.column(name).to_numpy(), dtype=np.float64))
        assert mean == pytest.approx(aggregate[f"test/{name}"], abs=1e-4), name


def test_dump_checkpoint_row_metrics_row_identity_sha256_stable_across_dumps_and_split_sensitive(
    tmp_path: Path,
) -> None:
    published = generate_supervised_source(
        _source_request(group_count=4), tmp_path / "source", catalog_path=CATALOG
    )
    source = open_supervised_source(published.root)
    split = _two_way_split(source)
    cache = prepare_training_cache(
        [source.root], split, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=2)
    run["preparation"]["split"] = split
    checkpoint = train_fresh(
        resolve_training_run(run),
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )
    assert len(cache.rows("test"))
    assert len(cache.rows("train"))

    first = dump_checkpoint_row_metrics(
        checkpoint, cache, tmp_path / "row-metrics-a", split="test"
    )
    second = dump_checkpoint_row_metrics(
        checkpoint, cache, tmp_path / "row-metrics-b", split="test"
    )
    train_dump = dump_checkpoint_row_metrics(
        checkpoint, cache, tmp_path / "row-metrics-train", split="train"
    )

    first_digest = json.loads((first / "manifest.json").read_bytes())["row_identity_sha256"]
    second_digest = json.loads((second / "manifest.json").read_bytes())["row_identity_sha256"]
    train_digest = json.loads((train_dump / "manifest.json").read_bytes())["row_identity_sha256"]

    assert re.fullmatch(r"[0-9a-f]{64}", first_digest)
    # Same cache, same split -> byte-identical row-identity arrays -> identical digest.
    assert second_digest == first_digest
    # Different split selects a disjoint row set -> the digest must change.
    assert train_digest != first_digest


def test_dump_checkpoint_row_metrics_scores_a_cache_built_from_untrained_sources(
    tmp_path: Path,
) -> None:
    training_source = generate_supervised_source(
        _source_request(group_count=1), tmp_path / "training-source", catalog_path=CATALOG
    )
    training_cache = prepare_training_cache(
        [training_source.root], SPLIT, tmp_path / "training-cache", catalog_path=CATALOG
    )
    run = _run(training_source.manifest["payload_sha256"], max_steps=1)
    checkpoint = train_fresh(
        resolve_training_run(run),
        training_cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )

    external_request = _source_request(group_count=3)
    external_request["execution_root"] = 778899
    external_source = generate_supervised_source(
        external_request, tmp_path / "external-source", catalog_path=CATALOG
    )
    assert (
        external_source.manifest["payload_sha256"]
        != training_source.manifest["payload_sha256"]
    )
    external_split = {
        "contract": "sml-group-split-v2",
        "seed": 4242,
        "train_weight": 0,
        "validation_weight": 0,
        "test_weight": 1,
    }
    external_cache = prepare_training_cache(
        [external_source.root],
        external_split,
        tmp_path / "external-cache",
        catalog_path=CATALOG,
    )

    # evaluate_checkpoint enforces the cache was built from the checkpoint's own
    # sources; the whole point of dump_checkpoint_row_metrics is to score a cache
    # that fails that check.
    with pytest.raises(ValueError, match="prepared cache sources do not match"):
        evaluate_checkpoint(
            checkpoint, external_cache, tmp_path / "rejected-logs", split="test"
        )

    rows = external_cache.rows("test")
    assert len(rows)
    destination = dump_checkpoint_row_metrics(
        checkpoint, external_cache, tmp_path / "external-row-metrics", split="test"
    )
    table = pq.read_table(destination / "row_metrics.parquet")
    assert table.num_rows == len(rows)
    assert np.array_equal(
        table.column("start_coordinate").to_numpy(),
        cache_column(external_cache, "start_coordinate")[rows],
    )
    manifest = json.loads((destination / "manifest.json").read_bytes())
    assert manifest["cache_key"] == external_cache.cache_key
    assert manifest["row_count"] == len(rows)


def test_dump_checkpoint_row_metrics_rejects_a_cache_with_mismatched_contracts(
    tmp_path: Path,
) -> None:
    source = generate_supervised_source(
        _source_request(group_count=1), tmp_path / "source", catalog_path=CATALOG
    )
    cache = prepare_training_cache(
        [source.root], SPLIT, tmp_path / "cache", catalog_path=CATALOG
    )
    run = _run(source.manifest["payload_sha256"], max_steps=1)
    checkpoint = train_fresh(
        resolve_training_run(run),
        cache,
        tmp_path / "checkpoints",
        tmp_path / "logs",
        checkpoint_interval=1,
    )
    corrupted_inputs = {
        **cache.manifest["inputs"],
        "feature_contract": "sml-eat-semantic-v9",
    }
    corrupted_cache = dataclasses.replace(
        cache, manifest={**cache.manifest, "inputs": corrupted_inputs}
    )
    with pytest.raises(ValueError, match="prepared cache contracts do not match"):
        dump_checkpoint_row_metrics(
            checkpoint, corrupted_cache, tmp_path / "row-metrics", split="train"
        )


def test_joint_objective_and_metrics_are_row_weighted() -> None:
    policy_logits = torch.tensor([[2.0, -1e9], [0.0, 1.0]])
    wdl_logits = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    policy_targets = torch.tensor([[1.0, 0.0], [0.25, 0.75]])
    wdl_target = torch.tensor([2, 0])
    masks = torch.tensor([[True, False], [True, True]])
    losses = joint_loss(
        policy_logits, wdl_logits, policy_targets, wdl_target, masks, 0.5
    )
    assert torch.allclose(losses["loss"], losses["loss_rows"].mean())
    assert torch.allclose(losses["policy_loss"], losses["policy_loss_rows"].mean())
    assert torch.allclose(losses["value_loss"], losses["value_loss_rows"].mean())

    metrics = evaluation_metrics(
        policy_logits,
        wdl_logits,
        policy_targets,
        wdl_target,
        masks,
        torch.tensor([0, 1], dtype=torch.uint16),
    )
    expected_entropy = -torch.special.xlogy(policy_targets, policy_targets).sum(-1)
    assert torch.allclose(metrics["policy_target_entropy"], expected_entropy)
    assert torch.allclose(
        metrics["policy_kl"], losses["policy_loss_rows"] - expected_entropy
    )
    wdl_probabilities = torch.softmax(wdl_logits, dim=-1)
    expected_wdl = torch.nn.functional.one_hot(wdl_target, 3).float()
    assert torch.allclose(
        metrics["wdl_brier"], ((wdl_probabilities - expected_wdl) ** 2).sum(-1)
    )
    assert torch.allclose(
        metrics["value_mae"],
        (
            wdl_probabilities[:, 2] - wdl_probabilities[:, 0] - (wdl_target.float() - 1)
        ).abs(),
    )
    assert metrics["wdl_loss_rate"].tolist() == [0.0, 1.0]
    assert metrics["wdl_draw_rate"].tolist() == [0.0, 0.0]
    assert metrics["wdl_win_rate"].tolist() == [1.0, 0.0]
    assert metrics["policy_accuracy"].tolist() == [1.0, 1.0]
    assert metrics["wdl_accuracy"].tolist() == [1.0, 1.0]
    assert metrics["behavior_agreement"].tolist() == [1.0, 1.0]
