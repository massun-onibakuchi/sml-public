"""Explicit evaluation of learner checkpoints."""

from __future__ import annotations

from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger

from splendor_ai.preparation.cache import PreparedCache
from splendor_ai.training.checkpoint import (
    LearnerCheckpoint,
    open_learner_checkpoint,
    validate_cache,
)
from splendor_ai.training.contracts import training_steps
from splendor_ai.training.data import evaluation_loader
from splendor_ai.training.learner import PolicyValueLearner
from splendor_ai.training.runtime import (
    lightning_accelerator,
    lightning_precision,
    validate_execution,
)


def validation_loss(
    checkpoint: LearnerCheckpoint,
    cache: PreparedCache,
    log_root: Path,
    *,
    device_type: str,
    data_workers: int,
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> float:
    resolved = checkpoint.manifest["resolved_run"]
    precision = lightning_precision(resolved, device_type)
    optimization = resolved["optimization"]
    validation = evaluation_loader(
        cache,
        "validation",
        optimization["batch_size"],
        data_workers,
        device_type == "cuda",
    )
    if validation is None:
        raise ValueError("prepared cache has no enabled validation split")
    _, _, total_steps = training_steps(resolved, len(cache.rows("train")))
    with torch.random.fork_rng(device_type="cuda"):
        module = PolicyValueLearner(
            resolved,
            checkpoint.manifest["training_identity"],
            total_steps,
            catalog_path=catalog_path,
        )
        module.model.load_state_dict(checkpoint.model_state(), strict=True)
        trainer = L.Trainer(
            accelerator=lightning_accelerator(device_type),
            devices=1,
            precision=precision,
            logger=TensorBoardLogger(
                str(log_root),
                name=f"{checkpoint.manifest['training_identity']}-terminal-validation",
            ),
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            deterministic=True,
        )
        results = trainer.validate(module, dataloaders=validation, verbose=False)
    if len(results) != 1 or "validation/loss" not in results[0]:
        raise RuntimeError("terminal validation did not produce aggregate joint loss")
    return float(results[0]["validation/loss"])


def evaluate_checkpoint(
    checkpoint: str | Path | LearnerCheckpoint,
    cache: PreparedCache,
    log_root: str | Path,
    *,
    split: str,
    device_type: str = "cpu",
    data_workers: int = 0,
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> dict[str, float]:
    """Explicitly evaluate one learner checkpoint on one split of its own cache."""
    validate_execution(device_type, data_workers)
    selected = (
        checkpoint
        if isinstance(checkpoint, LearnerCheckpoint)
        else open_learner_checkpoint(checkpoint)
    )
    resolved = selected.manifest["resolved_run"]
    precision = lightning_precision(resolved, device_type)
    validate_cache(cache, resolved)
    optimization = resolved["optimization"]
    rows = evaluation_loader(
        cache,
        split,
        optimization["batch_size"],
        data_workers,
        device_type == "cuda",
    )
    if rows is None:
        raise ValueError(f"prepared cache has no enabled {split} split")
    _, _, total_steps = training_steps(resolved, len(cache.rows("train")))
    with torch.random.fork_rng(device_type="cuda"):
        module = PolicyValueLearner(
            resolved,
            selected.manifest["training_identity"],
            total_steps,
            evaluation_split=split,
            catalog_path=catalog_path,
        )
    module.model.load_state_dict(selected.model_state(), strict=True)
    trainer = L.Trainer(
        accelerator=lightning_accelerator(device_type),
        devices=1,
        precision=precision,
        logger=TensorBoardLogger(
            str(Path(log_root).absolute()),
            name=f"{selected.manifest['training_identity']}-{split}",
        ),
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=True,
    )
    results = trainer.test(module, dataloaders=rows, verbose=False)
    if len(results) != 1:
        raise RuntimeError(f"{split} evaluation did not produce one metric result")
    return {name: float(value) for name, value in results[0].items()}


__all__ = ["evaluate_checkpoint", "validation_loss"]
