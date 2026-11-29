"""Lightning training of policy-value learner checkpoints."""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger

from splendor_ai.preparation.cache import PreparedCache
from splendor_ai.training.checkpoint import (
    SELECTION_STATE_KEY,
    LearnerCheckpoint,
    WeightsCheckpoint,
    open_learner_checkpoint,
    open_model_checkpoint,
    publish_checkpoint,
    validate_cache,
    validate_warm_start,
)
from splendor_ai.training.contracts import (
    training_identity,
    training_steps,
)
from splendor_ai.training.data import evaluation_loader, training_loader
from splendor_ai.training.evaluation import validation_loss
from splendor_ai.training.learner import PolicyValueLearner
from splendor_ai.training.runtime import (
    runtime_evidence,
    validate_execution,
)


class _IntervalPublisher(L.Callback):
    def __init__(
        self,
        root: Path,
        interval: int,
        total_steps: int,
        resolved_run: Mapping[str, Any],
        identity: str,
        runtime_evidence: Mapping[str, Any],
        defer_epoch_checkpoint: bool,
        last_step: int = 0,
    ) -> None:
        self.root = root
        self.interval = interval
        self.total_steps = total_steps
        self.resolved_run = resolved_run
        self.identity = identity
        self.runtime_evidence = runtime_evidence
        self.defer_epoch_checkpoint = defer_epoch_checkpoint
        self.last_step = last_step
        self.pending_epoch_step: int | None = None

    def _publish(
        self,
        trainer: L.Trainer,
        pl_module: PolicyValueLearner,
        step: int,
    ) -> None:
        publish_checkpoint(
            trainer,
            self.root / f"checkpoint-{step:012d}",
            self.resolved_run,
            self.identity,
            self.runtime_evidence,
            progress={
                "epoch_index": pl_module.progress_epoch,
                "next_batch_index": pl_module.progress_next_batch,
                "optimizer_step": step,
            },
        )
        self.last_step = step

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: PolicyValueLearner,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = trainer.global_step
        if (
            step <= 0
            or step == self.last_step
            or step == self.total_steps
            or step % self.interval != 0
        ):
            return
        if trainer.is_last_batch and self.defer_epoch_checkpoint:
            pl_module.progress_epoch = int(trainer.current_epoch) + 1
            pl_module.progress_next_batch = 0
            self.pending_epoch_step = step
            return
        if trainer.is_last_batch:
            pl_module.progress_epoch = int(trainer.current_epoch) + 1
            pl_module.progress_next_batch = 0
        else:
            pl_module.progress_epoch = int(trainer.current_epoch)
            pl_module.progress_next_batch = batch_idx + 1
        self._publish(trainer, pl_module, step)

    def on_validation_end(
        self,
        trainer: L.Trainer,
        pl_module: PolicyValueLearner,
    ) -> None:
        if self.pending_epoch_step is None:
            return
        self._publish(trainer, pl_module, self.pending_epoch_step)
        self.pending_epoch_step = None


class _SelectionPublisher(L.Callback):
    """Carry the strictly best validation state inside each resume checkpoint."""

    def __init__(self) -> None:
        self.best_loss: float | None = None
        self.best_checkpoint: bytes | None = None
        self.best_progress: Mapping[str, Any] | None = None
        # Every selection metric this run observed, in order. Kept so that a run
        # which selects nothing can say why -- "no finite selectable validation
        # state" is otherwise indistinguishable between "validation never ran"
        # and "every validation loss diverged", and the two have opposite fixes.
        self.observed_losses: list[float] = []

    @property
    def state_key(self) -> str:
        return SELECTION_STATE_KEY

    def state_dict(self) -> dict[str, Any]:
        return {
            "best_loss": self.best_loss,
            "best_checkpoint": self.best_checkpoint,
            "best_progress": self.best_progress,
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        loss = state_dict.get("best_loss")
        checkpoint = state_dict.get("best_checkpoint")
        progress = state_dict.get("best_progress")
        if checkpoint is not None and not isinstance(checkpoint, bytes):
            raise ValueError("validation selection checkpoint state is invalid")
        if progress is not None and not isinstance(progress, Mapping):
            raise ValueError("validation selection progress state is invalid")
        self.best_loss = None if loss is None or checkpoint is None else float(loss)
        self.best_checkpoint = checkpoint
        self.best_progress = progress

    def _save_if_better(
        self,
        trainer: L.Trainer,
        pl_module: PolicyValueLearner,
        loss: float,
    ) -> None:
        self.observed_losses.append(loss)
        if not math.isfinite(loss) or (
            self.best_loss is not None and loss >= self.best_loss
        ):
            return
        previous = (self.best_loss, self.best_checkpoint, self.best_progress)
        self.best_loss = loss
        self.best_checkpoint = None
        self.best_progress = {
            "epoch_index": pl_module.progress_epoch,
            "next_batch_index": pl_module.progress_next_batch,
            "optimizer_step": trainer.global_step,
        }
        temporary_root = Path(tempfile.mkdtemp(prefix="sml-validation-best-"))
        temporary = temporary_root / "checkpoint.ckpt"
        try:
            trainer.save_checkpoint(temporary)
            self.best_checkpoint = temporary.read_bytes()
        except Exception:
            self.best_loss, self.best_checkpoint, self.best_progress = previous
            raise
        finally:
            shutil.rmtree(temporary_root)

    def on_validation_end(
        self,
        trainer: L.Trainer,
        pl_module: PolicyValueLearner,
    ) -> None:
        self._save_if_better(
            trainer,
            pl_module,
            _selection_metric(trainer),
        )

    def select_terminal(self, loss: float, checkpoint: LearnerCheckpoint) -> None:
        self.observed_losses.append(loss)
        if math.isfinite(loss) and (
            self.best_loss is None or loss < self.best_loss
        ):
            self.best_loss = loss
            self.best_checkpoint = (checkpoint.root / "checkpoint.ckpt").read_bytes()
            self.best_progress = checkpoint.manifest["progress"]


def _selection_metric(trainer: L.Trainer) -> float:
    metric = trainer.callback_metrics.get("validation/loss")
    if metric is None or not isinstance(metric, torch.Tensor) or metric.numel() != 1:
        raise RuntimeError("validation did not produce aggregate joint loss")
    return float(metric.detach().cpu())


def _source_mapping_text(resolved_run: Mapping[str, Any]) -> str:
    rows = ["| source | kind | payload SHA-256 |", "| ---: | --- | --- |"]
    rows.extend(
        f'| {index} | {source["kind"]} | `{source["payload_sha256"]}` |'
        for index, source in enumerate(resolved_run["sources"])
    )
    return "\n".join(rows)


# There is deliberately no torch.compile path: compiling this model under bf16 autocast
# on an A100 produced non-finite selection metrics in six of six attempts, while the
# uncompiled run completed selection (2026-08-28 group-scaling experiment receipts).

def _train(
    resolved: Mapping[str, Any],
    cache: PreparedCache,
    checkpoint_root: str | Path,
    log_root: str | Path,
    *,
    checkpoint_interval: int,
    device_type: str = "cpu",
    data_workers: int = 0,
    latest_checkpoint_path: str | Path | None = None,
    selected_checkpoint_path: str | Path | None = None,
    checkpoint_selection: Literal["validation_loss", "external"] = "validation_loss",
    initial_model_state: Mapping[str, torch.Tensor] | None = None,
    initial_optimizer_state: Mapping[str, Any] | None = None,
    resume_checkpoint: LearnerCheckpoint | None = None,
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> LearnerCheckpoint:
    validate_execution(device_type, data_workers)
    if checkpoint_selection not in {"validation_loss", "external"}:
        raise ValueError(
            "checkpoint_selection must be validation_loss or external"
        )
    if checkpoint_selection == "external" and selected_checkpoint_path is not None:
        raise ValueError(
            "selected_checkpoint_path is incompatible with external checkpoint selection"
        )
    if (
        isinstance(checkpoint_interval, bool)
        or not isinstance(checkpoint_interval, int)
        or checkpoint_interval <= 0
    ):
        raise ValueError("checkpoint_interval must be positive")
    validate_cache(cache, resolved)
    identity = training_identity(resolved)
    training_rows = len(cache.rows("train"))
    _, _, total_steps = training_steps(resolved, training_rows)
    evidence = runtime_evidence(device_type, data_workers)
    output_root = Path(checkpoint_root).absolute()
    output_root.mkdir(parents=True, exist_ok=True)

    optimization = resolved["optimization"]
    train = training_loader(
        cache,
        optimization["batch_size"],
        int(optimization["sample_order_seed"]),
        data_workers,
        device_type == "cuda",
    )
    validation_enabled = len(cache.rows("validation")) > 0
    resume_has_selection_state = (
        validation_enabled
        and resume_checkpoint is not None
        and resume_checkpoint._loaded_selection_state
    )
    if (
        checkpoint_selection == "validation_loss"
        and validation_enabled
        and resume_checkpoint is not None
        and not resume_has_selection_state
    ):
        raise ValueError(
            "validation-loss selection cannot resume without prior selection state"
        )
    if (
        checkpoint_selection == "external"
        and validation_enabled
        and resume_has_selection_state
    ):
        raise ValueError(
            "external selection cannot resume a validation-loss checkpoint"
        )
    validation = (
        evaluation_loader(
            cache,
            "validation",
            optimization["batch_size"],
            data_workers,
            device_type == "cuda",
        )
        if checkpoint_selection == "validation_loss"
        else None
    )
    module = PolicyValueLearner(
        resolved,
        identity,
        total_steps,
        initial_model_state=initial_model_state,
        initial_optimizer_state=initial_optimizer_state,
        execution_device_type=device_type,
        catalog_path=catalog_path,
    )
    interval_callback = _IntervalPublisher(
        output_root,
        checkpoint_interval,
        total_steps,
        resolved,
        identity,
        evidence,
        validation is not None,
        0
        if resume_checkpoint is None
        else int(resume_checkpoint.manifest["progress"]["optimizer_step"]),
    )
    selection_callback = (
        None
        if validation is None
        else _SelectionPublisher()
    )
    resume_step = (
        None
        if resume_checkpoint is None
        else int(resume_checkpoint.manifest["progress"]["optimizer_step"])
    )
    logger = TensorBoardLogger(
        str(Path(log_root).absolute()),
        name=identity,
        version="fit",
        purge_step=0 if resume_step is None else resume_step,
    )
    if resume_checkpoint is None:
        logger.experiment.add_text(
            "data/source_mapping", _source_mapping_text(resolved), global_step=0
        )
    trainer = module.fit_trainer(
        max_epochs=optimization["stopping"]["max_epochs"],
        logger=logger,
        callbacks=[
            callback
            for callback in (
                selection_callback,
                interval_callback,
            )
            if callback is not None
        ],
        deterministic=True,
        benchmark=False,
    )
    fit_arguments: dict[str, Any] = {
        "train_dataloaders": train,
        "ckpt_path": None
        if resume_checkpoint is None
        else str(resume_checkpoint.root / "checkpoint.ckpt"),
    }
    if validation is not None:
        fit_arguments["val_dataloaders"] = validation
    trainer.fit(module, **fit_arguments)
    final_step = trainer.global_step
    latest_destination = (
        output_root / f"checkpoint-{final_step:012d}"
        if latest_checkpoint_path is None
        else Path(latest_checkpoint_path).absolute()
    )
    latest = (
        resume_checkpoint
        if resume_checkpoint is not None
        and resume_checkpoint.root == latest_destination
        and int(resume_checkpoint.manifest["progress"]["optimizer_step"])
        == final_step
        else publish_checkpoint(
            trainer, latest_destination, resolved, identity, evidence
        )
    )
    if checkpoint_selection == "external":
        return latest
    selected_destination = (
        output_root / "selected-checkpoint"
        if selected_checkpoint_path is None
        else Path(selected_checkpoint_path).absolute()
    )
    if selection_callback is None:
        selected_source = latest.root / "checkpoint.ckpt"
        selected_progress = latest.manifest["progress"]
    else:
        if module.progress_next_batch != 0:
            selection_callback.select_terminal(
                validation_loss(
                    latest,
                    cache,
                    Path(log_root).absolute(),
                    device_type=device_type,
                    data_workers=data_workers,
                    catalog_path=catalog_path,
                ),
                latest,
            )
        selected_source = selection_callback.best_checkpoint
        selected_progress = selection_callback.best_progress
        if selected_source is None:
            observed = selection_callback.observed_losses
            raise RuntimeError(
                "training produced no finite selectable validation state; "
                f"observed {len(observed)} selection metric(s): {observed}"
            )
    return publish_checkpoint(
        None,
        selected_destination,
        resolved,
        identity,
        evidence,
        source_checkpoint=selected_source,
        progress=selected_progress,
    )


def train_fresh(
    resolved_run: Mapping[str, Any],
    cache: PreparedCache,
    checkpoint_root: str | Path,
    log_root: str | Path,
    *,
    checkpoint_interval: int,
    device_type: str = "cpu",
    data_workers: int = 0,
    latest_checkpoint_path: str | Path | None = None,
    selected_checkpoint_path: str | Path | None = None,
    checkpoint_selection: Literal["validation_loss", "external"] = "validation_loss",
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> LearnerCheckpoint:
    """Fit fresh parameters; an NNUE model's parameter sharing reads the catalog at
    `catalog_path`."""
    if resolved_run["initialization"]["kind"] != "fresh":
        raise ValueError("train_fresh requires fresh initialization")
    return _train(
        resolved_run,
        cache,
        checkpoint_root,
        log_root,
        checkpoint_interval=checkpoint_interval,
        device_type=device_type,
        data_workers=data_workers,
        latest_checkpoint_path=latest_checkpoint_path,
        selected_checkpoint_path=selected_checkpoint_path,
        checkpoint_selection=checkpoint_selection,
        catalog_path=catalog_path,
    )


def train_warm_start(
    resolved_run: Mapping[str, Any],
    checkpoint: str | Path | LearnerCheckpoint | WeightsCheckpoint,
    cache: PreparedCache,
    checkpoint_root: str | Path,
    log_root: str | Path,
    *,
    checkpoint_interval: int,
    device_type: str = "cpu",
    data_workers: int = 0,
    latest_checkpoint_path: str | Path | None = None,
    selected_checkpoint_path: str | Path | None = None,
    checkpoint_selection: Literal["validation_loss", "external"] = "validation_loss",
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> LearnerCheckpoint:
    """Fit from a parent's parameters: a learner checkpoint's trained AdamW state carries
    over, a weights file (a PPO actor) starts fresh moments."""
    parent = (
        open_model_checkpoint(checkpoint)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    validate_warm_start(resolved_run, parent)
    return _train(
        resolved_run,
        cache,
        checkpoint_root,
        log_root,
        checkpoint_interval=checkpoint_interval,
        device_type=device_type,
        data_workers=data_workers,
        latest_checkpoint_path=latest_checkpoint_path,
        selected_checkpoint_path=selected_checkpoint_path,
        checkpoint_selection=checkpoint_selection,
        initial_model_state=parent.model_state(),
        initial_optimizer_state=parent.optimizer_state(),
        catalog_path=catalog_path,
    )


def resume_training(
    resolved_run: Mapping[str, Any],
    checkpoint: str | Path | LearnerCheckpoint,
    cache: PreparedCache,
    checkpoint_root: str | Path,
    log_root: str | Path,
    *,
    checkpoint_interval: int,
    device_type: str = "cpu",
    data_workers: int = 0,
    latest_checkpoint_path: str | Path | None = None,
    selected_checkpoint_path: str | Path | None = None,
    checkpoint_selection: Literal["validation_loss", "external"] = "validation_loss",
    catalog_path: str | Path = "cppsml/data/sml-standard-catalog-v1/catalog.json",
) -> LearnerCheckpoint:
    resume = (
        checkpoint
        if isinstance(checkpoint, LearnerCheckpoint)
        else open_learner_checkpoint(checkpoint)
    )
    if (
        training_identity(resolved_run) != resume.manifest["training_identity"]
        or resolved_run != resume.manifest["resolved_run"]
    ):
        raise ValueError("resume checkpoint does not match the requested training run")
    return _train(
        resolved_run,
        cache,
        checkpoint_root,
        log_root,
        checkpoint_interval=checkpoint_interval,
        device_type=device_type,
        data_workers=data_workers,
        latest_checkpoint_path=latest_checkpoint_path,
        selected_checkpoint_path=selected_checkpoint_path,
        checkpoint_selection=checkpoint_selection,
        resume_checkpoint=resume,
        catalog_path=catalog_path,
    )


__all__ = [
    "resume_training",
    "train_fresh",
    "train_warm_start",
]
