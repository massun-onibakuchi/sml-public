"""Lightning learner for the exact joint policy-value contract, over either model family."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.training.engine import SupervisedLearner
from splendor_ai.training.metric_reduction import EvaluationTotals
from splendor_ai.training.network import build_training_network, load_training_network

_STEP_METRIC_INTERVAL = 64
_LOSS_NAMES = ("loss", "policy_loss", "value_loss")


class PolicyValueLearner(SupervisedLearner):
    def __init__(
        self,
        resolved_run: Mapping[str, Any],
        training_identity: str,
        total_steps: int,
        initial_model_state: Mapping[str, Tensor] | None = None,
        initial_optimizer_state: Mapping[str, Any] | None = None,
        execution_device_type: str = "cpu",
        evaluation_split: str = "test",
        catalog_path: str | Path = STANDARD_CATALOG,
    ) -> None:
        model = resolved_run["model"]
        initialization = resolved_run["initialization"]
        torch.manual_seed(
            int(initialization["parameter_seed"])
            if initialization["kind"] == "fresh"
            else int(resolved_run["optimization"]["sample_order_seed"])
        )
        if initialization["kind"] == "fresh":
            if initial_model_state is not None or initial_optimizer_state is not None:
                raise ValueError("fresh initialization cannot accept inherited state")
            network = build_training_network(
                model,
                int(initialization["parameter_seed"]),
                catalog_path=catalog_path,
            )
        else:
            network = (
                load_training_network(model, initial_model_state)
                if initial_model_state is not None
                else build_training_network(model, 0, catalog_path=catalog_path)
            )
        super().__init__(network, resolved_run["objective"], resolved_run["optimization"],
                         total_steps, execution_device_type, initial_optimizer_state)
        self.resolved_run = dict(resolved_run)
        self.training_identity = training_identity
        self.evaluation_split = evaluation_split
        self.progress_epoch = 0
        self.progress_next_batch = 0
        self._optimizer_window_sums: Tensor | None = None
        self._optimizer_window_rows = 0

    def observe_losses(self, losses: Mapping[str, Tensor], batch_size: int) -> None:
        for name in _LOSS_NAMES:
            self.log(
                f"train/{name}_epoch",
                losses[name],
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        step_sums = torch.stack([losses[f"{name}_rows"].detach().sum() for name in _LOSS_NAMES])
        self._optimizer_window_sums = (
            step_sums
            if self._optimizer_window_sums is None
            else self._optimizer_window_sums + step_sums
        )
        self._optimizer_window_rows += batch_size

    def on_before_optimizer_step(self, optimizer: torch.optim.Optimizer) -> None:
        if not self._optimizer_window_rows:
            return
        step = int(self.global_step)
        if step % _STEP_METRIC_INTERVAL == 0 and self._optimizer_window_sums is not None:
            experiment = self.logger.experiment
            means = (self._optimizer_window_sums / self._optimizer_window_rows).tolist()
            for name, mean in zip(_LOSS_NAMES, means, strict=True):
                experiment.add_scalar(f"train/{name}_step", mean, global_step=step)
            experiment.add_scalar(
                "optim/learning_rate",
                optimizer.param_groups[0]["lr"],
                global_step=step,
            )
        self._optimizer_window_sums = None
        self._optimizer_window_rows = 0

    def test_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> None:
        self._evaluation_totals.update(
            self.network.evaluation_rows(batch, self.resolved_run["objective"]),
            batch["source_index"],
            self.network.cleanup_rows(batch),
        )

    def validation_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> None:
        """Aggregate-only: validation only selects a checkpoint; ``test_step`` has full diagnostics."""
        losses = self.network.losses(
            batch, self.resolved_run["objective"], use_search_value=False
        )
        self.log(
            "validation/loss",
            losses["loss"],
            on_step=False,
            on_epoch=True,
            batch_size=batch["wdl_target"].shape[0],
        )

    def on_test_epoch_start(self) -> None:
        self._evaluation_totals = EvaluationTotals(len(self.resolved_run["sources"]))

    def on_test_epoch_end(self) -> None:
        self.log_dict(
            self._evaluation_totals.means(self.evaluation_split),
            on_step=False,
            on_epoch=True,
        )

    def record_progress(self, batch_idx: int) -> None:
        """The next logical batch after `batch_idx`; callbacks that publish before this hook runs call it
        themselves."""
        if self.trainer.is_last_batch:
            self.progress_epoch = int(self.current_epoch) + 1
            self.progress_next_batch = 0
        else:
            self.progress_epoch = int(self.current_epoch)
            self.progress_next_batch = batch_idx + 1

    def on_train_batch_end(
        self, outputs: Any, batch: Mapping[str, Tensor], batch_idx: int
    ) -> None:
        self.record_progress(batch_idx)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["sml"] = {
            "training_identity": self.training_identity,
            "resolved_run": self.resolved_run,
            "progress": {
                "epoch_index": self.progress_epoch,
                "next_batch_index": self.progress_next_batch,
                "optimizer_step": int(self.global_step),
            },
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_states": torch.cuda.get_rng_state_all()
            if self.execution_device_type == "cuda"
            else None,
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        sml = checkpoint.get("sml", {})
        if (
            sml.get("training_identity") != self.training_identity
            or sml.get("resolved_run") != self.resolved_run
        ):
            raise ValueError(
                "resume checkpoint does not match the requested training run"
            )
        progress = sml["progress"]
        self.progress_epoch = int(progress["epoch_index"])
        self.progress_next_batch = int(progress["next_batch_index"])
        torch.set_rng_state(sml["torch_rng_state"].cpu())
        if sml["cuda_rng_states"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(sml["cuda_rng_states"])


__all__ = ["PolicyValueLearner"]
