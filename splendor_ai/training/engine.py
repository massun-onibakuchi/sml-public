"""Single-device execution of supervised policy/value updates, independent of the row source."""
from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import lightning as L
import torch
from torch import Tensor

from splendor_ai.training.network import TrainingNetwork
from splendor_ai.training.optimization import build_adamw, clip_gradient_norm, learning_rate_at_step, update_average
from splendor_ai.training.runtime import lightning_accelerator, lightning_precision


def _inherit_adamw_state(
    optimizer: torch.optim.AdamW, parent: Mapping[str, Any]
) -> None:
    """Load a parent's per-parameter AdamW state under this run's group settings.

    Moments and step counters continue; learning rate, weight decay and the other
    group options stay the child's, which an unmodified ``load_state_dict`` would
    overwrite with the parent's. Parameters the parent never updated stay fresh.
    """
    child = optimizer.state_dict()
    parameters = [p for group in optimizer.param_groups for p in group["params"]]
    parent_groups = parent.get("param_groups")
    parent_state = parent.get("state")
    if (
        not isinstance(parent_groups, list)
        or [len(group["params"]) for group in parent_groups]
        != [len(group["params"]) for group in child["param_groups"]]
        or not isinstance(parent_state, Mapping)
    ):
        raise ValueError("warm-start optimizer state covers different parameters")
    for index, state in parent_state.items():
        if (
            not 0 <= index < len(parameters)
            or set(state) != {"step", "exp_avg", "exp_avg_sq"}
            or state["exp_avg"].shape != parameters[index].shape
            or state["exp_avg_sq"].shape != parameters[index].shape
        ):
            raise ValueError("warm-start optimizer state does not match the model")
    # load_state_dict keeps same-device tensors as-is; clone so updates never write
    # through to the parent checkpoint's loaded state.
    inherited = {
        index: {name: value.clone() for name, value in state.items()}
        for index, state in parent_state.items()
    }
    optimizer.load_state_dict({"state": inherited, "param_groups": child["param_groups"]})


class SupervisedLearner(L.LightningModule):
    """A row source supplies a network batch; a recipe observes losses and publishes results.

    Neither source nor recipe drives backward, accumulation, clipping or optimizer progress.
    The optimizer owns the online model and any auxiliary heads, never the EMA shadow.
    """

    def __init__(self, network: TrainingNetwork, objective: Mapping[str, Any],
                 optimization: Mapping[str, Any], total_steps: int, device: str | torch.device,
                 initial_optimizer_state: Mapping[str, Any] | None = None, *, ema_decay: float = 0.0) -> None:
        super().__init__()
        self.network = network
        self.model = network.module
        self.objective = objective
        self.optimization = optimization
        self.total_steps = total_steps
        self.execution_device = torch.device(device)
        self.execution_device_type = self.execution_device.type
        self.ema_decay = ema_decay
        self.average = copy.deepcopy(self.model).requires_grad_(False) if ema_decay else None
        self.initial_optimizer_state = initial_optimizer_state

    def on_after_batch_transfer(self, batch: dict[str, Tensor], dataloader_idx: int) -> dict[str, Tensor]:
        return self.network.prepare(batch)

    def training_step(self, batch: Mapping[str, Tensor], batch_idx: int) -> Tensor:
        losses = self.network.losses(batch, self.objective, use_search_value=True)
        self.observe_losses(losses, len(batch["wdl_target"]))
        return losses["loss"]

    def observe_losses(self, losses: Mapping[str, Tensor], batch_size: int) -> None:
        raise NotImplementedError

    def configure_optimizers(self):
        config = self.optimization
        adamw = config["adamw"]
        optimizer = build_adamw(
            (p for name, p in self.named_parameters() if not name.startswith("average.")),
            adamw,
            device_type=self.execution_device_type,
            gradient_scaler=config["precision"] == "float16-mixed",
        )
        if self.initial_optimizer_state is not None:
            _inherit_adamw_state(optimizer, self.initial_optimizer_state)
        if config["schedule"] is None:
            return optimizer
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: learning_rate_at_step(step, self.total_steps, 1.0, config["schedule"])
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def optimizer_step(self, epoch: int, batch_idx: int, optimizer: Any, optimizer_closure: Any = None) -> None:
        """Steps, then projects the parameters the network constrains (an NNUE value tail),
        before any callback, checkpoint publication included, reads them."""
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self.network.after_step()
        if self.average is not None:
            update_average(self.average, self.model, self.ema_decay)

    def configure_gradient_clipping(
        self,
        optimizer: torch.optim.Optimizer,
        gradient_clip_val: int | float | None = None,
        gradient_clip_algorithm: str | None = None,
    ) -> None:
        # Fused AdamW advertises AMP unscaling, so Lightning's mixed-precision
        # plugin refuses to clip. bfloat16-mixed uses no gradient scaler, so the
        # gradients are already unscaled and clipping here is exact.
        if gradient_clip_val is None:
            return
        if gradient_clip_algorithm not in (None, "norm"):
            raise ValueError("gradient clipping supports the norm algorithm only")
        scaler = getattr(
            getattr(self._trainer, "precision_plugin", None), "scaler", None
        )
        if scaler is not None and getattr(
            optimizer, "_step_supports_amp_scaling", False
        ):
            raise RuntimeError(
                "a fused optimizer under a gradient scaler would clip scaled gradients"
            )
        clip_gradient_norm(
            [
                parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
            ],
            gradient_clip_val,
            optimizer=optimizer,
        )

    def fit_trainer(self, **options) -> L.Trainer:
        optimization, device = self.optimization, self.execution_device
        clipping = optimization["gradient_clipping"]
        return L.Trainer(
            accelerator=lightning_accelerator(device.type), devices=[device.index] if device.index is not None else 1,
            precision=lightning_precision({"optimization": optimization}, device.type),
            max_steps=self.total_steps, accumulate_grad_batches=optimization["gradient_accumulation"],
            gradient_clip_val=None if clipping is None else clipping["max_norm"],
            gradient_clip_algorithm="norm", enable_checkpointing=False, enable_progress_bar=False,
            enable_model_summary=False, num_sanity_val_steps=0, **options,
        )
