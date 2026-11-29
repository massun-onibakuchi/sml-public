"""Shared model construction and objective execution for training drivers.

A training network adapts one model family to the learner: it finishes a cache batch on the
device (`prepare`), scores it, and returns the joint objective's rows and the evaluation
metrics of its value head. EAT reads terminal WDL; NNUE reads every seat's win share.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from splendor_ai.eat.model import EatPolicyValueModel, build_eat_model
from splendor_ai.eat.config import EAT_MODEL_CONTRACT
from splendor_ai.nnue.config import NNUE_MODEL_CONTRACT
from splendor_ai.nnue.model import NnuePolicyValueModel, build_nnue_model

from splendor_ai.training.objective import (
    evaluation_metrics,
    expand_policy_targets,
    joint_loss,
    policy_cross_entropy_rows,
    policy_metrics,
)


def _search_value_mix(objective: Mapping[str, Any], use_search_value: bool) -> float | None:
    mix = objective["search_value_mix"]
    return mix["weight"] if use_search_value and mix is not None else None


@dataclass(frozen=True)
class EatTrainingNetwork:
    """An EAT model under the supervised objective, whose leaf cross-entropy and metrics
    read the leaf law: a staged-law model is refused rather than fitted to the wrong law."""

    module: EatPolicyValueModel
    training_forward: Callable | None = None

    def __post_init__(self) -> None:
        if self.module.policy_law != "leaf":
            raise ValueError("the supervised objective trains leaf-law models only")

    def prepare(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return expand_policy_targets(batch)

    def outputs(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        forward = self.module.forward_packed
        if self.module.training and self.training_forward is not None:
            forward = self.training_forward
        return forward(
            entity_tokens=batch["entity_tokens"],
            entity_pad_index=batch["entity_pad_index"],
            unknown_cards=batch["unknown_cards"],
            pool_card_tokens=batch["pool_card_tokens"],
            candidate_action_tokens=batch["candidate_action_tokens"],
            entity_reference_indices=batch["entity_reference_indices"],
            candidate_pad_index=batch["candidate_pad_index"],
            action_masks=batch["action_masks"],
            decision_context=batch["decision_context"],
            eligible_nobles=batch["eligible_nobles"],
        )

    def losses(
        self,
        batch: Mapping[str, Tensor],
        objective: Mapping[str, Any],
        *,
        use_search_value: bool,
        outputs: tuple[Tensor, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        policy_logits, wdl_logits = self.outputs(batch) if outputs is None else outputs
        weight = _search_value_mix(objective, use_search_value)
        return joint_loss(
            policy_logits,
            wdl_logits,
            batch["policy_targets"],
            batch["wdl_target"],
            batch["action_masks"],
            objective["value_loss_weight"],
            root_value=batch["root_value"] if weight is not None else None,
            has_root_value=batch["has_root_value"] if weight is not None else None,
            search_value_mix_weight=weight,
            policy_weight=batch.get("policy_weight"), value_weight=batch.get("value_weight"),
        )

    def evaluation_rows(
        self, batch: Mapping[str, Tensor], objective: Mapping[str, Any]
    ) -> dict[str, Tensor]:
        """Per-row objective and metrics of a test split; search values never enter."""
        policy_logits, wdl_logits = self.outputs(batch)
        losses = self.losses(
            batch, objective, use_search_value=False, outputs=(policy_logits, wdl_logits))
        metrics = evaluation_metrics(
            policy_logits,
            wdl_logits,
            batch["policy_targets"],
            batch["wdl_target"],
            batch["action_masks"],
            batch["selected_action_index"],
            policy_cross_entropy=losses["policy_loss_rows"],
            wdl_logloss=losses["value_loss_rows"],
        )
        return {"loss": losses["loss_rows"], "policy_loss": losses["policy_loss_rows"],
                "value_loss": losses["value_loss_rows"], **metrics}

    def cleanup_rows(self, batch: Mapping[str, Tensor]) -> Tensor:
        return batch["decision_context"][:, 1] > 0.5

    def after_step(self) -> None:
        """Nothing constrains EAT parameters between steps."""


@dataclass(frozen=True)
class NnueTrainingNetwork:
    """An NNUE model under the supervised objective: its policy's leaf cross-entropy over
    the legal choices, and its value's cross-entropy between target and predicted win
    shares of the two seats, the actor's target its terminal win plus half a draw. The
    cache indexes every batch on the host (`NnueFeatures.batch`), so a step reads no
    device value back."""

    module: NnuePolicyValueModel

    def prepare(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """Places the packed policy targets on the padded grid the losses use."""
        if batch["value_offsets"].shape[0] != 2 * len(batch["action_masks"]):
            raise ValueError("terminal WDL targets describe two-seat decisions")
        return expand_policy_targets(batch)

    def outputs(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Padded policy logits `[B, K]` and seat scores `[B, seats]`, actor first."""
        decisions, width = batch["action_masks"].shape
        offsets = batch["value_offsets"]
        scores = self.module.value(batch["value_rows"], offsets, decisions, len(offsets) // decisions)
        logits = self.module.policy(
            batch["policy_rows"], batch["policy_offsets"], batch["entry_rows"],
            batch["entry_signs"], batch["entry_choices"], batch["choice_decisions"])
        padded = logits.new_full((decisions * width,), -1.0e9).index_put(
            (batch["candidate_pad_index"],), logits)
        return padded.view(decisions, width), scores

    @staticmethod
    def _share_targets(batch: Mapping[str, Tensor], weight: float | None) -> Tensor:
        wdl = batch["wdl_target"].long()
        actor = (wdl == 2).float() + 0.5 * (wdl == 1).float()
        if weight is not None:
            searched = (1.0 + batch["root_value"].float()) / 2.0
            mixed = (1.0 - weight) * actor + weight * searched
            actor = torch.where(batch["has_root_value"].bool(), mixed, actor)
        return torch.stack((actor, 1.0 - actor), -1)

    def losses(
        self,
        batch: Mapping[str, Tensor],
        objective: Mapping[str, Any],
        *,
        use_search_value: bool,
        outputs: tuple[Tensor, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        policy_logits, scores = self.outputs(batch) if outputs is None else outputs
        masks = batch["action_masks"]
        targets = torch.where(masks, batch["policy_targets"].float(), 0.0)
        policy_rows = policy_cross_entropy_rows(policy_logits, targets, masks)
        shares = self._share_targets(batch, _search_value_mix(objective, use_search_value))
        value_rows = -(shares * F.log_softmax(scores.float(), -1)).sum(-1)
        total_rows = policy_rows + objective["value_loss_weight"] * value_rows
        return {
            "loss": total_rows.mean(),
            "policy_loss": policy_rows.mean(),
            "value_loss": value_rows.mean(),
            "loss_rows": total_rows,
            "policy_loss_rows": policy_rows,
            "value_loss_rows": value_rows,
        }

    def evaluation_rows(
        self, batch: Mapping[str, Tensor], objective: Mapping[str, Any]
    ) -> dict[str, Tensor]:
        """Per-row objective, policy metrics, and the actor's predicted against terminal
        win share; search values never enter."""
        policy_logits, scores = self.outputs(batch)
        losses = self.losses(batch, objective, use_search_value=False,
                             outputs=(policy_logits, scores))
        share = F.softmax(scores.float(), -1)[:, 0]
        target = self._share_targets(batch, None)[:, 0]
        wdl = batch["wdl_target"].long()
        return {
            "loss": losses["loss_rows"], "policy_loss": losses["policy_loss_rows"],
            "value_loss": losses["value_loss_rows"],
            **policy_metrics(policy_logits, batch["policy_targets"], batch["action_masks"],
                             batch["selected_action_index"],
                             policy_cross_entropy=losses["policy_loss_rows"]),
            "share_logloss": losses["value_loss_rows"],
            "share_brier": 2.0 * (share - target) ** 2,
            "share_mae": (share - target).abs(),
            "share": share,
            "wdl_loss_rate": (wdl == 0).float(),
            "wdl_draw_rate": (wdl == 1).float(),
            "wdl_win_rate": (wdl == 2).float(),
        }

    def cleanup_rows(self, batch: Mapping[str, Tensor]) -> Tensor:
        return batch["decision_phase"] == 1

    def after_step(self) -> None:
        """Keeps the value tail inside the int8 range its export rounds to."""
        self.module.value.clip_tail_()


TrainingNetwork = EatTrainingNetwork | NnueTrainingNetwork


def training_network(module: torch.nn.Module) -> TrainingNetwork:
    """The training network of a built model of either family."""
    if isinstance(module, NnuePolicyValueModel):
        return NnueTrainingNetwork(module)
    return EatTrainingNetwork(module)


def build_training_network(
    model: Mapping[str, Any], parameter_seed: int, *, catalog_path: str | Path
) -> TrainingNetwork:
    """A fresh network of a resolved training model; an NNUE model's folds read the native
    row tables of the catalog at `catalog_path`."""
    if model["contract"] == EAT_MODEL_CONTRACT:
        return EatTrainingNetwork(build_eat_model(model["resolved_config"], parameter_seed))
    if model["contract"] == NNUE_MODEL_CONTRACT:
        return NnueTrainingNetwork(build_nnue_model(
            model["resolved_config"], parameter_seed, catalog_path=catalog_path))
    raise ValueError("unsupported training model contract")
