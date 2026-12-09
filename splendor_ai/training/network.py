"""Adapts a model family to the learner: EAT reads terminal WDL; NNUE every seat's win share."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from splendor_ai.eat.model import EatPolicyValueModel, build_eat_model, load_eat_state
from splendor_ai.eat.config import EAT_MODEL_CONTRACT
from splendor_ai.nnue.config import NNUE_MODEL_CONTRACT
from splendor_ai.nnue.model import NnuePolicyValueModel, build_nnue_model, load_nnue_model

from splendor_ai.training.auxiliary import EatAuxiliaryHeads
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


def _packed_inputs(batch: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {name: batch[name] for name in (
        "entity_tokens", "entity_pad_index", "unknown_cards", "pool_card_tokens", "candidate_action_tokens",
        "entity_reference_indices", "candidate_pad_index", "action_masks", "decision_context",
        "eligible_nobles")}


@dataclass(frozen=True)
class EatTrainingNetwork:
    """Refuses a staged-law model; `auxiliary` heads add losses in training only."""

    module: EatPolicyValueModel
    training_forward: Callable | None = None
    auxiliary: EatAuxiliaryHeads | None = None
    world_forward: Callable | None = None

    def __post_init__(self) -> None:
        if self.module.policy_law != "leaf":
            raise ValueError("the supervised objective trains leaf-law models only")

    def prepare(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        return expand_policy_targets(batch)

    def outputs(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        if self.module.training and self.training_forward is not None:
            outputs = self.training_forward(**_packed_inputs(batch))
            return outputs if self.auxiliary is None else outputs[:2]
        return self.module.forward_packed(**_packed_inputs(batch))

    def rows(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, ...]:
        """Policy, WDL, state grid, row mask, candidate rows, policy scorer hidden layer."""
        if self.module.training and self.training_forward is not None and self.auxiliary is not None:
            return self.training_forward(**_packed_inputs(batch))
        return self.module.forward_packed(**_packed_inputs(batch), rows=True)

    def world_value(self, inputs: Mapping[str, Tensor]) -> Tensor:
        if self.world_forward is not None:
            return self.world_forward(**inputs)
        if "candidate_action_tokens" not in inputs:
            return self.module.value_packed(**inputs)
        return self.module.forward_packed(**inputs)[1]

    def losses(
        self,
        batch: Mapping[str, Tensor],
        objective: Mapping[str, Any],
        *,
        use_search_value: bool,
        outputs: tuple[Tensor, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        auxiliary = self.auxiliary
        if (outputs is not None or not self.module.training or auxiliary is None
                or any(target not in batch for target in auxiliary.targets)):
            auxiliary = None
        if auxiliary is not None:
            policy_logits, wdl_logits, state, state_masks, candidate_rows, scorer_hidden = self.rows(batch)
        else:
            policy_logits, wdl_logits = self.outputs(batch) if outputs is None else outputs
        weight = _search_value_mix(objective, use_search_value)
        losses = joint_loss(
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
        if auxiliary is not None:
            heads = auxiliary.losses(state, state_masks, candidate_rows, scorer_hidden, batch, self.world_value)
            losses["loss"] = losses["loss"] + sum(auxiliary.weight(k) * v for k, v in heads.items())
            losses.update({f"aux_{k}_loss": v for k, v in heads.items()})
        return losses

    def evaluation_rows(
        self, batch: Mapping[str, Tensor], objective: Mapping[str, Any]
    ) -> dict[str, Tensor]:
        """Search values never enter."""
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
        """No projection."""


@dataclass(frozen=True)
class _NnueTrainingNetwork:
    """Value loss: cross-entropy of seats' win shares (win + half draw); no device reads per step."""

    module: NnuePolicyValueModel

    def prepare(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        decisions = len(batch["action_masks"])
        seats, remainder = divmod(batch["value_offsets"].shape[0], decisions)
        if remainder != 0 or (batch["wdl_target"].ndim == 1 and seats != 2):
            raise ValueError("terminal WDL targets describe two-seat decisions")
        return expand_policy_targets(batch)

    def outputs(self, batch: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Padded logits `[B, K]`, seat scores `[B, seats]`, actor first."""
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
        target = batch["wdl_target"]
        if target.ndim == 2:
            return target.float()
        wdl = target.long()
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
        """Search values never enter."""
        policy_logits, scores = self.outputs(batch)
        losses = self.losses(batch, objective, use_search_value=False,
                             outputs=(policy_logits, scores))
        shares = F.softmax(scores.float(), -1)
        targets = self._share_targets(batch, None)
        share, target = shares[:, 0], targets[:, 0]
        wdl = batch["wdl_target"].long()
        return {
            "loss": losses["loss_rows"], "policy_loss": losses["policy_loss_rows"],
            "value_loss": losses["value_loss_rows"],
            **policy_metrics(policy_logits, batch["policy_targets"], batch["action_masks"],
                             batch["selected_action_index"],
                             policy_cross_entropy=losses["policy_loss_rows"]),
            "share_logloss": losses["value_loss_rows"],
            "share_brier": (shares - targets).square().sum(-1),
            "share_mae": (share - target).abs(),
            "share": share,
            "wdl_loss_rate": (wdl == 0).float(),
            "wdl_draw_rate": (wdl == 1).float(),
            "wdl_win_rate": (wdl == 2).float(),
        }

    def cleanup_rows(self, batch: Mapping[str, Tensor]) -> Tensor:
        return batch["decision_phase"] == 1

    def after_step(self) -> None:
        """Keeps the value tail in the int8 export range."""
        self.module.value.clip_tail_()


TrainingNetwork = EatTrainingNetwork | _NnueTrainingNetwork


def build_training_network(
    model: Mapping[str, Any], parameter_seed: int, *, catalog_path: str | Path
) -> TrainingNetwork:
    """NNUE folds read the catalog's native row tables."""
    if model["contract"] == EAT_MODEL_CONTRACT:
        return EatTrainingNetwork(build_eat_model(model["resolved_config"], parameter_seed))
    if model["contract"] == NNUE_MODEL_CONTRACT:
        return _NnueTrainingNetwork(build_nnue_model(
            model["resolved_config"], parameter_seed, catalog_path=catalog_path))
    raise ValueError("unsupported training model contract")


def load_training_network(
    model: Mapping[str, Any], state: Mapping[str, Tensor]
) -> TrainingNetwork:
    """Instantiate directly from `state` without random parameter initialization or catalog load."""
    if model["contract"] == EAT_MODEL_CONTRACT:
        return EatTrainingNetwork(load_eat_state(model["resolved_config"], state))
    if model["contract"] == NNUE_MODEL_CONTRACT:
        return _NnueTrainingNetwork(load_nnue_model(model["resolved_config"], state))
    raise ValueError("unsupported training model contract")
