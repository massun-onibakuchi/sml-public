"""Masked policy math, the joint policy and terminal-WDL objective, and its metrics."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def expand_policy_targets(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Place packed policy targets on the padded candidate grid the losses use.

    Candidates themselves stay packed: the models score packed rows and return
    padded `[batch, width]` logits, so this is the only expansion the training
    path needs.  `candidate_pad_index` comes from the loader, keeping the hot
    path free of the `nonzero` a boolean-mask scatter would run.
    """
    pad_index = batch["candidate_pad_index"]
    batch_size, width = batch["action_masks"].shape
    packed_targets = batch["policy_targets"]
    if packed_targets.shape != pad_index.shape:
        raise ValueError(
            "packed batch violates the packing contract: "
            "policy_targets and candidate_pad_index must have equal row counts"
        )
    if "candidate_action_tokens" in batch and batch["candidate_action_tokens"].shape[0] != len(pad_index):
        raise ValueError(
            "packed batch violates the packing contract: "
            "candidate_action_tokens and candidate_pad_index must have equal row counts"
        )
    # Indexed assignment, not `index_copy_`: the latter costs 0.58 ms against
    # 0.01 ms here on Metal for the same shapes, and targets need no gradient.
    padded = packed_targets.new_zeros((batch_size * width,))
    padded[pad_index] = packed_targets
    batch["policy_targets"] = padded.view(batch_size, width)
    return batch


def masked_log_softmax(policy_logits: Tensor, action_masks: Tensor) -> Tensor:
    """The legal log-policy: `-inf` on masked candidates, in the logits' precision."""
    return F.log_softmax(policy_logits.masked_fill(~action_masks, float("-inf")), dim=-1)


def masked_entropy(logp: Tensor, action_masks: Tensor) -> Tensor:
    """Per row, the entropy in nats of a `masked_log_softmax` policy over its legal
    candidates."""
    probs = logp.exp().masked_fill(~action_masks, 0.0)
    return -(probs * logp.masked_fill(~action_masks, 0.0)).sum(-1)


def policy_cross_entropy_rows(
    policy_logits: Tensor, masked_targets: Tensor, action_masks: Tensor
) -> Tensor:
    """Per-row masked policy cross entropy. `-1e9`, not `-inf`: the row value must stay
    finite where every candidate is masked."""
    finite_logits = torch.where(action_masks, policy_logits.float(), -1e9)
    return -(masked_targets * F.log_softmax(finite_logits, dim=-1)).sum(dim=-1)


def _wdl_cross_entropy_rows(wdl_logits: Tensor, wdl_target: Tensor) -> Tensor:
    return F.cross_entropy(wdl_logits.float(), wdl_target.long(), reduction="none")


def _row_mean(rows: Tensor, weights: Tensor | None) -> Tensor:
    return rows.mean() if weights is None else (rows * weights).sum() / weights.sum().clamp_min(1e-8)


def joint_loss(
    policy_logits: Tensor,
    wdl_logits: Tensor,
    policy_targets: Tensor,
    wdl_target: Tensor,
    action_masks: Tensor,
    value_loss_weight: float,
    *,
    root_value: Tensor | None = None,
    has_root_value: Tensor | None = None,
    search_value_mix_weight: float | None = None,
    policy_weight: Tensor | None = None,
    value_weight: Tensor | None = None,
) -> dict[str, Tensor]:
    targets = torch.where(action_masks, policy_targets.float(), 0.0)
    policy_rows = policy_cross_entropy_rows(policy_logits, targets, action_masks)
    if wdl_target.ndim == 2:
        # An evidence source has already constructed the whole target distribution
        # (e.g. an ensemble teacher); never apply a second search mix.
        if search_value_mix_weight is not None:
            raise ValueError("a WDL distribution cannot also request searched-value mixing")
        value_rows = -(wdl_target.float() * F.log_softmax(wdl_logits.float(), -1)).sum(-1)
    elif search_value_mix_weight is None:
        value_rows = _wdl_cross_entropy_rows(wdl_logits, wdl_target)
    else:
        if root_value is None or has_root_value is None:
            raise ValueError("searched-value mixing requires root-value tensors")
        terminal = F.one_hot(wdl_target.long(), num_classes=3).float()
        searched = torch.stack(
            (
                (1 - root_value.float()) / 2,
                torch.zeros_like(root_value, dtype=torch.float32),
                (1 + root_value.float()) / 2,
            ),
            dim=-1,
        )
        mixed = (1 - search_value_mix_weight) * terminal + search_value_mix_weight * searched
        targets_wdl = torch.where(has_root_value.bool().unsqueeze(-1), mixed, terminal)
        value_rows = -(
            targets_wdl * F.log_softmax(wdl_logits.float(), dim=-1)
        ).sum(dim=-1)
    policy_mean = _row_mean(policy_rows, policy_weight)
    value_mean = _row_mean(value_rows, value_weight)
    total_rows = policy_rows + value_loss_weight * value_rows
    return {
        "loss": policy_mean + value_loss_weight * value_mean,
        "policy_loss": policy_mean,
        "value_loss": value_mean,
        "loss_rows": total_rows,
        "policy_loss_rows": policy_rows,
        "value_loss_rows": value_rows,
    }


def policy_metrics(
    policy_logits: Tensor,
    policy_targets: Tensor,
    action_masks: Tensor,
    selected_action_index: Tensor,
    *,
    policy_cross_entropy: Tensor | None = None,
) -> dict[str, Tensor]:
    """Un-reduced per-decision-row policy metrics of padded `[rows, width]` logits and
    targets, whichever family scored them. `policy_cross_entropy` accepts the identical
    rows the objective already computed."""
    masked_logits = torch.where(action_masks, policy_logits.float(), -torch.inf)
    targets = torch.where(action_masks, policy_targets.float(), 0.0)
    masked_targets = torch.where(action_masks, targets, -torch.inf)
    if policy_cross_entropy is None:
        policy_cross_entropy = policy_cross_entropy_rows(policy_logits, targets, action_masks)
    policy_target_entropy = -torch.special.xlogy(targets, targets).sum(dim=-1)
    predicted = masked_logits.argmax(dim=-1)
    target_best = masked_targets.argmax(dim=-1)
    selected = selected_action_index.to(dtype=predicted.dtype)
    return {
        "policy_target_entropy": policy_target_entropy,
        "policy_cross_entropy": policy_cross_entropy,
        # A uniform policy's cross entropy, log K: the bar a learned prior must beat.
        "policy_uniform_cross_entropy": torch.log(action_masks.sum(dim=-1).float()),
        "policy_kl": policy_cross_entropy - policy_target_entropy,
        "policy_accuracy": (predicted == target_best).float(),
        "behavior_agreement": (predicted == selected).float(),
    }


def evaluation_metrics(
    policy_logits: Tensor,
    wdl_logits: Tensor,
    policy_targets: Tensor,
    wdl_target: Tensor,
    action_masks: Tensor,
    selected_action_index: Tensor,
    *,
    policy_cross_entropy: Tensor | None = None,
    wdl_logloss: Tensor | None = None,
) -> dict[str, Tensor]:
    """Un-reduced per-decision-row evaluation metrics of a WDL head.

    Rows, not aggregates: the learner reduces per split and per source, and the
    offline checkpoint row dump writes them out one row at a time. Reducing here
    would destroy the row identity the group-level analysis depends on.

    ``policy_cross_entropy``/``wdl_logloss`` accept the identical rows an unmixed
    ``joint_loss`` already computed for the same batch.
    """
    policy = policy_metrics(
        policy_logits, policy_targets, action_masks, selected_action_index,
        policy_cross_entropy=policy_cross_entropy,
    )
    wdl_probabilities = F.softmax(wdl_logits.float(), dim=-1)
    wdl_targets = F.one_hot(wdl_target.long(), num_classes=3).float()
    if wdl_logloss is None:
        wdl_logloss = _wdl_cross_entropy_rows(wdl_logits, wdl_target)
    return {
        "policy_target_entropy": policy["policy_target_entropy"],
        "policy_cross_entropy": policy["policy_cross_entropy"],
        "policy_uniform_cross_entropy": policy["policy_uniform_cross_entropy"],
        "policy_kl": policy["policy_kl"],
        "wdl_brier": ((wdl_probabilities - wdl_targets) ** 2).sum(dim=-1),
        "wdl_logloss": wdl_logloss,
        "value_mae": (
            wdl_probabilities[:, 2]
            - wdl_probabilities[:, 0]
            - (wdl_target.float() - 1.0)
        ).abs(),
        "wdl_loss_rate": (wdl_target == 0).float(),
        "wdl_draw_rate": (wdl_target == 1).float(),
        "wdl_win_rate": (wdl_target == 2).float(),
        "policy_accuracy": policy["policy_accuracy"],
        "wdl_accuracy": (wdl_logits.argmax(dim=-1) == wdl_target).float(),
        "behavior_agreement": policy["behavior_agreement"],
        "p_loss": wdl_probabilities[:, 0],
        "p_draw": wdl_probabilities[:, 1],
        "p_win": wdl_probabilities[:, 2],
    }


__all__ = [
    "evaluation_metrics",
    "expand_policy_targets",
    "joint_loss",
    "masked_entropy",
    "masked_log_softmax",
    "policy_cross_entropy_rows",
    "policy_metrics",
]

