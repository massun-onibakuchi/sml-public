"""PPO update over a recorded rollout. Learner seats sampled the policy, so the recorded
log-probability is log π_old and the surrogate is plain PPO.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from splendor_ai.eat.model import EatPolicyValueModel
from splendor_ai.eat.layout import WDL_UTILITY
from splendor_ai.ppo.rollout import RolloutBank
from splendor_ai.ppo.action_tree import (
    MAIN_FAMILIES,
    TreeGrid,
    fit_family_prior,
    law_log_policy,
    main_family_rows,
    stage_regularizer,
    tree_grid,
    tree_statistics,
    with_family_prior,
)
from splendor_ai.ppo.game_stages import GAME_STAGES, game_stages
from splendor_ai.training.optimization import clip_gradient_norm, update_average
from splendor_ai.training.objective import masked_entropy
from splendor_ai.ppo.value_targets import lambda_at, lambda_returns


class BehaviorParityError(Exception):
    """The policy misses a recorded behavior log-probability."""

    def __init__(self, gap: float) -> None:
        super().__init__(f"behavior parity gap {gap}")
        self.gap = gap


@dataclass(frozen=True)
class _Block:
    """Minibatch packed once per iteration, held on device."""

    rows: np.ndarray  # block order
    inputs: dict[str, Tensor]
    blind: Tensor  # [B, K] bool
    finishing: Tensor  # [B, K] bool
    chosen: Tensor  # [B, 1] int64
    behavior_logp: Tensor  # [B] float32 log π_old(a|o)
    tree: TreeGrid


@dataclass(frozen=True)
class _Targets:

    start_logp: Tensor  # [B] π_old(a|o)
    start_policy: Tensor  # [B, K] log π_old(·|o), -inf on padding
    advantage: Tensor  # [B] float32
    critic: Tensor  # [B, 3] float32 WDL
    reference_policy: Tensor | None  # [B, K] log π_ref(·|o)


def _row_kl(target_logp: Tensor, logp: Tensor, action_masks: Tensor) -> Tensor:
    difference = (target_logp - logp).masked_fill(~action_masks, 0.0)
    return (target_logp.exp().masked_fill(~action_masks, 0.0) * difference).sum(-1)


def _reference_kl(logp: Tensor, reference_logp: Tensor, action_masks: Tensor) -> Tensor:
    """Per-row KL(π_θ ‖ π_ref): mode-seeking."""
    return _row_kl(logp, reference_logp, action_masks)


def _explained_variance(target: np.ndarray, prediction: np.ndarray) -> float:
    """0 for a constant target."""
    spread = float(np.var(target))
    if spread == 0.0:
        return 0.0
    return 1.0 - float(np.var(target - prediction)) / spread


def _padded(
    flags: np.ndarray, inputs: dict[str, np.ndarray], gather: np.ndarray, device: torch.device
) -> Tensor:
    batch_size, width = inputs["action_masks"].shape
    grid = np.zeros(batch_size * width, dtype=bool)
    grid[inputs["candidate_pad_index"]] = flags[gather]
    return torch.from_numpy(grid.reshape(batch_size, width)).to(device)


def _blocks(
    bank: RolloutBank, order: np.ndarray, size: int, device: torch.device
) -> list[_Block]:
    blocks = []
    for first in range(0, len(order), size):
        rows = order[first : first + size]
        inputs, gather = bank.batch(rows)
        blocks.append(
            _Block(
                rows=rows,
                inputs={
                    name: torch.from_numpy(value).to(device) for name, value in inputs.items()
                },
                blind=_padded(bank.blind, inputs, gather, device),
                finishing=_padded(bank.finishing, inputs, gather, device),
                chosen=torch.as_tensor(bank.chosen[rows])[:, None].to(device, dtype=torch.int64),
                behavior_logp=torch.as_tensor(
                    bank.behavior_logp[rows], dtype=torch.float32
                ).to(device),
                tree=tree_grid(
                    bank.tree, inputs["candidate_pad_index"], gather,
                    inputs["action_masks"].shape, device,
                ),
            )
        )
    return blocks


def _forward(model: EatPolicyValueModel, block: _Block):
    logits, wdl = model.forward_packed(**block.inputs)
    action_masks = block.inputs["action_masks"]
    return law_log_policy(logits, action_masks, block.tree, model.policy_law), wdl, action_masks


@torch.no_grad()
def _reference_pass(model: EatPolicyValueModel, blocks: list[_Block]) -> list[Tensor]:
    model.eval()
    return [_forward(model, block)[0] for block in blocks]


@torch.no_grad()
def _policy_pass(model: EatPolicyValueModel, blocks: list[_Block]) -> dict[str, list[Tensor]]:
    model.eval()
    out: dict[str, list[Tensor]] = {
        "policy": [], "logp": [], "entropy": [], "top1": [], "blind": [], "finishing": [],
        "wdl": [], "tree": [],
    }
    for block in blocks:
        logp, wdl, masks = _forward(model, block)
        probs = logp.exp().masked_fill(~masks, 0.0)
        out["policy"].append(logp)
        out["logp"].append(logp.gather(1, block.chosen).squeeze(1))
        out["entropy"].append(masked_entropy(logp, masks))
        out["top1"].append(probs.max(-1).values)
        out["blind"].append(probs.masked_fill(~block.blind, 0.0).sum(-1))
        out["finishing"].append(probs.masked_fill(~block.finishing, 0.0).sum(-1))
        out["wdl"].append(F.softmax(wdl.float(), dim=-1))
        out["tree"].append(tree_statistics(logp, masks, block.tree))
    return out


def _tree_host(parts: list[dict[str, Tensor]]) -> dict[str, np.ndarray]:
    return {name: _host([part[name] for part in parts]) for name in parts[0]}


def _family_prior(blocks: list[_Block], policies: list[Tensor]) -> np.ndarray:
    masses, legal = [], []
    for block, logp in zip(blocks, policies, strict=True):
        mass, allowed, main = main_family_rows(logp, block.inputs["action_masks"], block.tree)
        masses.append(mass[main])
        legal.append(allowed[main])
    return fit_family_prior(_host(masses), _host(legal))


def _regularizer_term(
    regularizer: Mapping[str, Any] | None, logp: Tensor, masks: Tensor, block: _Block
) -> Tensor:
    if regularizer is None:
        return torch.zeros((), device=logp.device)
    if regularizer["kind"] == "entropy":
        return -regularizer["coefficient"] * masked_entropy(logp, masks).mean()
    return stage_regularizer(logp, masks, block.tree, regularizer["coefficients"]).mean()


def _host(parts: list[Tensor]) -> np.ndarray:
    return torch.cat(parts).cpu().numpy()


def _values(probabilities: np.ndarray) -> np.ndarray:
    return probabilities @ np.asarray(WDL_UTILITY)


def ppo_update(
    model: EatPolicyValueModel,
    optimizer: torch.optim.Optimizer,
    bank: RolloutBank,
    *,
    run: Mapping[str, Any],
    reference: EatPolicyValueModel | None,
    average: EatPolicyValueModel | None,
    rng: np.random.Generator,
    device: torch.device,
    value_only: bool,
) -> dict[str, Any]:
    """One iteration's update of `model` on `bank` under `sml-ppo-run-v8` `run`.

    A pre-update pass gives λ-return labels, π_old and behavior parity (`BehaviorParityError` before
    any step); `reference` (required exactly with a reference KL) gives π_ref. Each minibatch's
    forward is read before its step: a non-finite loss raises `FloatingPointError`; KL(π_old ‖ π_θ)
    above target skips the step and ends the update. `average` follows `model` after each step.
    """
    settings, policy = run["update"], run["policy"]
    regularizer, anchor = policy["regularizer"], policy["reference_kl"]
    if (reference is None) != (anchor is None):
        raise ValueError("a PPO update has a reference exactly when it has a reference KL")
    if (average is None) != (settings["average"] is None):
        raise ValueError("a PPO update has an average exactly when its run averages")
    blocks = _blocks(bank, rng.permutation(len(bank)), settings["minibatch"], device)
    rows = np.concatenate([block.rows for block in blocks])
    start = _policy_pass(model, blocks)
    gap = float(
        (torch.cat([block.behavior_logp for block in blocks]) - torch.cat(start["logp"]))
        .abs()
        .max()
    )
    if gap > run["parity_max_abs_gap"]:
        raise BehaviorParityError(gap)
    reference_policies = _reference_pass(reference, blocks) if reference is not None else None
    prior = None
    if regularizer is not None and regularizer["kind"] == "stage" and (
        regularizer["reference"]["family"] == "marginal"
    ):
        prior = _family_prior(blocks, start["policy"])
        blocks = [
            replace(block, tree=with_family_prior(
                block.tree, block.inputs["action_masks"], prior
            ))
            for block in blocks
        ]

    probabilities = np.empty((len(bank), 3), dtype=np.float64)
    probabilities[rows] = _host(start["wdl"])
    values = _values(probabilities)
    returns = lambda_returns(
        values, bank.reward, lambda_at(run["advantage"]["lambda"], bank.progress),
        bank.game, bank.seat, bank.turn,
    )
    raw_advantages = returns - values
    advantages = raw_advantages
    if run["advantage"]["normalize"]:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    outcome = (np.rint(bank.reward) + 1).astype(np.int64)  # [loss, draw, win] class
    critic = lambda_returns(
        probabilities, np.eye(3)[outcome], lambda_at(run["critic"]["lambda"], bank.progress),
        bank.game, bank.seat, bank.turn,
    )
    sizes = [len(block.rows) for block in blocks]
    block_advantages = torch.as_tensor(advantages[rows], dtype=torch.float32).to(device)
    block_critics = torch.as_tensor(critic[rows], dtype=torch.float32).to(device)
    target_references = reference_policies if reference_policies is not None else [None] * len(blocks)
    targets = [
        _Targets(
            start_logp=start_logp, start_policy=start_policy, advantage=advantage,
            critic=label, reference_policy=reference_policy,
        )
        for start_logp, start_policy, advantage, label, reference_policy in zip(
            start["logp"], start["policy"], block_advantages.split(sizes),
            block_critics.split(sizes), target_references, strict=True,
        )
    ]
    stats: dict[str, Any] = {
        "explained_variance_pre_update": _explained_variance(bank.reward, values),
        "explained_variance_return_pre_update": _explained_variance(returns, values),
        "value_mean": float(values.mean()),
        "parity_max_abs_gap": gap,
        "family_prior": None if prior is None else dict(zip(MAIN_FAMILIES, prior.tolist())),
        "steps": 0,
        "epochs_completed": 0,
        "stopped_by_kl": False,
        "stopping_kl": None,
        "categorical_kl": [],
        "approx_kl": [],
        "clip_fraction": [],
        "entropy": [],
        "regularizer": [],
        "reference_kl": [],
        "policy_loss": [],
        "value_loss": [],
        "value_only": value_only,
    }
    readout = {id(p) for p in model.value_readout_parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(not value_only or id(parameter) in readout)
    trainable = [p for p in model.parameters() if p.requires_grad]
    epochs = settings["value_warmup_epochs"] if value_only else settings["epochs"]
    clip = policy["clip"]
    try:
        for _ in range(epochs):
            model.train()
            for index in rng.permutation(len(blocks)):
                block, target = blocks[index], targets[index]
                logp, wdl, masks = _forward(model, block)
                value_loss = F.cross_entropy(wdl.float(), target.critic)
                if value_only:
                    loss = value_loss
                    scalars = torch.stack((loss.detach(), value_loss.detach()))
                else:
                    chosen_logp = logp.gather(1, block.chosen).squeeze(1)
                    change = torch.exp(chosen_logp - target.start_logp)
                    advantage = target.advantage
                    clipped = torch.clamp(change, 1 - clip, 1 + clip)
                    policy_loss = -torch.min(change * advantage, clipped * advantage).mean()
                    loss = policy_loss + run["critic"]["loss_weight"] * value_loss
                    entropy = masked_entropy(logp, masks).mean()
                    regularization = _regularizer_term(regularizer, logp, masks, block)
                    loss = loss + regularization
                    reference_kl = torch.zeros((), device=loss.device)
                    if anchor is not None:
                        reference_kl = _reference_kl(logp, target.reference_policy, masks).mean()
                        loss = loss + anchor["alpha"] * reference_kl
                    with torch.no_grad():
                        log_ratio = chosen_logp - target.start_logp
                        scalars = torch.stack((
                            loss,
                            value_loss,
                            _row_kl(target.start_policy, logp, masks).mean(),
                            ((log_ratio.exp() - 1) - log_ratio).mean(),
                            ((change - 1).abs() > clip).float().mean(),
                            entropy,
                            regularization,
                            reference_kl,
                            policy_loss,
                        ))
                read = scalars.tolist()
                if not np.isfinite(read[0]):
                    raise FloatingPointError("PPO loss is not finite")
                if not value_only and read[2] > settings["target_kl"]:
                    stats["stopped_by_kl"] = True
                    stats["stopping_kl"] = read[2]
                    break
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip_gradient_norm(trainable, settings["gradient_clip"], optimizer=optimizer)
                optimizer.step()
                if average is not None:
                    update_average(average, model, settings["average"]["decay"])
                stats["steps"] += 1
                stats["value_loss"].append(read[1])
                if value_only:
                    continue
                for name, value in zip(
                    ("categorical_kl", "approx_kl", "clip_fraction", "entropy",
                     "regularizer", "reference_kl", "policy_loss"),
                    read[2:],
                    strict=True,
                ):
                    stats[name].append(value)
            if stats["stopped_by_kl"]:
                break
            stats["epochs_completed"] += 1
    finally:
        for parameter in model.parameters():
            parameter.requires_grad_(True)

    final = _policy_pass(model, blocks)
    log_ratio = _host(final["logp"]) - _host(start["logp"])
    masks = [block.inputs["action_masks"] for block in blocks]
    log_choices = _host([mask.sum(-1).clamp_min(2).float().log() for mask in masks])
    blind_legal = _host([block.blind.any(-1) for block in blocks])
    finish_legal = _host([block.finishing.any(-1) for block in blocks])
    entropy_before, entropy_after = _host(start["entropy"]), _host(final["entropy"])
    top1_after = _host(final["top1"])
    blind_before, blind_after = _host(start["blind"]), _host(final["blind"])
    finishing_before, finishing_after = _host(start["finishing"]), _host(final["finishing"])
    realized_kl = _host([
        _row_kl(old, new, mask)
        for old, new, mask in zip(start["policy"], final["policy"], masks, strict=True)
    ])
    block_returns, block_values = returns[rows], values[rows]
    block_raw = raw_advantages[rows]
    main = bank.phase[rows] == 0
    # Stages read π_old's values, so rows keep their stage.
    stage = game_stages(bank, values)[rows]
    reference_kl_after = None
    if reference_policies is not None:
        reference_kl_after = _host([
            _reference_kl(new, old, mask)
            for new, old, mask in zip(final["policy"], reference_policies, masks, strict=True)
        ])
    tree_before, tree_after = _tree_host(start["tree"]), _tree_host(final["tree"])
    null_legal = _host([block.tree.null.any(-1) for block in blocks])
    several_parameters = np.isfinite(tree_after["top_parameter"])

    def mean(column: np.ndarray, where: np.ndarray) -> float | None:
        return float(column[where].mean()) if where.any() else None

    def tree_summary(mask: np.ndarray) -> dict[str, Any]:
        nulls = mask & null_legal
        parameters = mask & several_parameters
        return {
            **{
                f"entropy_{stage}_{when}": mean(laws[f"entropy_{stage}"], mask)
                for stage in ("family", "intent", "parameter")
                for when, laws in (("before", tree_before), ("after", tree_after))
            },
            **{
                f"reference_kl_{stage}_after": mean(tree_after[f"reference_kl_{stage}"], mask)
                for stage in ("family", "intent", "parameter")
            },
            "top_family_after": mean(tree_after["top_family"], mask),
            "top_intent_after": mean(tree_after["top_intent"], mask),
            "parameter_rows": int(parameters.sum()),
            "top_parameter_after": mean(tree_after["top_parameter"], parameters),
            "family_mass_after": {
                name: mean(tree_after["family_mass"][:, index], mask)
                for index, name in enumerate(MAIN_FAMILIES)
            },
            "null_legal_rows": int(nulls.sum()),
            "null_mass_before": mean(tree_before["null_mass"], nulls),
            "null_mass_after": mean(tree_after["null_mass"], nulls),
        }

    def summary(mask: np.ndarray) -> dict[str, Any]:
        """Null without rows; explained variance also for a constant return (`lost`)."""
        legal = mask & blind_legal
        empty = not mask.any()
        constant = empty or bool(np.ptp(block_returns[mask]) == 0)
        return {
            "rows": int(mask.sum()),
            "entropy_before": mean(entropy_before, mask),
            "entropy_after": mean(entropy_after, mask),
            "entropy_normalized_after": mean(entropy_after / log_choices, mask),
            "top1_after": mean(top1_after, mask),
            "blind_legal_rows": int(legal.sum()),
            "blind_mass_before": mean(blind_before, legal),
            "blind_mass_after": mean(blind_after, legal),
            "realized_kl_categorical": mean(realized_kl, mask),
            "advantage_mean": mean(block_raw, mask),
            "advantage_sd": None if empty else float(block_raw[mask].std()),
            "advantage_abs_mean": mean(np.abs(block_raw), mask),
            "explained_variance_return": None if constant else _explained_variance(
                block_returns[mask], block_values[mask]
            ),
            "reference_kl_after": (
                None if reference_kl_after is None else mean(reference_kl_after, mask)
            ),
            "tree": tree_summary(mask),
        }

    stages = {name: summary(stage == index) for index, name in enumerate(GAME_STAGES)}
    stats |= {
        "realized_kl_chosen": float(np.mean(np.expm1(log_ratio) - log_ratio)),
        "realized_kl_categorical": float(realized_kl.mean()),
        "entropy_main_before": float(entropy_before[main].mean()),
        "entropy_main_after": float(entropy_after[main].mean()),
        "entropy_main_normalized_after": float(
            (entropy_after[main] / log_choices[main]).mean()
        ),
        "top1_main_after": float(top1_after[main].mean()),
        "finish_mass_before": mean(finishing_before, finish_legal),
        "finish_mass_after": mean(finishing_after, finish_legal),
        "reference_kl_main_after": (
            float(reference_kl_after[main].mean()) if reference_kl_after is not None else None
        ),
        "stages": stages,
        "tree_main": tree_summary(main),
        "explained_variance_post_update": _explained_variance(
            bank.reward[rows], _values(_host(final["wdl"]).astype(np.float64))
        ),
    }
    return stats


__all__ = [
    "BehaviorParityError",
    "ppo_update",
]
