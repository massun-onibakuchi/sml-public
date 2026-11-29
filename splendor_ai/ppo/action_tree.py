"""The action tree's stage laws on the packed `[B, K]` policy grid
(extern/splendor-game/docs/specs/staged-actions.md#action-tree): the family law, each family's intent law and
each intent's parameter law, every one a sum of the one joint law over the leaves. They give
the model's policy law, the stage-wise regularizer Ω of the PPO update with its family
prior, and per-row diagnostics.

`Ω = c_F KL(P_F ‖ m_F) + c_G Σ_f sg[P_F(f)] KL(P(·|f) ‖ m(·|f)) + c_P Σ_g sg[π(g)] KL(r(·|g) ‖ m(·|g))`

with `sg` a stop-gradient and `m` the declared stage reference, read per candidate from the
native `stage_reference` columns. Its value is the chain-rule split of `KL(π ‖ m)`; its
gradient drops the terms through which the joint KL (or the flat entropy) pays a node for
its children's entropy. A CLEANUP decision is one family whose choices are its intents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import Tensor

from splendor_game import ACTION_FAMILIES
from splendor_ai.training.objective import masked_log_softmax

# The families whose masses MAIN diagnostics report, by native code.
MAIN_FAMILIES = ("take", "reserve", "buy")
_FAMILY_COUNT = len(ACTION_FAMILIES)
_STAGES = ("family", "intent", "parameter")


@dataclass(frozen=True)
class TreeGrid:
    """One block's action tree on the packed `[B, K]` grid. Padding belongs to a dump group
    of its own: family code `len(ACTION_FAMILIES)` and intent `K`."""

    family: Tensor  # [B, K] int64 `ActionFamily` codes
    intent: Tensor  # [B, K] int64, dense within its row
    null: Tensor  # [B, K] bool, the take of the empty gain
    log_reference: Tensor  # [B, K, 3] float32 log m of family, intent | family, leaf | intent


def tree_grid(
    columns: Mapping[str, np.ndarray],
    pad_index: np.ndarray,
    gather: np.ndarray,
    shape: tuple[int, int],
    device: torch.device,
) -> TreeGrid:
    """The grid of flat per-candidate tree columns (`tree_family`, `tree_intent`,
    `null_take`, `stage_reference`) for the candidates `gather`, placed at the flat grid
    positions `pad_index` of a `shape` block."""
    batch, width = shape
    family = np.full(batch * width, _FAMILY_COUNT, dtype=np.int64)
    intent = np.full(batch * width, width, dtype=np.int64)
    null = np.zeros(batch * width, dtype=bool)
    reference = np.zeros((batch * width, len(_STAGES)), dtype=np.float32)
    family[pad_index] = columns["tree_family"][gather]
    intent[pad_index] = columns["tree_intent"][gather]
    null[pad_index] = columns["null_take"][gather]
    reference[pad_index] = columns["stage_reference"][gather]
    return TreeGrid(
        family=torch.from_numpy(family.reshape(batch, width)).to(device),
        intent=torch.from_numpy(intent.reshape(batch, width)).to(device),
        null=torch.from_numpy(null.reshape(batch, width)).to(device),
        log_reference=torch.from_numpy(reference.reshape(batch, width, len(_STAGES))).to(device),
    )


def _wide(device: torch.device) -> torch.dtype:
    """The precision of the law's and the prior's bookkeeping: float64, which the native
    `write_law_logits` uses, except where the device has none (MPS)."""
    return torch.float32 if device.type == "mps" else torch.float64


@torch.no_grad()
def label_credit(logits: Tensor, masks: Tensor, tree: TreeGrid) -> Tensor:
    """Per candidate, the staged law's label credit (docs/specs/model-training.md#policy-law):
    its intent's `LSE_p s − max_p s` plus its family's `LSE_g u − max_g u` over the intents'
    best scores `u`, so that the softmax of `logits − credit` is the staged law. Zero on
    padding; in `_wide` precision, as the native `write_law_logits` computes it."""
    batch, width = logits.shape
    scores = torch.where(masks, logits.to(_wide(logits.device)), float("-inf"))
    best = torch.full(
        (batch, width + 1), float("-inf"), dtype=scores.dtype, device=scores.device
    ).scatter_reduce(1, tree.intent, scores, reduce="amax", include_self=True)
    shifted = torch.where(masks, (scores - best.gather(1, tree.intent)).exp(), 0.0)
    intent_credit = torch.zeros_like(best).scatter_add(1, tree.intent, shifted).clamp_min(1.0).log()
    intent_family = _first_member(tree.intent, tree.family, width + 1, _FAMILY_COUNT)
    family_best = torch.full(
        (batch, _FAMILY_COUNT + 1), float("-inf"), dtype=scores.dtype, device=scores.device
    ).scatter_reduce(1, intent_family, best, reduce="amax", include_self=True)
    present = best > float("-inf")
    spread = torch.where(present, (best - family_best.gather(1, intent_family)).exp(), 0.0)
    family_credit = (
        torch.zeros_like(family_best).scatter_add(1, intent_family, spread).clamp_min(1.0).log()
    )
    credit = intent_credit.gather(1, tree.intent) + family_credit.gather(1, tree.family)
    return torch.where(masks, credit, 0.0)


def law_log_policy(logits: Tensor, masks: Tensor, tree: TreeGrid, law: str) -> Tensor:
    """The masked log-policy of the model's `law` over its leaf scores: the leaf softmax, or
    the staged law, whose label credit is a constant of the backward pass (the Jacobian is
    the leaf softmax's, evaluated on the staged law). Law logits round once from the wide
    difference, as the native evaluator's do."""
    if law == "staged":
        credit = label_credit(logits, masks, tree)
        logits = (logits.to(credit.dtype) - credit).to(logits.dtype)
    elif law != "leaf":
        raise ValueError(f"unknown policy law: {law}")
    return masked_log_softmax(logits, masks)


def _main_family_presence(masks: Tensor, tree: TreeGrid) -> tuple[Tensor, Tensor]:
    """Per row, whether each MAIN family (take, reserve, buy) is legal, and whether the row
    is a MAIN decision (its families are MAIN families)."""
    present = torch.zeros(
        (masks.shape[0], _FAMILY_COUNT + 1), dtype=torch.bool, device=masks.device
    ).scatter_(1, torch.where(masks, tree.family, _FAMILY_COUNT), True)[:, :_FAMILY_COUNT]
    codes = [ACTION_FAMILIES.index(name) for name in MAIN_FAMILIES]
    legal = present[:, codes]
    return legal, legal.any(-1) & (present.sum(-1) == legal.sum(-1))


def fit_family_prior(family_mass: np.ndarray, legal: np.ndarray) -> np.ndarray:
    """The family prior ρ over (take, reserve, buy) minimizing `mean_s KL(P_F(·|s) ‖ ρ|L_s)`,
    ρ restricted to and renormalized over each row's legal families: the fixed point
    `ρ(f) ∝ mean P_F(f|s) / mean(1{f ∈ L_s} / Σ_{L_s} ρ)`, from uniform.
    `family_mass` rows sum to one over their legal families. A family legal in no row
    enters no reference and gets 0."""
    mass = np.asarray(family_mass, dtype=np.float64)
    allowed = np.asarray(legal, dtype=np.float64)
    if mass.ndim != 2 or mass.shape != allowed.shape or mass.shape[1] != len(MAIN_FAMILIES):
        raise ValueError("family masses and legal families must be [rows, 3]")
    if not (allowed.sum(1) > 0).all():
        raise ValueError("every row needs a legal family")
    seen = allowed.any(0)
    mean = mass.mean(0)
    if not (mean[seen] > 0).all():
        raise ValueError("a family legal somewhere needs mass for a marginal prior")
    prior = seen / seen.sum()
    for _ in range(10_000):
        updated = np.zeros_like(prior)
        updated[seen] = mean[seen] / (allowed / (allowed @ prior)[:, None]).mean(0)[seen]
        updated /= updated.sum()
        if np.abs(updated - prior).max() < 1e-12:
            return updated
        prior = updated
    raise ValueError("the family prior did not converge")


def main_family_rows(logp: Tensor, masks: Tensor, tree: TreeGrid) -> tuple[Tensor, Tensor, Tensor]:
    """Per row of a block: the MAIN family masses (take, reserve, buy), which of them are
    legal, and whether the row is a MAIN decision."""
    laws = _laws(logp, masks, tree)
    codes = [ACTION_FAMILIES.index(name) for name in MAIN_FAMILIES]
    legal, main = _main_family_presence(masks, tree)
    return laws.family.exp()[:, codes], legal, main


def with_family_prior(tree: TreeGrid, masks: Tensor, prior: np.ndarray) -> TreeGrid:
    """The tree whose MAIN rows' family reference is `prior` (take, reserve, buy) restricted
    to each row's legal families; other rows keep theirs."""
    legal, main = _main_family_presence(masks, tree)
    wide = _wide(masks.device)
    log_prior = torch.zeros(_FAMILY_COUNT + 1, dtype=wide, device=masks.device)
    codes = [ACTION_FAMILIES.index(name) for name in MAIN_FAMILIES]
    weights = torch.as_tensor(prior, dtype=wide, device=masks.device)
    log_prior[codes] = weights.log()
    normalizer = (legal.to(wide) * weights).sum(-1).clamp_min(1e-30).log()
    family_log = (log_prior[tree.family] - normalizer[:, None]).to(tree.log_reference.dtype)
    reference = tree.log_reference.clone()
    reference[..., 0] = torch.where(main[:, None] & masks, family_log, reference[..., 0])
    return replace(tree, log_reference=reference)


def _group_log_mass(logp: Tensor, masks: Tensor, index: Tensor, groups: int) -> Tensor:
    """Per row, `log Σ exp(logp)` over each of `groups` groups (`index` per candidate);
    `-inf` for a group without legal members. The peak only stabilizes the sum, so it
    carries no gradient; a present group's shifted sum is at least one (its peak member),
    so clamping at one only keeps an empty group's gradient finite."""
    peak = torch.full(
        (logp.shape[0], groups), float("-inf"), dtype=logp.dtype, device=logp.device
    ).scatter_reduce(1, index, logp.detach(), reduce="amax", include_self=True)
    shifted = torch.where(masks, logp - peak.gather(1, index), float("-inf"))
    total = torch.zeros_like(peak).scatter_add(1, index, shifted.exp())
    return peak + total.clamp_min(1.0).log()


def _first_member(index: Tensor, values: Tensor, groups: int, fill: float | int) -> Tensor:
    """Per row, each group's value read from its members (every member holds the same)."""
    out = torch.full((index.shape[0], groups), fill, dtype=values.dtype, device=values.device)
    return out.scatter(1, index, values)


@dataclass(frozen=True)
class _Laws:
    """A block's stage laws in log space and the reference of each group."""

    family: Tensor  # [B, F] log P_F; -inf for an absent family
    intent: Tensor  # [B, K] log π(g); -inf for an unused slot
    intent_family: Tensor  # [B, K] family code of each intent slot (F when unused)
    conditional: Tensor  # [B, K] log P(g | f); -inf for an unused slot
    parameter: Tensor  # [B, K] log r(p | g) per candidate; -inf on padding
    reference_family: Tensor  # [B, F] log m_F
    reference_intent: Tensor  # [B, K] log m(g | f)
    present_family: Tensor  # [B, F] bool
    present_intent: Tensor  # [B, K] bool


def _laws(logp: Tensor, masks: Tensor, tree: TreeGrid) -> _Laws:
    batch, width = logp.shape
    families = _FAMILY_COUNT
    family = _group_log_mass(logp, masks, tree.family, families + 1)
    intent = _group_log_mass(logp, masks, tree.intent, width + 1)
    intent_family = _first_member(tree.intent, tree.family, width + 1, families)[:, :width]
    present_family = family[:, :families] > float("-inf")
    present_intent = intent[:, :width] > float("-inf")
    conditional = torch.where(
        present_intent, intent[:, :width] - family.gather(1, intent_family), float("-inf")
    )
    parameter = torch.where(masks, logp - intent.gather(1, tree.intent), float("-inf"))
    reference_family = _first_member(
        tree.family, tree.log_reference[..., 0], families + 1, 0.0
    )[:, :families]
    reference_intent = _first_member(
        tree.intent, tree.log_reference[..., 1], width + 1, 0.0
    )[:, :width]
    return _Laws(
        family=family[:, :families],
        intent=intent[:, :width],
        intent_family=intent_family,
        conditional=conditional,
        parameter=parameter,
        reference_family=reference_family,
        reference_intent=reference_intent,
        present_family=present_family,
        present_intent=present_intent,
    )


def _plogp_terms(log_mass: Tensor, log_reference: Tensor, present: Tensor, weight: Tensor) -> Tensor:
    """Per row, `Σ weight · exp(log_mass) · (log_mass - log_reference)` over present groups.
    An absent group's `-inf` never enters the product, so its gradient stays zero."""
    safe = torch.where(present, log_mass, 0.0)
    term = weight * safe.exp() * (safe - log_reference)
    return torch.where(present, term, 0.0).sum(-1)


def stage_regularizer(
    logp: Tensor, masks: Tensor, tree: TreeGrid, coefficients: Mapping[str, float]
) -> Tensor:
    """Per row, Ω with the stage `coefficients` (`family`, `intent`, `parameter`)."""
    laws = _laws(logp, masks, tree)
    ones = torch.ones_like(laws.family)
    family = _plogp_terms(laws.family, laws.reference_family, laws.present_family, ones)
    # Each intent weighted by its family's detached mass: sg[P_F(f)] P(g | f).
    family_mass = laws.family.exp().detach()
    family_of_intent = torch.cat(
        (family_mass, torch.zeros_like(family_mass[:, :1])), dim=1
    ).gather(1, laws.intent_family)
    intent = _plogp_terms(
        laws.conditional, laws.reference_intent, laws.present_intent, family_of_intent
    )
    intent_mass = laws.intent.exp().detach()
    intent_of_leaf = torch.cat(
        (intent_mass, torch.zeros_like(intent_mass[:, :1])), dim=1
    ).gather(1, tree.intent)
    parameter = _plogp_terms(laws.parameter, tree.log_reference[..., 2], masks, intent_of_leaf)
    return (
        coefficients["family"] * family
        + coefficients["intent"] * intent
        + coefficients["parameter"] * parameter
    )


@torch.no_grad()
def tree_statistics(logp: Tensor, masks: Tensor, tree: TreeGrid) -> dict[str, Tensor]:
    """Per row, in nats: each stage's conditional entropy (`H(F)`, `H(G | F)`, `H(P | G)`,
    summing to `H(π)`) and KL to the reference (summing to `KL(π ‖ m)`); the heaviest
    family's mass, the mass of each family's heaviest intent summed over families, and,
    over intents with several parameters, the mass-weighted heaviest parameter
    conditional (`top_parameter`, NaN without such an intent) with that mass
    (`parameter_mass`); the masses of the MAIN families and of the null move."""
    laws = _laws(logp, masks, tree)
    family_mass = laws.family.exp()
    intent_mass = laws.intent.exp()
    leaf_mass = logp.exp().masked_fill(~masks, 0.0)
    parameter = laws.parameter.exp().masked_fill(~masks, 0.0)

    def entropy(log_mass: Tensor, present: Tensor, weight: Tensor) -> Tensor:
        return -torch.where(present, weight * log_mass, 0.0).sum(-1)

    width = logp.shape[1]
    heaviest_intent = torch.zeros(
        (logp.shape[0], _FAMILY_COUNT + 1), dtype=logp.dtype, device=logp.device
    ).scatter_reduce(1, laws.intent_family, intent_mass, reduce="amax", include_self=True)
    members = torch.zeros(
        (logp.shape[0], width + 1), dtype=logp.dtype, device=logp.device
    ).scatter_add(1, tree.intent, masks.to(logp.dtype))[:, :width]
    top_parameter = torch.zeros(
        (logp.shape[0], width + 1), dtype=logp.dtype, device=logp.device
    ).scatter_reduce(1, tree.intent, parameter, reduce="amax", include_self=True)[:, :width]
    several = intent_mass * (members >= 2)
    parameter_mass = several.sum(-1)
    codes = [ACTION_FAMILIES.index(name) for name in MAIN_FAMILIES]
    return {
        "entropy_family": entropy(laws.family, laws.present_family, family_mass),
        "entropy_intent": entropy(laws.conditional, laws.present_intent, intent_mass),
        "entropy_parameter": entropy(laws.parameter, masks, leaf_mass),
        "reference_kl_family": _plogp_terms(
            laws.family, laws.reference_family, laws.present_family, torch.ones_like(family_mass)
        ),
        "reference_kl_intent": torch.where(
            laws.present_intent,
            intent_mass * (laws.conditional - laws.reference_intent),
            0.0,
        ).sum(-1),
        "reference_kl_parameter": torch.where(
            masks, leaf_mass * (laws.parameter - tree.log_reference[..., 2]), 0.0
        ).sum(-1),
        "top_family": family_mass.max(-1).values,
        "top_intent": heaviest_intent[:, :_FAMILY_COUNT].sum(-1),
        "top_parameter": (several * top_parameter).sum(-1) / parameter_mass,
        "parameter_mass": parameter_mass,
        "family_mass": family_mass[:, codes],
        "null_mass": leaf_mass.masked_fill(~tree.null, 0.0).sum(-1),
    }


__all__ = [
    "MAIN_FAMILIES",
    "TreeGrid",
    "fit_family_prior",
    "label_credit",
    "law_log_policy",
    "main_family_rows",
    "stage_regularizer",
    "tree_grid",
    "tree_statistics",
    "with_family_prior",
]
