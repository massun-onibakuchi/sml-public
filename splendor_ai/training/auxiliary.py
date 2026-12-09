"""Training-only auxiliary heads of an EAT window fit (docs/specs/eat-generations.md#window-fit).

Never checkpointed or exported; a masked target adds nothing. `world` scores WDL on the revealed
view against the outcome, summed over the batch and not `scale`d. `policy_fast` is a second output
projection of the policy scorer's hidden layer for the rows whose main policy weight is zero (a
playout-capped lineage's fast turns): its loss is the mean cross-entropy of those rows against their
own policy targets, added at its weight like every head, so the main policy loss keeps its weight
whatever share of a window is fast. It is not `scale`d either. While `detached`, the heads read the
trunk without gradient: fresh heads on a fitted trunk learn first (a continued fit's warm-up).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from splendor_ai.eat.layout import MARKET_ROW_BASE, PLAYER_COUNT, PLAYER_ROW_BASE, RESERVE_ROW_BASE, RESERVE_SLOTS_PER_PLAYER
from splendor_ai.training.objective import policy_cross_entropy_rows
from splendor_ai.training.world import world_batch

FAMILIES = 5
TOKEN_KINDS = 6
MARKET_ROWS = 12
FATE_ROWS = RESERVE_ROW_BASE + RESERVE_SLOTS_PER_PLAYER * PLAYER_COUNT - MARKET_ROW_BASE
NEAR_PLIES = 8
# Per-decision target files, batched as `aux_<file>`.
HEADS = {
    "opp_next": ("played", "opp_family", "opp_tokens", "opp_market"),
    "opp_soft": ("played", "opp_family", "opp_tokens", "opp_market", "opp_family_mass", "opp_market_mass"),
    "fate": ("fate",),
    "fate_near": ("fate", "fate_plies"),
    "progress": ("seat_future", "plies_left"),
    "future_value": ("future_value",),
    "world": ("concealed", "outcome"),
    "world_td": ("concealed", "td_value"),
    "policy_fast": (),
}
_UNSCALED = ("world", "world_td", "policy_fast")
FUTURE_VALUE_WIDTH = 2  # same-seat future searched win shares at horizons (4, 8)
_KEY = 64
_OPP_WEIGHTS = {"family": 0.5, "tokens": 0.25, "market": 0.25}
_MARKET_POSITIVE_WEIGHT = 4.0
_SOFT_SHARE = 0.5
_NO_PLY = 255
_PROGRESS_SCALE = (15.0, 2.0, 40.0)  # prestige, a colour's bonuses, plies left
_SEAT_FUTURE_WIDTH = 6  # a seat's prestige and five bonus colours


class _Ownership(nn.Module):

    def __init__(self, width: int) -> None:
        super().__init__()
        self.row_norm = nn.LayerNorm(width)
        self.row_query = nn.Linear(width, _KEY)
        self.seat_norm = nn.LayerNorm(width)
        self.seat_key = nn.Linear(width, _KEY)
        self.none_key = nn.Parameter(torch.empty(_KEY))
        nn.init.normal_(self.none_key, std=_KEY**-0.5)

    def forward(self, state: Tensor, owner: Tensor) -> Tensor:
        rows = self.row_query(self.row_norm(state[:, MARKET_ROW_BASE:MARKET_ROW_BASE + FATE_ROWS])).float()
        seats = self.seat_key(self.seat_norm(state[:, PLAYER_ROW_BASE:PLAYER_ROW_BASE + PLAYER_COUNT])).float()
        keys = torch.cat((self.none_key.float().expand(seats.shape[0], 1, -1), seats), dim=1)
        logits = torch.matmul(rows, keys.transpose(1, 2)) * _KEY**-0.5
        valid = owner >= 0
        loss = F.cross_entropy(logits.reshape(-1, PLAYER_COUNT + 1), owner.clamp_min(0).reshape(-1), reduction="none")
        return (loss * valid.reshape(-1).to(loss.dtype)).sum() / valid.sum().clamp_min(1)


class EatAuxiliaryHeads(nn.Module):

    def __init__(self, width: int, weights: Mapping[str, float], *, state_only_world: bool = False) -> None:
        super().__init__()
        if not weights or set(weights) - set(HEADS) or any(not w > 0 for w in weights.values()):
            raise ValueError(f"auxiliary weights name heads among {tuple(HEADS)} with positive weights")
        if {"opp_next", "opp_soft"} <= set(weights):
            raise ValueError("opp_next and opp_soft are one head under two targets")
        if {"world", "world_td"} <= set(weights):
            raise ValueError("world and world_td supervise the same revealed-world readout under two targets")
        self.weights = dict(weights)
        self.scale = 1.0
        self.detached = False
        self.state_only_world = state_only_world
        self.targets = tuple(dict.fromkeys(f"aux_{file}" for head in weights for file in HEADS[head]))
        if "opp_next" in weights or "opp_soft" in weights:
            self.opp_norm = nn.LayerNorm(2 * width)
            self.opp_context = nn.Linear(2 * width, width)
            self.opp_family = nn.Linear(width, FAMILIES)
            self.opp_tokens = nn.Linear(width, TOKEN_KINDS)
            self.market_norm = nn.LayerNorm(width)
            self.market_key = nn.Linear(width, _KEY)
            self.market_query = nn.Linear(width, _KEY)
        if "fate" in weights:
            self.fate = _Ownership(width)
        if "fate_near" in weights:
            self.fate_near = _Ownership(width)
        if "progress" in weights:
            self.progress_norm = nn.LayerNorm(width)
            self.progress = nn.Linear(width, _SEAT_FUTURE_WIDTH + 1)
        if "future_value" in weights:
            self.future_value_norm = nn.LayerNorm(2 * width)
            self.future_value = nn.Linear(2 * width, FUTURE_VALUE_WIDTH)
        if "policy_fast" in weights:
            self.policy_fast = nn.Linear(width, 1)

    def weight(self, head: str) -> float:
        return self.weights[head] * (1.0 if head in _UNSCALED else self.scale)

    def losses(self, state: Tensor, state_masks: Tensor, candidate_rows: Tensor, scorer_hidden: Tensor,
               batch: Mapping[str, Tensor], value: Callable[[Mapping[str, Tensor]], Tensor]) -> dict[str, Tensor]:
        """Unweighted; `state` is `[batch, rows, width]`, `scorer_hidden` one row per packed candidate."""
        if self.detached:
            state, candidate_rows, scorer_hidden = state.detach(), candidate_rows.detach(), scorer_hidden.detach()
        losses = {}
        for head in ("opp_next", "opp_soft"):
            if head in self.weights:
                losses[head] = self._opp_next(state, state_masks, candidate_rows, batch, head == "opp_soft")
        if "fate" in self.weights:
            losses["fate"] = self.fate(state, batch["aux_fate"].long())
        if "fate_near" in self.weights:
            owner = batch["aux_fate"].long()
            near = batch["aux_fate_plies"].long() <= NEAR_PLIES
            losses["fate_near"] = self.fate_near(state, torch.where((owner > 0) & ~near, 0, owner))
        if "progress" in self.weights:
            losses["progress"] = self._progress(state, batch)
        if "future_value" in self.weights:
            losses["future_value"] = self._future_value(state, batch)
        if "world" in self.weights:
            losses["world"] = self._world(state, batch, value)
        if "world_td" in self.weights:
            losses["world_td"] = self._world_td(state, batch, value)
        if "policy_fast" in self.weights:
            losses["policy_fast"] = self._policy_fast(scorer_hidden, batch)
        return losses

    def _opp_next(self, state, state_masks, candidate_rows, batch, soft: bool) -> Tensor:
        masks = batch["action_masks"]
        counts = masks.sum(dim=1)
        played = candidate_rows.index_select(0, counts.cumsum(0) - counts + batch["aux_played"].long())
        context = F.gelu(self.opp_context(self.opp_norm(
            torch.cat((state[:, PLAYER_ROW_BASE + 1], played), dim=-1))))
        family = batch["aux_opp_family"].long()
        valid = family >= 0
        weight = valid.to(context.dtype)
        rows = valid.sum().clamp_min(1)
        market = state[:, MARKET_ROW_BASE:MARKET_ROW_BASE + MARKET_ROWS]
        scores = torch.einsum("brk,bk->br", self.market_key(self.market_norm(market)).float(),
                              self.market_query(context).float()) * _KEY**-0.5
        bits = torch.arange(MARKET_ROWS, device=scores.device)
        families = F.one_hot(family.clamp_min(0), FAMILIES).float()
        targets = ((batch["aux_opp_market"].long().unsqueeze(1) >> bits) & 1).to(scores.dtype)
        if soft:
            mass = torch.nan_to_num(batch["aux_opp_family_mass"].float())
            families = (1 - _SOFT_SHARE) * families + _SOFT_SHARE * mass / mass.sum(dim=1, keepdim=True).clamp_min(1e-6)
            targets = (1 - _SOFT_SHARE) * targets + _SOFT_SHARE * batch["aux_opp_market_mass"].to(scores.dtype)
        family_loss = (-(families * F.log_softmax(self.opp_family(context).float(), dim=1)).sum(dim=1)
                       * weight).sum() / rows
        tokens = torch.nan_to_num(batch["aux_opp_tokens"].float())
        token_loss = (F.smooth_l1_loss(self.opp_tokens(context).float(), tokens, beta=0.1, reduction="none")
                      .mean(dim=1) * weight).sum() / rows
        present = (state_masks[:, MARKET_ROW_BASE:MARKET_ROW_BASE + MARKET_ROWS] & valid.unsqueeze(1)).to(scores.dtype)
        market_loss = (F.binary_cross_entropy_with_logits(
            # A device fill, not a host scalar copy, which would synchronize the step.
            scores, targets, reduction="none", pos_weight=scores.new_full((), _MARKET_POSITIVE_WEIGHT))
            * present).sum() / present.sum().clamp_min(1)
        return (_OPP_WEIGHTS["family"] * family_loss + _OPP_WEIGHTS["tokens"] * token_loss
                + _OPP_WEIGHTS["market"] * market_loss)

    def _fast_rows(self, batch) -> Tensor:
        return batch["policy_weight"] == 0

    def _policy_fast(self, scorer_hidden, batch) -> Tensor:
        if "policy_weight" not in batch:
            return scorer_hidden.sum() * 0.0
        masks = batch["action_masks"]
        scores = self.policy_fast(scorer_hidden).squeeze(-1).float()
        logits = scores.new_full((masks.numel(),), -1e9).index_put(
            (batch["candidate_pad_index"],), scores).view_as(masks)
        rows = policy_cross_entropy_rows(logits, torch.where(masks, batch["policy_targets"].float(), 0.0), masks)
        fast = self._fast_rows(batch).to(rows.dtype)
        return (rows * fast).sum() / fast.sum().clamp_min(1)

    def _progress(self, state, batch) -> Tensor:
        left = batch["aux_plies_left"].long()
        natural = left != _NO_PLY
        prestige, bonus, plies = _PROGRESS_SCALE
        future = batch["aux_seat_future"][:, :, 0].float()
        targets = torch.cat((future[..., :1] / prestige, future[..., 1:] / bonus,
                             (left.float() / plies).reshape(-1, 1, 1).expand(-1, PLAYER_COUNT, 1)), dim=-1)
        seats = self.progress_norm(state[:, PLAYER_ROW_BASE:PLAYER_ROW_BASE + PLAYER_COUNT])
        loss = F.smooth_l1_loss(self.progress(seats).float(), targets, beta=0.1, reduction="none").mean(dim=(1, 2))
        return (loss * natural.to(loss.dtype)).sum() / natural.sum().clamp_min(1)

    def _future_value(self, state, batch) -> Tensor:
        actor = state[:, PLAYER_ROW_BASE]
        opponents = state[:, PLAYER_ROW_BASE + 1:PLAYER_ROW_BASE + PLAYER_COUNT].mean(dim=1)
        logits = self.future_value(self.future_value_norm(torch.cat((actor, opponents), dim=-1))).float()
        target = batch["aux_future_value"].float()
        valid = torch.isfinite(target)
        clean = torch.nan_to_num(target, nan=0.5).clamp(0.0, 1.0)
        loss = F.binary_cross_entropy_with_logits(logits, clean, reduction="none")
        return (loss * valid.to(loss.dtype)).sum() / valid.sum().clamp_min(1)

    def _world(self, state, batch, value) -> Tensor:
        built = world_batch(batch, include_candidates=not self.state_only_world)
        if built is None:
            return state.sum() * 0.0
        inputs, index = built
        outcome = batch["aux_outcome"].long()[index]
        played = outcome < 3
        loss = F.cross_entropy(value(inputs).float(), outcome.clamp_max(2), reduction="none")
        return (loss * played.to(loss.dtype)).sum() / batch["aux_outcome"].shape[0]

    def _world_td(self, state, batch, value) -> Tensor:
        built = world_batch(batch, include_candidates=not self.state_only_world)
        if built is None:
            return state.sum() * 0.0
        inputs, index = built
        td = batch["aux_td_value"].float()[index]
        valid = torch.isfinite(td)
        share = torch.nan_to_num(td, nan=0.5).clamp(0.0, 1.0)
        target = torch.stack((1.0 - share, torch.zeros_like(share), share), dim=-1)
        loss = -(target * F.log_softmax(value(inputs).float(), dim=-1)).sum(dim=-1)
        return (loss * valid.to(loss.dtype)).sum() / batch["aux_td_value"].shape[0]


__all__ = ["FATE_ROWS", "FUTURE_VALUE_WIDTH", "HEADS", "NEAR_PLIES", "EatAuxiliaryHeads"]
