"""The world view of a packed training batch (docs/specs/features.md#privileged-view,
docs/specs/search.md#world-valued-leaves), built on device. Reserve rows are unordered, so a
concealed row takes any concealed card of its owner and tier."""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from splendor_ai.eat.layout import (
    CARD_COUNT,
    CONCEALED_COLUMN,
    DECK_COUNT_COLUMN,
    ENTITY_COUNT,
    PLAYER_COUNT,
    POOL_SIZE_COLUMN,
    RESERVE_ROW_BASE,
    RESERVE_SLOTS_PER_PLAYER,
    SEAT_COLUMN_BASE,
    TIER_COLUMN_BASE,
    TIER_COUNT,
    TIER_ROW_BASE,
    UNKNOWN_ZONE_COLUMN,
    ZONE_COLUMNS,
)

_INPUTS = ("candidate_action_tokens", "entity_reference_indices", "eligible_nobles")
_OTHER_RESERVE_BASE = RESERVE_ROW_BASE + RESERVE_SLOTS_PER_PLAYER
_RESERVE_END = RESERVE_ROW_BASE + PLAYER_COUNT * RESERVE_SLOTS_PER_PLAYER


def world_batch(
    batch: Mapping[str, Tensor],
    *,
    keep_concealed: bool = True,
    include_candidates: bool = True,
) -> tuple[dict[str, Tensor], Tensor] | None:
    """`aux_concealed`: `[decisions, (seats - 1) * reserve slots]` ids, ascending, -1 beyond.
    `keep_concealed=False` clears `CONCEALED_COLUMN` on revealed non-actor reserves (matching
    `WorldLeaves::OwnKnown`). `include_candidates=False` omits candidate tensors for `value_packed`."""
    concealed = batch["aux_concealed"].long()
    keep = (concealed >= 0).any(dim=1)
    index = keep.nonzero().squeeze(1)
    kept_count = index.numel()
    if kept_count == 0:
        return None
    all_kept = kept_count == keep.shape[0]
    rank = None if all_kept else torch.cumsum(keep, 0) - 1
    pool = batch["pool_card_tokens"]
    card_tier = pool[:, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT].argmax(dim=1)

    pad = batch["entity_pad_index"]
    decision, slot = pad // ENTITY_COUNT, pad % ENTITY_COUNT
    if all_kept:
        tokens = batch["entity_tokens"].clone()
        cards = concealed
    else:
        # Select once: each bool-mask reuse runs NonZero and syncs CUDA.
        rows = keep.index_select(0, decision).nonzero().flatten()
        tokens = batch["entity_tokens"].index_select(0, rows)
        decision = rank.index_select(0, decision.index_select(0, rows))
        slot = slot.index_select(0, rows)
        cards = concealed.index_select(0, index)

    other_seats = PLAYER_COUNT - 1
    seat_cards = cards.reshape(kept_count, other_seats, RESERVE_SLOTS_PER_PLAYER)
    hidden = (
        (slot >= _OTHER_RESERVE_BASE)
        & (slot < _RESERVE_END)
        & (tokens[:, CONCEALED_COLUMN] > 0.5)
    ).nonzero().squeeze(1)
    offset = slot[hidden] - _OTHER_RESERVE_BASE
    rel_zero = torch.div(offset, RESERVE_SLOTS_PER_PLAYER, rounding_mode="floor")
    sub_slot = offset - rel_zero * RESERVE_SLOTS_PER_PLAYER
    hidden_decision = decision[hidden]

    grid = torch.full(
        (kept_count, other_seats, RESERVE_SLOTS_PER_PLAYER), -1, device=tokens.device
    )
    grid[hidden_decision, rel_zero, sub_slot] = tokens[
        hidden, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT
    ].argmax(dim=1)
    tiers = torch.where(seat_cards >= 0, card_tier[seat_cards.clamp_min(0)], -2)
    earlier = torch.ones(
        (RESERVE_SLOTS_PER_PLAYER, RESERVE_SLOTS_PER_PLAYER),
        device=tokens.device,
        dtype=torch.bool,
    ).tril(-1)
    row_rank = ((grid.unsqueeze(3) == grid.unsqueeze(2)) & earlier).sum(dim=3)
    id_rank = ((tiers.unsqueeze(3) == tiers.unsqueeze(2)) & earlier).sum(dim=3)
    match = (grid.unsqueeze(3) == tiers.unsqueeze(2)) & (
        row_rank.unsqueeze(3) == id_rank.unsqueeze(2)
    )
    card = (match * seat_cards.unsqueeze(2)).sum(dim=3)[hidden_decision, rel_zero, sub_slot]
    revealed = pool.index_select(0, card)
    revealed[:, UNKNOWN_ZONE_COLUMN] = 0.0
    revealed[:, ZONE_COLUMNS["reserve"]] = 1.0
    revealed[torch.arange(hidden.shape[0], device=tokens.device), SEAT_COLUMN_BASE + 1 + rel_zero] = 1.0
    revealed[:, CONCEALED_COLUMN] = 1.0 if keep_concealed else 0.0
    tokens[hidden] = revealed.to(tokens.dtype)

    summary = (slot >= TIER_ROW_BASE) & (slot < TIER_ROW_BASE + TIER_COUNT)
    tokens[:, POOL_SIZE_COLUMN] = torch.where(
        summary, tokens[:, DECK_COUNT_COLUMN], tokens[:, POOL_SIZE_COLUMN]
    )
    raw_unknown = batch["unknown_cards"] if all_kept else batch["unknown_cards"].index_select(0, index)
    unknown_padded = F.pad(raw_unknown, (0, 1))
    flat_cards = cards.flatten(1)
    unknown_padded.scatter_(1, torch.where(flat_cards >= 0, flat_cards, CARD_COUNT), False)
    unknown = unknown_padded[:, :CARD_COUNT]

    inputs = {
        "entity_tokens": tokens,
        "entity_pad_index": pad if all_kept else decision * ENTITY_COUNT + slot,
        "unknown_cards": unknown,
        "pool_card_tokens": pool,
        "decision_context": (
            batch["decision_context"]
            if all_kept
            else batch["decision_context"].index_select(0, index)
        ),
    }
    if include_candidates:
        if all_kept:
            inputs.update({
                "candidate_pad_index": batch["candidate_pad_index"],
                "action_masks": batch["action_masks"],
                **{name: batch[name] for name in _INPUTS},
            })
        else:
            width = batch["action_masks"].shape[1]
            candidate = batch["candidate_pad_index"]
            owner = candidate // width
            members = keep.index_select(0, owner).nonzero().flatten()
            inputs.update({
                "candidate_pad_index": rank.index_select(0, owner.index_select(0, members)) * width
                                       + candidate.index_select(0, members) % width,
                "action_masks": batch["action_masks"].index_select(0, index),
                **{name: batch[name].index_select(0, members) for name in _INPUTS},
            })
    return inputs, index


__all__ = ["world_batch"]
