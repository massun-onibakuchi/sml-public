"""Structural variants of the U evaluator's state encoder (`architecture`, docs/specs/model-training.md).

`StructuralVariants` holds the modules of the relational attention bias and the
player-conditioned unknown-pool attention.
`EatPolicyValueModel` registers it after every reference module, so a variant keeps the
reference's parameter order and, seed for seed, its initial values; every output projection
or bias table starts at zero, so a fresh variant predicts what the reference predicts. The
gated feed forward and gated attention live in the state blocks themselves.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

from splendor_ai.eat.layout import (
    CARD_KIND_COLUMN,
    ENTITY_COLUMN_BASES,
    ENTITY_KINDS,
    PLAYER_COUNT,
    PLAYER_ROW_BASE,
    SEAT_COLUMN_BASE,
    TIER_COLUMN_BASE,
    TIER_COUNT,
    ZONE_COLUMNS,
)
from splendor_ai.eat.rows import MASKED_LOGIT, RowLayout

if TYPE_CHECKING:
    from splendor_ai.eat.model import EatPolicyValueModel

_COLUMNS = dict(ENTITY_COLUMN_BASES)
_KIND_BASE = _COLUMNS["kind"]
_RESERVE_ZONE_COLUMN = ZONE_COLUMNS["reserve"]
# Relation types: each entity kind, with reserved cards apart from market cards.
_ENTITY_TYPES = len(ENTITY_KINDS) + 1
_RELATION_COUNT = _ENTITY_TYPES * _ENTITY_TYPES * 2  # (query type, key type, same owner)


def _relations(grid: Tensor) -> Tensor:
    """`[batch, rows, rows]` relation id of every (query, key) row pair of the padded
    entity grid: the two rows' types and whether both belong to one seat (a seat's own row
    and its reserved cards). It reads row content and actor-relative seats, never position."""
    kinds = grid[..., _KIND_BASE : _KIND_BASE + len(ENTITY_KINDS)].argmax(dim=-1)
    reserved = (grid[..., CARD_KIND_COLUMN] > 0.5) & (grid[..., _RESERVE_ZONE_COLUMN] > 0.5)
    types = torch.where(reserved, len(ENTITY_KINDS), kinds)
    seats = grid[..., SEAT_COLUMN_BASE : SEAT_COLUMN_BASE + PLAYER_COUNT]
    same_owner = (torch.matmul(seats, seats.transpose(1, 2)) > 0.5).long()
    return (types.unsqueeze(2) * _ENTITY_TYPES + types.unsqueeze(1)) * 2 + same_owner


class StructuralVariants(nn.Module):
    """The modules of the enabled structural variants; each starts inert."""

    def __init__(
        self, architecture: Mapping[str, Any], *, width: int, heads: int, layers: int
    ) -> None:
        super().__init__()
        self.layers, self.heads = layers, heads
        self.relation_bias = None
        self.player_pool_query = None
        if architecture["relation_bias"]:
            # One bias per relation, layer and head.
            self.relation_bias = nn.Embedding(_RELATION_COUNT, layers * heads)
            nn.init.zeros_(self.relation_bias.weight)
        if architecture["unknown_pool"] == "player_conditioned":
            self.player_pool_norm = nn.LayerNorm(width)
            self.player_pool_query = nn.Linear(width, width)
            self.player_pool_output = nn.Linear(width, width)
            nn.init.zeros_(self.player_pool_output.weight)
            nn.init.zeros_(self.player_pool_output.bias)

    @property
    def reads_grid(self) -> bool:
        return self.relation_bias is not None

    def rows(
        self,
        model: EatPolicyValueModel,
        embeddings: Tensor,
        entities: RowLayout,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
    ) -> Tensor | None:
        """What player-conditioned pooling adds to each seat's row,
        `[batch, seats, width]`."""
        seats = slice(PLAYER_ROW_BASE, PLAYER_ROW_BASE + PLAYER_COUNT)
        if self.player_pool_query is not None:
            return self._player_pool(
                model, entities.pad(embeddings)[:, seats], unknown_cards, pool_card_tokens
            )
        return None

    def _player_pool(
        self,
        model: EatPolicyValueModel,
        players: Tensor,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
    ) -> Tensor:
        """Each tier's unknown cards pooled by a query that reads the seat's own row,
        summed over tiers. Every seat attends the actor's unknown pool, the only one the
        actor's view has; the seat's row decides which of those cards matter to it. The
        pool rows, their keys and values are the reference pooling's."""
        width = players.shape[-1]
        normalized = model.deck_pool_norm(model.entity_embedding(pool_card_tokens))
        keys = model.deck_pool_key(normalized)
        queries = model.deck_queries.unsqueeze(0).unsqueeze(0) + self.player_pool_query(
            self.player_pool_norm(players)
        ).unsqueeze(2)
        scores = torch.matmul(queries, keys.transpose(0, 1)) * width**-0.5
        card_tiers = pool_card_tokens[:, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT] > 0.5
        tier_masks = unknown_cards.unsqueeze(1) & card_tiers.transpose(0, 1).unsqueeze(0)
        masks = tier_masks.unsqueeze(1)
        # `MASKED_LOGIT` overflows float16 under autocast, so the scores widen first.
        scores = torch.where(masks, scores.float(), MASKED_LOGIT)
        weights = torch.exp(scores - scores.amax(dim=-1, keepdim=True)) * masks.to(scores.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        pooled = model.deck_pool_value(torch.matmul(weights, normalized))
        pooled = pooled * tier_masks.any(dim=-1).unsqueeze(1).unsqueeze(-1).to(pooled.dtype)
        return self.player_pool_output(pooled.sum(dim=2))

    def attention_bias(self, grid: Tensor | None) -> Tensor | None:
        """`[layers, batch, heads, rows, rows]` additive state-attention bias, or None."""
        if not self.reads_grid:
            return None
        relations = self.relation_bias(_relations(grid))
        return relations.reshape(*relations.shape[:3], self.layers, self.heads).permute(
            3, 0, 4, 1, 2
        )


__all__ = ["StructuralVariants"]
