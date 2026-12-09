"""Structural variants of the U evaluator's state encoder (`architecture`, docs/specs/model-training.md).

Registered after reference modules; zero-initialized outputs predict as the reference.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor, nn

from splendor_ai.eat.layout import (
    CARD_KIND_COLUMN,
    ENTITY_COLUMN_BASES,
    ENTITY_KINDS,
    PLAYER_COUNT,
    PLAYER_ROW_BASE,
    SEAT_COLUMN_BASE,
    ZONE_COLUMNS,
)
from splendor_ai.eat.rows import RowLayout

_COLUMNS = dict(ENTITY_COLUMN_BASES)
_KIND_BASE = _COLUMNS["kind"]
_RESERVE_ZONE_COLUMN = ZONE_COLUMNS["reserve"]
# Entity kinds, reserved cards apart.
_ENTITY_TYPES = len(ENTITY_KINDS) + 1
_RELATION_COUNT = _ENTITY_TYPES * _ENTITY_TYPES * 2  # (query type, key type, same owner)


def _relations(grid: Tensor) -> Tensor:
    """`[batch, rows, rows]` relation ids from types and same-seat ownership, never
    position."""
    kinds = grid[..., _KIND_BASE : _KIND_BASE + len(ENTITY_KINDS)].argmax(dim=-1)
    reserved = (grid[..., CARD_KIND_COLUMN] > 0.5) & (grid[..., _RESERVE_ZONE_COLUMN] > 0.5)
    types = torch.where(reserved, len(ENTITY_KINDS), kinds)
    seats = grid[..., SEAT_COLUMN_BASE : SEAT_COLUMN_BASE + PLAYER_COUNT]
    same_owner = (torch.matmul(seats, seats.transpose(1, 2)) > 0.5).long()
    return (types.unsqueeze(2) * _ENTITY_TYPES + types.unsqueeze(1)) * 2 + same_owner


class StructuralVariants(nn.Module):
    def __init__(
        self, architecture: Mapping[str, Any], *, width: int, heads: int, layers: int
    ) -> None:
        super().__init__()
        self.layers, self.heads = layers, heads
        self.relation_bias = None
        self.player_pool_query = None
        if architecture["relation_bias"]:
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

    def player_queries(self, embeddings: Tensor, entities: RowLayout) -> Tensor | None:
        """Per-seat tier query offsets."""
        if self.player_pool_query is None:
            return None
        seats = slice(PLAYER_ROW_BASE, PLAYER_ROW_BASE + PLAYER_COUNT)
        players = entities.pad(embeddings)[:, seats]
        return self.player_pool_query(self.player_pool_norm(players))

    def attention_bias(self, grid: Tensor | None) -> Tensor | None:
        """`[layers, batch, heads, rows, rows]` or None."""
        if not self.reads_grid:
            return None
        relations = self.relation_bias(_relations(grid))
        return relations.reshape(*relations.shape[:3], self.layers, self.heads).permute(
            3, 0, 4, 1, 2
        )


__all__ = ["StructuralVariants"]
