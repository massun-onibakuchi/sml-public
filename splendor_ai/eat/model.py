from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from splendor_ai.eat.layout import (
    ACTOR_SEAT_COLUMN,
    CANDIDATE_REFERENCE_SPANS,
    CANDIDATE_REFERENCE_WIDTH,
    CANDIDATE_WIDTH,
    CONCEALED_COLUMN,
    DECISION_CONTEXT_WIDTH,
    DECK_COUNT_COLUMN,
    ENTITY_COUNT,
    ENTITY_WIDTH,
    NOBLE_REFERENCE_COLUMN,
    NOBLE_ROW_BASE,
    PLAYER_COUNT,
    PLAYER_KIND_COLUMN,
    PLAYER_ROW_BASE,
    POOL_SIZE_COLUMN,
    TIER_COLUMN_BASE,
    TIER_COUNT,
    TIER_ROW_BASE,
    VISIBLE_NOBLE_COUNT,
)
from splendor_ai.eat.variants import StructuralVariants
from splendor_ai.eat.rows import MASKED_LOGIT, RowLayout
from splendor_ai.eat.config import (
    EAT_CHECKPOINT_CONTRACT, REFERENCE_ARCHITECTURE, action_context,
    eat_interface, policy_law, resolve_eat_model_config, value_readout,
)


_REFERENCE_BASES = tuple(low for low, _ in CANDIDATE_REFERENCE_SPANS)
# Packed policy query chunk; avoids padding to the widest decision (~180 vs mean 26).
POLICY_QUERY_CHUNK = 16


@contextmanager
def _float32(device_type: str) -> Iterator[None]:
    if torch.is_autocast_enabled(device_type):
        with torch.autocast(device_type, enabled=False):
            yield
    else:
        yield


@dataclass(frozen=True)
class EatTensorBatch:
    entity_tokens: Tensor
    entity_masks: Tensor
    candidate_action_tokens: Tensor
    entity_reference_indices: Tensor
    action_masks: Tensor
    decision_context: Tensor
    eligible_nobles: Tensor
    # `[batch, cards]`: catalog card membership in the actor's unknown pool.
    unknown_cards: Tensor
    # `[cards, entity_width]`: the pool table, one per batch.
    pool_card_tokens: Tensor

    def model_args(self) -> tuple[Tensor, ...]:
        return (
            self.entity_tokens,
            self.entity_masks,
            self.candidate_action_tokens,
            self.entity_reference_indices,
            self.action_masks,
            self.decision_context,
            self.eligible_nobles,
            self.unknown_cards,
            self.pool_card_tokens,
        )

    def to(self, device: torch.device | str) -> EatTensorBatch:
        return EatTensorBatch(*(value.to(device) for value in self.model_args()))


class _Attention(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.short_kernel = None
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def project_state(self, rows: Tensor, *, with_query: bool) -> Tensor:
        layers = (self.query, self.key, self.value) if with_query else (self.key, self.value)
        return F.linear(rows, torch.cat([p.weight for p in layers]), torch.cat([p.bias for p in layers]))

    def _split(self, inputs: Tensor) -> Tensor:
        return inputs.reshape(
            inputs.shape[0], inputs.shape[1], self.heads, self.head_width
        ).transpose(1, 2)

    def attend_grid(self, q: Tensor, k: Tensor, v: Tensor, mask: Tensor) -> Tensor:
        # Keys are always present: no SDPA empty-row repair.
        query, keys, values = (self._split(x) for x in (q, k, v))
        scores = (query @ keys.transpose(-2, -1)) * self.head_width**-0.5
        weights = scores.masked_fill(~mask[:, None, None, :], float("-inf")).softmax(-1)
        return (weights @ values).transpose(1, 2).reshape(q.shape)

    def attend(
        self,
        query: Tensor,
        keys: Tensor,
        values: Tensor,
        key_masks: Tensor,
        bias: Tensor | None = None,
    ) -> Tensor:
        """Returns pre-output-projection values; `bias` adds to scores."""
        if (self.short_kernel is not None and self.training and bias is None and query.dtype == torch.bfloat16
                and self.head_width == 32 and query.shape[1] <= 32 and keys.shape[1] <= 32):
            q, k, v = (x.reshape(x.shape[0], x.shape[1], self.heads, 32) for x in (query, keys, values))
            return self.short_kernel(q, k, v, key_masks).reshape(query.shape)
        split_query, split_keys, split_values = (
            self._split(query), self._split(keys), self._split(values)
        )
        if bias is not None:
            # Bias needs the explicit kernel (export); float32 as `MASKED_LOGIT`
            # overflows float16.
            with _float32(query.device.type):
                scores = torch.matmul(split_query.float(), split_keys.float().transpose(-2, -1))
                scores = scores * self.head_width**-0.5 + bias.float()
                scores = torch.where(key_masks[:, None, None, :], scores, MASKED_LOGIT)
                attended = torch.matmul(
                    torch.softmax(scores, dim=-1), split_values.float()
                ).to(split_values.dtype)
        elif query.device.type == "mps":
            # MPS fused backward yields NaN gradients on some masked batches.
            scores = torch.matmul(split_query, split_keys.transpose(-2, -1))
            scores = scores * self.head_width**-0.5
            scores = torch.where(key_masks[:, None, None, :], scores, MASKED_LOGIT)
            attended = torch.matmul(torch.softmax(scores, dim=-1), split_values)
        else:
            attended = F.scaled_dot_product_attention(
                split_query,
                split_keys,
                split_values,
                attn_mask=key_masks[:, None, None, :],
                dropout_p=0.0,
                is_causal=False,
            )
        return attended.transpose(1, 2).reshape(query.shape)

    def read(self, query: Tensor, keys: Tensor, key_masks: Tensor) -> Tensor:
        """`attend` for a shared unprojected query, with projections folded (no key row
        projected)."""
        heads, head_width = self.heads, self.head_width
        width = keys.shape[-1]
        with _float32(keys.device.type):
            keys = keys.float()
            key_weight = self.key.weight.reshape(heads, head_width, width)
            folded = torch.matmul(
                self.query(query).reshape(heads, 1, head_width), key_weight
            ).reshape(heads, width)
            scores = torch.matmul(keys, folded.transpose(0, 1)) * head_width**-0.5
            # The three deck-tier rows are always present.
            scores = torch.where(key_masks.unsqueeze(-1), scores, float("-inf"))
            pooled = torch.matmul(torch.softmax(scores, dim=1).transpose(1, 2), keys)
            value_weight = self.value.weight.reshape(heads, head_width, width)
            attended = torch.matmul(
                pooled.transpose(0, 1), value_weight.transpose(1, 2)
            )
            return (
                attended.transpose(0, 1).reshape(keys.shape[0], width) + self.value.bias
            )

    def read_many(self, queries: Tensor, keys: Tensor, key_masks: Tensor) -> Tensor:
        """Folded multi-query read over `[B, N, W]` keys for `[Q, W]` unprojected queries."""
        count = queries.shape[0]
        heads, head_width = self.heads, self.head_width
        batch, rows, width = keys.shape
        with _float32(keys.device.type):
            keys_f = keys.float()
            q_proj = self.query(queries.float()).reshape(count, heads, head_width).transpose(0, 1)
            key_weight = self.key.weight.reshape(heads, head_width, width)
            folded = torch.matmul(q_proj, key_weight).transpose(0, 1).reshape(count * heads, width)
            scores = torch.matmul(keys_f, folded.transpose(0, 1)) * head_width**-0.5
            scores = scores.reshape(batch, rows, count, heads)
            scores = torch.where(key_masks[:, :, None, None], scores, float("-inf"))
            weights = torch.softmax(scores, dim=1).reshape(batch, rows, count * heads)
            pooled = torch.matmul(weights.transpose(1, 2), keys_f).reshape(batch * count, heads, width)
            value_weight = self.value.weight.reshape(heads, head_width, width)
            attended = torch.matmul(pooled.transpose(0, 1), value_weight.transpose(1, 2))
            merged = attended.transpose(0, 1).reshape(batch, count, width) + self.value.bias
            return self.output(merged)


class _SwiGLU(nn.Module):
    """`W2(silu(Wg x) * (Wv x))`; `hidden` is the gate width."""

    def __init__(self, width: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.gate_value = nn.Linear(width, 2 * hidden)
        self.output = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, rows: Tensor) -> Tensor:
        gate, value = self.gate_value(rows).chunk(2, dim=-1)
        return self.dropout(self.output(self.dropout(F.silu(gate) * value)))


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        width: int,
        heads: int,
        feed_forward_width: int,
        dropout: float,
        *,
        feed_forward: str = "gelu",
        attention_gate: bool = False,
        value_residual: bool = False,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = _Attention(width, heads)
        self.attention_dropout = nn.Dropout(dropout)
        self.feed_forward_norm = nn.LayerNorm(width)
        if feed_forward == "swiglu":
            self.feed_forward = _SwiGLU(width, feed_forward_width, dropout)
        else:
            self.feed_forward = nn.Sequential(
                nn.Linear(width, feed_forward_width),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(feed_forward_width, width),
                nn.Dropout(dropout),
            )
        # Gated attention (Qiu et al., 2025).
        self.attention_gate = nn.Linear(width, width) if attention_gate else None
        # Value residual (ResFormer, Zhou et al., 2025): mixes layer-0 attention values.
        self.value_residual_gate = nn.Parameter(torch.full((width,), -2.0)) if value_residual else None

    def forward(
        self,
        rows: Tensor,
        layout: RowLayout | None,
        masks: Tensor,
        bias: Tensor | None = None,
        *,
        v0: Tensor | None = None,
        return_v: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        normalized = self.attention_norm(rows)
        attention = self.attention
        qkv = attention.project_state(normalized, with_query=True)
        qkv = qkv.reshape(*masks.shape, -1) if layout is None else layout.pad(qkv)
        q, k, v = qkv.split(attention.query.out_features, dim=-1)
        if self.value_residual_gate is not None and v0 is not None:
            gate = torch.sigmoid(self.value_residual_gate).to(v.dtype)
            v = v + gate * (v0.to(v.dtype) - v)
        if layout is None and bias is None and q.dtype == torch.float32:
            attended = attention.attend_grid(q, k, v, masks)
        else:
            attended = attention.attend(q, k, v, masks, bias)
        attended = attended.reshape_as(rows) if layout is None else layout.unpad(attended)
        updated = self._update(rows, normalized, attended)
        return (updated, v) if return_v else updated

    def _update(self, rows: Tensor, normalized: Tensor, attended: Tensor) -> Tensor:
        if self.attention_gate is not None:
            attended = attended * torch.sigmoid(self.attention_gate(normalized))
        state = rows + self.attention_dropout(self.attention.output(attended))
        return state + self.feed_forward(self.feed_forward_norm(state))


def _start_hidden_information_inert(weight: Tensor) -> None:
    """Start blind to concealment: flag weight zero, `U`/`D` weights tied, so only `U +
    D` is read."""
    with torch.no_grad():
        weight[:, CONCEALED_COLUMN] = 0.0
        shared = (weight[:, POOL_SIZE_COLUMN] + weight[:, DECK_COUNT_COLUMN]) / 2
        weight[:, POOL_SIZE_COLUMN] = shared
        weight[:, DECK_COUNT_COLUMN] = shared


class EatPolicyValueModel(nn.Module):
    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        resolved = resolve_eat_model_config(config)
        width = resolved["width"]
        heads = resolved["attention_heads"]
        feed_forward_width = resolved["feed_forward_width"]
        dropout = resolved["dropout"]
        self.config = resolved
        self.policy_law = policy_law(resolved)
        # Reserved: keeps checkpoint parameter order and seeded RNG prefix.
        self.add_module("entity_embedding", None)
        self.candidate_embedding = nn.Sequential(
            nn.Linear(CANDIDATE_WIDTH + CANDIDATE_REFERENCE_WIDTH * width, width),
            nn.GELU(),
            nn.Linear(width, width),
        )
        self.candidate_null_references = nn.Parameter(
            torch.empty(CANDIDATE_REFERENCE_WIDTH, width)
        )
        self.deck_pool_norm = nn.LayerNorm(width)
        self.deck_pool_key = nn.Linear(width, width)
        self.deck_pool_value = nn.Linear(width, width)
        self.deck_queries = nn.Parameter(torch.empty(TIER_COUNT, width))
        architecture = resolved.get("architecture", REFERENCE_ARCHITECTURE)
        self.architecture = architecture
        self.use_value_residual = bool(architecture.get("value_residual", False))
        self.use_depth_readout = bool(architecture.get("depth_readout", False))
        self.use_depth_attention = bool(architecture.get("depth_attention", False))
        self.use_policy_gate = bool(architecture.get("policy_gate", False))
        self.use_seat_multihead_pool = architecture["unknown_pool"] == "seat_multihead"
        self.state_blocks = nn.ModuleList(
            _TransformerBlock(
                width,
                heads,
                feed_forward_width,
                dropout,
                feed_forward=architecture["feed_forward"],
                attention_gate=architecture["attention_gate"],
                value_residual=self.use_value_residual and layer > 0,
            )
            for layer in range(resolved["state_layers"])
        )
        self.policy_query_norm = nn.LayerNorm(width)
        self.policy_state_norm = nn.LayerNorm(width)
        self.policy_cross_attention = _Attention(width, heads)
        self.policy_scorer = nn.Sequential(
            nn.LayerNorm(width * 2),
            nn.Linear(width * 2, width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        self.value_query = nn.Parameter(torch.empty(1, 1, width))
        self.value_state_norm = nn.LayerNorm(width)
        self.value_cross_attention = _Attention(width, heads)
        pool = value_readout(resolved)
        self.value_readout_kind = "state" if pool is None else pool["kind"]
        self.value_pool_heads = pool["heads"] if pool is not None and pool["kind"] == "candidate_pool" else None
        self.value_seat_queries = pool["queries"] if pool is not None and pool["kind"] == "state_seat" else None
        if pool is None:
            self.value_head = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, 3),
            )
        elif pool["kind"] == "state_seat":
            queries = pool["queries"]
            self.value_seat_norm = nn.LayerNorm(width)
            self.value_opponent_query = nn.Parameter(torch.empty(width))
            self.value_state_queries = nn.Parameter(torch.empty(queries - 1, width))
            self.value_head = nn.Sequential(
                nn.LayerNorm((queries + 2) * width),
                nn.Linear((queries + 2) * width, width),
                nn.GELU(),
                nn.Linear(width, 3),
            )
            nn.init.normal_(self.value_opponent_query, mean=0.0, std=width**-0.5)
            if queries > 1:
                nn.init.normal_(self.value_state_queries, mean=0.0, std=width**-0.5)
        else:
            # Candidate-pool readout over the policy scorer's stop-gradient hidden
            # layer.
            self.add_module("value_head", None)
            self.value_pool_scorer = nn.Linear(width, pool["heads"])
            self.value_pool_mlp = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, width),
                nn.GELU(),
                nn.Linear(width, width),
            )
            self.value_pool_head = nn.Sequential(
                nn.LayerNorm(2 * width),
                nn.Linear(2 * width, 2 * width),
                nn.GELU(),
                nn.Linear(2 * width, 3),
            )
        nn.init.normal_(self.deck_queries, mean=0.0, std=width**-0.5)
        nn.init.normal_(self.value_query, mean=0.0, std=width**-0.5)
        nn.init.normal_(self.candidate_null_references, mean=0.0, std=width**-0.5)
        self.entity_embedding = nn.Sequential(
            nn.Linear(ENTITY_WIDTH, width), nn.GELU(), nn.Linear(width, width)
        )
        _start_hidden_information_inert(self.entity_embedding[0].weight)
        # After the trunk, for seeded init and parameter order.
        self.context_projection = nn.Linear(DECISION_CONTEXT_WIDTH, width, bias=False)
        nn.init.zeros_(self.context_projection.weight)
        # After reference modules, likewise.
        self.variants = None
        if (
            architecture["relation_bias"]
            or architecture["unknown_pool"] == "player_conditioned"
        ):
            self.variants = StructuralVariants(
                architecture, width=width, heads=heads, layers=resolved["state_layers"]
            )
        if self.use_seat_multihead_pool:
            self.seat_pool_norm = nn.LayerNorm(width)
            self.seat_pool_query = nn.Linear(width, TIER_COUNT * width)
            self.seat_pool_output = nn.Linear(TIER_COUNT * width, width)
            nn.init.zeros_(self.seat_pool_output.weight)
            nn.init.zeros_(self.seat_pool_output.bias)
        if self.use_depth_readout:
            depth = resolved["state_layers"] + 1
            self.depth_policy_norm = nn.LayerNorm(width)
            self.depth_policy_query = nn.Parameter(torch.zeros(width))
            self.depth_policy_bias = nn.Parameter(torch.tensor([0.0] * (depth - 1) + [2.0]))
            self.depth_value_norm = nn.LayerNorm(width)
            self.depth_value_query = nn.Parameter(torch.zeros(width))
            self.depth_value_bias = nn.Parameter(torch.tensor([0.0] * (depth - 1) + [2.0]))
        if self.use_depth_attention and resolved["state_layers"] > 1:
            self.depth_block_norms = nn.ModuleList(
                nn.LayerNorm(width) for _ in range(resolved["state_layers"] - 1)
            )
            self.depth_block_queries = nn.Parameter(torch.zeros(resolved["state_layers"] - 1, width))
            self.depth_block_biases = nn.ParameterList(
                nn.Parameter(torch.tensor([0.0] * layer + [2.0]))
                for layer in range(1, resolved["state_layers"])
            )
        # Registered last, likewise.
        context = action_context(resolved)
        self.action_context_heads = None if context is None else context["heads"]
        if self.use_policy_gate and context is None:
            self.policy_cross_gate = nn.Linear(width, width)
        if context is not None:
            if self.value_seat_queries is not None:
                raise ValueError("action_context cannot be combined with state_seat value_readout")
            queries = context["heads"]
            self.policy_cross_gate = nn.Linear(width, width)
            self.action_set_query = nn.Parameter(torch.empty(width))
            self.action_set_actor = nn.Linear(width, width)
            self.action_set_norm = nn.LayerNorm(width)
            self.action_set_key = nn.Linear(width, width)
            self.action_set_value = nn.Linear(width, width)
            self.action_set_output = nn.Linear(width, width)
            # Residual starts inert.
            self.action_set_gate = nn.Linear(2 * width, width)
            self.action_set_update = nn.Linear(2 * width, width)
            self.value_state_queries = nn.Parameter(torch.empty(queries - 1, width))
            self.value_opponent_query = nn.Parameter(torch.empty(width))
            self.value_seat_norm = nn.LayerNorm(width)
            self.value_readout_merge = nn.Sequential(
                nn.LayerNorm((queries + 2) * width), nn.Linear((queries + 2) * width, width)
            )
            for parameter in (self.action_set_query, self.value_state_queries, self.value_opponent_query):
                nn.init.normal_(parameter, mean=0.0, std=width**-0.5)
            nn.init.zeros_(self.action_set_update.weight)
            nn.init.zeros_(self.action_set_update.bias)

    def value_readout_parameters(self) -> Iterator[nn.Parameter]:
        """WDL readout's own parameters; excludes the shared trunk."""
        yield self.value_query
        modules: tuple[nn.Module, ...] = (self.value_state_norm, self.value_cross_attention)
        if self.value_pool_heads is None:
            modules += (self.value_head,)
            if self.value_seat_queries is not None:
                yield self.value_state_queries
                yield self.value_opponent_query
                modules += (self.value_seat_norm,)
        else:
            modules += (self.value_pool_scorer, self.value_pool_mlp, self.value_pool_head)
        if self.use_depth_readout:
            yield self.depth_value_query
            yield self.depth_value_bias
            modules += (self.depth_value_norm,)
        if self.action_context_heads is not None:
            yield self.value_state_queries
            yield self.value_opponent_query
            modules += (self.value_seat_norm, self.value_readout_merge)
        for module in modules:
            yield from module.parameters()

    def _pool_inputs(self, unknown_cards: Tensor, pool_card_tokens: Tensor) -> tuple[Tensor, Tensor]:
        normalized = self.deck_pool_norm(self.entity_embedding(pool_card_tokens))
        card_tiers = pool_card_tokens[:, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT] > 0.5
        return normalized, unknown_cards.unsqueeze(1) & card_tiers.transpose(0, 1).unsqueeze(0)

    def _pool_unknown(self, normalized: Tensor, tier_masks: Tensor, *,
                      player_queries: Tensor | None = None, bind_values: bool = False) -> Tensor:
        """Pooled unknown composition per tier (per decision or seat), added to its
        summary row."""
        if player_queries is None:
            tier_queries = self.deck_queries.transpose(0, 1)
            folded_queries = torch.matmul(
                self.deck_pool_key.weight.transpose(0, 1), tier_queries
            )
            row_scores = torch.matmul(normalized, folded_queries) + torch.matmul(
                self.deck_pool_key.bias, tier_queries
            )
            scores = row_scores.transpose(0, 1) * normalized.shape[-1] ** -0.5
        else:
            queries = self.deck_queries.unsqueeze(0).unsqueeze(0) + player_queries.unsqueeze(2)
            scores = torch.matmul(queries, self.deck_pool_key(normalized).transpose(0, 1))
            scores = scores * normalized.shape[-1] ** -0.5
            tier_masks = tier_masks.unsqueeze(1)
        if bind_values:
            # Native binds the card table pre-ORT; tier weights sum to one, so project
            # once.
            weights = torch.softmax(scores.float().masked_fill(~tier_masks, -torch.inf), dim=-1)
            return torch.where(tier_masks, weights, 0.0) @ self.deck_pool_value(normalized)
        scores = torch.where(tier_masks, scores.float(), MASKED_LOGIT)
        maximum = scores.amax(dim=-1, keepdim=True)
        weights = torch.exp(scores - maximum) * tier_masks.to(scores.dtype)
        denominator = weights.sum(dim=-1, keepdim=True)
        pooled = self.deck_pool_value(
            torch.matmul(weights / denominator.clamp_min(1.0e-12), normalized)
        )
        has_cards = tier_masks.any(dim=-1)
        return pooled * has_cards.unsqueeze(-1).to(pooled.dtype)

    def _attend_pool_multihead(self, scores: Tensor, mask: Tensor, *, bind_values: bool) -> Tensor:
        if bind_values:
            weights = torch.softmax(scores.masked_fill(~mask, -torch.inf), dim=-1)
            return torch.where(mask, weights, 0.0)
        masked = torch.where(mask, scores, MASKED_LOGIT)
        weights = torch.exp(masked - masked.amax(dim=-1, keepdim=True)) * mask.to(masked.dtype)
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)

    def _pool_tables_multihead(self, normalized: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Static multi-head keys, values and tier queries over the 90-card catalog."""
        heads = self.config["attention_heads"]
        width = normalized.shape[-1]
        head_width = width // heads
        cards = normalized.shape[0]
        with _float32(normalized.device.type):
            norm_f = normalized.float()
            keys = self.deck_pool_key(norm_f).reshape(cards, heads, head_width).permute(1, 0, 2)
            vals = self.deck_pool_value(norm_f).reshape(cards, heads, head_width).permute(1, 0, 2)
            tier_q = self.deck_queries.float().reshape(TIER_COUNT, heads, head_width)
        return keys, vals, tier_q

    def _pool_tier_multihead(
        self, keys: Tensor, vals: Tensor, tier_q: Tensor, tier_masks: Tensor, dtype: torch.dtype,
        *, bind_values: bool = False,
    ) -> Tensor:
        heads, cards, head_width = keys.shape
        batch = tier_masks.shape[0]
        width = heads * head_width
        with _float32(keys.device.type):
            tier_scores = torch.matmul(tier_q.permute(1, 0, 2), keys.transpose(1, 2)) * head_width**-0.5
            tier_weights = self._attend_pool_multihead(
                tier_scores.transpose(0, 1).unsqueeze(0), tier_masks.unsqueeze(2), bind_values=bind_values
            )
            tier_pooled = torch.matmul(
                tier_weights.permute(2, 0, 1, 3).reshape(heads, batch * TIER_COUNT, cards), vals
            ).reshape(heads, batch, TIER_COUNT, head_width).permute(1, 2, 0, 3).reshape(batch, TIER_COUNT, width)
        return tier_pooled.to(dtype)

    def _pool_seat_multihead(
        self, keys: Tensor, vals: Tensor, tier_q: Tensor, tier_masks: Tensor, player_embeddings: Tensor,
        *, bind_values: bool = False,
    ) -> Tensor:
        """Per-seat multi-head unknown-pool readouts conditioned on post-layer-0 player context."""
        heads, cards, head_width = keys.shape
        batch, players, width = player_embeddings.shape
        with _float32(player_embeddings.device.type):
            seat_q = self.seat_pool_query(self.seat_pool_norm(player_embeddings).float()).reshape(
                batch, players, TIER_COUNT, heads, head_width
            ) + tier_q.unsqueeze(0).unsqueeze(0)
            seat_scores = torch.matmul(
                seat_q.permute(3, 0, 1, 2, 4).reshape(heads, batch * players * TIER_COUNT, head_width),
                keys.transpose(1, 2),
            ) * head_width**-0.5
            seat_scores = seat_scores.reshape(heads, batch, players, TIER_COUNT, cards).permute(1, 2, 3, 0, 4)
            seat_weights = self._attend_pool_multihead(
                seat_scores, tier_masks[:, None, :, None, :], bind_values=bind_values
            )
            seat_pooled = torch.matmul(
                seat_weights.permute(3, 0, 1, 2, 4).reshape(heads, batch * players * TIER_COUNT, cards), vals
            ).reshape(heads, batch, players, TIER_COUNT, head_width).permute(1, 2, 3, 0, 4).reshape(
                batch, players, TIER_COUNT * width
            )
            seat_delta = self.seat_pool_output(seat_pooled)
        return seat_delta.to(player_embeddings.dtype)

    def _actor_rows(self, entity_tokens: Tensor) -> Tensor:
        actor = (entity_tokens[..., PLAYER_KIND_COLUMN] > 0.5) & (
            entity_tokens[..., ACTOR_SEAT_COLUMN] > 0.5
        )
        return actor.to(entity_tokens.dtype)

    def _embed_grid(self, tokens: Tensor, unknown: Tensor, pool: Tensor, context: Tensor, *,
                    bind_values: bool = False, return_pool: bool = False):
        state = self.entity_embedding(tokens)
        tiers = slice(TIER_ROW_BASE, TIER_ROW_BASE + TIER_COUNT)
        normalized, tier_masks = self._pool_inputs(unknown, pool)
        pool_cache = None
        if self.use_seat_multihead_pool:
            keys, vals, tier_q = self._pool_tables_multihead(normalized)
            tier_pooled = self._pool_tier_multihead(
                keys, vals, tier_q, tier_masks, state.dtype, bind_values=bind_values
            )
            pool_cache = (keys, vals, tier_q, tier_masks)
        else:
            tier_pooled = self._pool_unknown(normalized, tier_masks, bind_values=bind_values)
        state = torch.cat((
            state[:, :tiers.start],
            state[:, tiers] + tier_pooled,
            state[:, tiers.stop:],
        ), dim=1)
        embedded = state + self.context_projection(context).unsqueeze(1) * self._actor_rows(tokens).unsqueeze(-1)
        return (embedded, pool_cache) if return_pool else embedded

    def _mix_depth(
        self, states: list[Tensor], norm: nn.LayerNorm, query: Tensor, bias: Tensor, mask: Tensor
    ) -> Tensor:
        """Content-adaptive depth-attention readout (AttnRes) over `[h_0, ..., h_L]`."""
        stacked = torch.stack(states, dim=1)
        with _float32(stacked.device.type):
            scores = (norm(stacked.float()) * query.float()).sum(dim=-1) * stacked.shape[-1] ** -0.5
            scores = scores + bias.float().view(1, -1, 1)
            weights = torch.softmax(scores, dim=1)
            mixed = (stacked.float() * weights.unsqueeze(-1)).sum(dim=1)
        return torch.where(mask.unsqueeze(-1), mixed.to(stacked.dtype), 0.0)

    def _encode_state(
        self,
        entity_tokens: Tensor,
        entities: RowLayout,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        decision_context: Tensor,
        *,
        keep_grid: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        embeddings = self.entity_embedding(entity_tokens)
        masks = entities.occupancy()
        normalized, tier_masks = self._pool_inputs(unknown_cards, pool_card_tokens)
        width = embeddings.shape[-1]
        batch = torch.arange(entities.batch_size, device=embeddings.device).unsqueeze(-1)
        # Tier `t` of decision `b`: slot `b * rows + TIER_ROW_BASE + t`.
        composition = embeddings.new_zeros((entities.batch_size * ENTITY_COUNT, width))
        tier_slots = (
            batch * ENTITY_COUNT
            + TIER_ROW_BASE
            + torch.arange(TIER_COUNT, device=embeddings.device)
        ).reshape(-1)
        seat_pool_tables = None
        if self.use_seat_multihead_pool:
            keys, vals, tier_q = self._pool_tables_multihead(normalized)
            pooled = self._pool_tier_multihead(keys, vals, tier_q, tier_masks, embeddings.dtype)
            composition = composition.index_copy(0, tier_slots, pooled.reshape(-1, width))
            seat_pool_tables = (keys, vals, tier_q)
        else:
            pooled = self._pool_unknown(normalized, tier_masks)
            composition = composition.index_copy(0, tier_slots, pooled.reshape(-1, width))
        variants = self.variants
        if variants is not None:
            grid = entities.pad(entity_tokens) if variants.reads_grid else None
            queries = variants.player_queries(embeddings, entities)
            if queries is not None:
                per_seat = self._pool_unknown(normalized, tier_masks, player_queries=queries)
                players = variants.player_pool_output(per_seat.sum(dim=2))
                player_slots = (
                    batch * ENTITY_COUNT
                    + PLAYER_ROW_BASE
                    + torch.arange(PLAYER_COUNT, device=embeddings.device)
                ).reshape(-1)
                composition = composition.index_copy(
                    0, player_slots, players.reshape(-1, width)
                )
        state = embeddings + composition.index_select(0, entities.pad_index)
        state = state + entities.broadcast(
            self.context_projection(decision_context)
        ) * self._actor_rows(entity_tokens).unsqueeze(-1)
        bias = None if variants is None else variants.attention_bias(grid)
        # Export keeps the 27-slot grid.
        if keep_grid:
            state = entities.pad(state).reshape(-1, width)
        need_depth = self.use_depth_readout or (self.use_depth_attention and len(self.state_blocks) > 1)
        depth_states = [
            state.reshape(*masks.shape, width) if keep_grid else entities.pad(state)
        ] if need_depth else None
        players_slice = slice(PLAYER_ROW_BASE, PLAYER_ROW_BASE + PLAYER_COUNT)
        player_slots = (
            batch * ENTITY_COUNT
            + PLAYER_ROW_BASE
            + torch.arange(PLAYER_COUNT, device=embeddings.device)
        ).reshape(-1) if seat_pool_tables is not None and not keep_grid else None
        v0 = None
        for layer, block in enumerate(self.state_blocks):
            if self.use_depth_attention and layer > 0:
                mixed = self._mix_depth(
                    depth_states,
                    self.depth_block_norms[layer - 1],
                    self.depth_block_queries[layer - 1],
                    self.depth_block_biases[layer - 1],
                    masks,
                )
                state = mixed.reshape(-1, width) if keep_grid else entities.unpad(mixed)
            layer_bias = None if bias is None else bias[layer]
            if self.use_value_residual and layer == 0:
                state, v0 = block(state, None if keep_grid else entities, masks, layer_bias, return_v=True)
            else:
                state = block(state, None if keep_grid else entities, masks, layer_bias, v0=v0)
            if layer == 0 and seat_pool_tables is not None:
                keys, vals, tier_q = seat_pool_tables
                if keep_grid:
                    grid_state = state.reshape(*masks.shape, width)
                    seat_delta = self._pool_seat_multihead(
                        keys, vals, tier_q, tier_masks, grid_state[:, players_slice]
                    )
                    grid_state = torch.cat((
                        grid_state[:, :players_slice.start],
                        grid_state[:, players_slice] + seat_delta,
                        grid_state[:, players_slice.stop:],
                    ), dim=1)
                    state = grid_state.reshape(-1, width)
                else:
                    player_rows = entities.pad(state)[:, players_slice]
                    seat_delta = self._pool_seat_multihead(keys, vals, tier_q, tier_masks, player_rows)
                    seat_comp = state.new_zeros((entities.batch_size * ENTITY_COUNT, width)).index_copy(
                        0, player_slots, seat_delta.reshape(-1, width)
                    )
                    state = state + seat_comp.index_select(0, entities.pad_index)
            if depth_states is not None:
                depth_states.append(state.reshape(*masks.shape, width) if keep_grid else entities.pad(state))
        final_state = (
            state.reshape(*masks.shape, width).masked_fill(~masks.unsqueeze(-1), 0.0)
            if keep_grid
            else entities.pad(state)
        )
        if self.use_depth_readout:
            state_policy = self._mix_depth(
                depth_states, self.depth_policy_norm, self.depth_policy_query, self.depth_policy_bias, masks
            )
            state_value = self._mix_depth(
                depth_states, self.depth_value_norm, self.depth_value_query, self.depth_value_bias, masks
            )
            return state_policy, state_value, final_state, masks
        return final_state, final_state, final_state, masks

    def _score_candidates(
        self,
        state: Tensor,
        state_masks: Tensor,
        candidate_action_tokens: Tensor,
        entity_reference_indices: Tensor,
        eligible_nobles: Tensor,
        decision_context: Tensor,
        layout: RowLayout,
        query_layout: RowLayout,
        query_owners: Tensor | None,
        actor: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Raw score, scorer input and hidden layer per packed candidate row. References
        gather per-role projections of state rows; a MAIN noble slot sums eligible
        nobles; a blind reservation reads its tier summary."""
        width = state.shape[-1]
        first, *rest = self.candidate_embedding
        role_weights = first.weight[:, CANDIDATE_WIDTH:].reshape(
            -1, CANDIDATE_REFERENCE_WIDTH, width
        )
        main_rows = layout.broadcast_index(decision_context[:, :1] > 0.5)
        # Float32 partial sums cannot overflow before cancelling.
        with _float32(state.device.type):
            grid = state.float()
            hidden = F.linear(
                candidate_action_tokens.float(),
                first.weight[:, :CANDIDATE_WIDTH],
                first.bias,
            )
            for role, (low, end) in enumerate(CANDIDATE_REFERENCE_SPANS):
                weight = role_weights[:, role]
                projected = F.linear(grid[:, low:end], weight)
                rows = projected.shape[1]
                table = torch.cat(
                    (
                        projected.reshape(-1, projected.shape[-1]),
                        F.linear(
                            self.candidate_null_references[role], weight
                        ).unsqueeze(0),
                    )
                )
                references = entity_reference_indices[:, role]
                offsets = layout.broadcast_index(
                    torch.arange(
                        0, state.shape[0] * rows, rows, device=state.device
                    ).unsqueeze(-1)
                ).squeeze(-1)
                lookup = table.index_select(
                    0,
                    torch.where(
                        references < 0,
                        table.shape[0] - 1,
                        offsets + references - _REFERENCE_BASES[role],
                    ),
                )
                if role == NOBLE_REFERENCE_COLUMN:
                    if (low, rows) != (NOBLE_ROW_BASE, VISIBLE_NOBLE_COUNT):
                        raise AssertionError("noble reference span moved")
                    routed = layout.broadcast(
                        projected.reshape(projected.shape[0], -1)
                    ).view(-1, rows, projected.shape[-1])
                    eligible = eligible_nobles.to(routed.dtype)
                    # MAIN noble reference is null.
                    lookup = torch.where(
                        main_rows & eligible_nobles.any(dim=-1, keepdim=True),
                        torch.einsum("rn,rnw->rw", eligible, routed),
                        lookup,
                    )
                hidden = hidden + lookup
        candidates = hidden
        for module in rest:
            candidates = module(candidates)
        attention = self.policy_cross_attention
        keys = self.policy_state_norm(state)
        kv = attention.project_state(keys, with_query=False)
        key_masks = state_masks
        if query_owners is not None:
            kv = kv.index_select(0, query_owners)
            key_masks = key_masks.index_select(0, query_owners)
        key_rows, value_rows = kv.split(attention.key.out_features, dim=-1)
        attended = query_layout.unpad(
            attention.attend(
                query_layout.pad(attention.query(self.policy_query_norm(candidates))),
                key_rows,
                value_rows,
                key_masks,
            )
        )
        return self._policy_scores(candidates, attended, layout, actor)

    def _policy_scores(
        self, candidates: Tensor, attended: Tensor, layout: RowLayout | None = None,
        actor: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        attention = self.policy_cross_attention
        if self.use_policy_gate or self.action_context_heads is not None:
            gate = torch.sigmoid(self.policy_cross_gate(self.policy_query_norm(candidates)))
            attended = attention.output(attended * gate)
        else:
            attended = attention.output(attended)
        if self.action_context_heads is not None:
            summary = layout.broadcast(self._action_set(candidates + attended, layout, actor))
            joined = torch.cat((candidates, summary), dim=-1)
            candidates = candidates + torch.sigmoid(self.action_set_gate(joined)) * self.action_set_update(joined)
        scorer_input = torch.cat((candidates, attended), dim=-1)
        norm, hidden_layer, activation, output = self.policy_scorer
        hidden = activation(hidden_layer(norm(scorer_input)))
        return output(hidden).squeeze(-1), scorer_input, hidden

    def _action_set(self, rows: Tensor, layout: RowLayout, actor: Tensor) -> Tensor:
        """`[batch, width]` actor-conditioned per-head summary of legal candidates."""
        heads = self.action_context_heads
        count, width = rows.shape
        normalized = self.action_set_norm(rows)
        keys, values = self.action_set_key(normalized), self.action_set_value(normalized)
        query = layout.broadcast(self.action_set_query + self.action_set_actor(actor))
        with _float32(rows.device.type):
            scores = (keys.float() * query.float()).reshape(count, heads, -1).sum(-1)
            scores = scores * (width // heads) ** -0.5
            weights = layout.unpad(torch.softmax(layout.pad(scores, MASKED_LOGIT), dim=1))
            weighted = (values.float().reshape(count, heads, -1) * weights.unsqueeze(-1)).reshape(count, width)
            pooled = layout.sum_rows(weighted)
        return self.action_set_output(pooled)

    def _seats(self, entity_tokens: Tensor, entities: RowLayout | Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        if isinstance(entities, Tensor):
            actor_mask = (entity_tokens[..., PLAYER_KIND_COLUMN] > 0.5) & (
                entity_tokens[..., ACTOR_SEAT_COLUMN] > 0.5
            ) & entities
            opponents = (entity_tokens[..., PLAYER_KIND_COLUMN] > 0.5) & ~(
                entity_tokens[..., ACTOR_SEAT_COLUMN] > 0.5
            ) & entities
            return (state * actor_mask.unsqueeze(-1).to(state.dtype)).sum(dim=1), opponents
        actor = self._actor_rows(entity_tokens)
        players = (entity_tokens[..., PLAYER_KIND_COLUMN] > 0.5).to(actor.dtype)
        actor_grid = entities.pad(actor.unsqueeze(-1))
        opponents = entities.pad((players - actor).unsqueeze(-1)).squeeze(-1) > 0.5
        return (state * actor_grid.to(state.dtype)).sum(dim=1), opponents

    def _state_seat_features(
        self, state: Tensor, state_masks: Tensor, entity_tokens: Tensor, entities: RowLayout | Tensor
    ) -> Tensor:
        """Multi-query state readout + actor seat + attention-pooled opponent summary (any seat count)."""
        actor, opponents = self._seats(entity_tokens, entities, state)
        normalized = self.value_state_norm(state)
        queries = (
            self.value_query.reshape(1, -1)
            if self.value_seat_queries == 1
            else torch.cat((self.value_query.reshape(1, -1), self.value_state_queries), dim=0)
        )
        reads = self.value_cross_attention.read_many(queries, normalized, state_masks).flatten(1)
        seats = self.value_seat_norm(state)
        with _float32(state.device.type):
            scores = torch.matmul(seats.float(), self.value_opponent_query.float()) * state.shape[-1] ** -0.5
            masked = torch.where(opponents, scores, MASKED_LOGIT)
            weights = torch.exp(masked - masked.amax(dim=1, keepdim=True)) * opponents.to(masked.dtype)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1.0e-12)
            pooled = torch.matmul(weights.unsqueeze(1), seats.float()).squeeze(1)
            return torch.cat((reads.float(), self.value_seat_norm(actor).float(), pooled), dim=-1)

    def _state_value(
        self, state: Tensor, state_masks: Tensor, entity_tokens: Tensor, entities: RowLayout | Tensor
    ) -> Tensor:
        if self.value_seat_queries is not None:
            return self.value_head(self._state_seat_features(state, state_masks, entity_tokens, entities))
        return self.value_head(self._value_readout(state, state_masks))

    def _seat_readout(self, state: Tensor, state_masks: Tensor, actor: Tensor, opponents: Tensor) -> Tensor:
        """`heads` queries, the actor row and an opponent pool (any seat count)."""
        attention = self.value_cross_attention
        normalized = self.value_state_norm(state)
        queries = (self.value_query.reshape(-1), *self.value_state_queries)
        reads = [attention.output(attention.read(query, normalized, state_masks)) for query in queries]
        seats = self.value_seat_norm(state)
        with _float32(state.device.type):
            scores = torch.matmul(seats.float(), self.value_opponent_query.float()) * state.shape[-1] ** -0.5
            weights = torch.softmax(torch.where(opponents, scores, float("-inf")), dim=1)
            pooled = torch.matmul(weights.unsqueeze(1), seats.float()).squeeze(1)
        return self.value_readout_merge(
            torch.cat((*reads, self.value_seat_norm(actor), pooled.to(actor.dtype)), dim=-1))

    def _policy_value(
        self,
        entity_tokens: Tensor,
        candidate_action_tokens: Tensor,
        entity_reference_indices: Tensor,
        decision_context: Tensor,
        eligible_nobles: Tensor,
        *,
        candidates: RowLayout,
        entities: RowLayout | Tensor,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        query_layout: RowLayout,
        query_owners: Tensor | None,
        rows: bool = False,
    ) -> tuple[Tensor, ...]:
        actor = opponents = None
        if isinstance(entities, Tensor):
            # Dense native grid: avoid a host NonZero round trip.
            state_masks = entities
            tokens = entity_tokens.masked_fill(~state_masks.unsqueeze(-1), 0.0)
            grid, pool_cache = self._embed_grid(
                tokens, unknown_cards, pool_card_tokens, decision_context, return_pool=True
            )
            flat = grid.flatten(0, 1)
            need_depth = self.use_depth_readout or (self.use_depth_attention and len(self.state_blocks) > 1)
            depth_states = [grid] if need_depth else None
            players_slice = slice(PLAYER_ROW_BASE, PLAYER_ROW_BASE + PLAYER_COUNT)
            v0 = None
            for layer, block in enumerate(self.state_blocks):
                if self.use_depth_attention and layer > 0:
                    mixed = self._mix_depth(
                        depth_states,
                        self.depth_block_norms[layer - 1],
                        self.depth_block_queries[layer - 1],
                        self.depth_block_biases[layer - 1],
                        state_masks,
                    )
                    flat = mixed.flatten(0, 1)
                if self.use_value_residual and layer == 0:
                    flat, v0 = block(flat, None, state_masks, return_v=True)
                else:
                    flat = block(flat, None, state_masks, v0=v0)
                if layer == 0 and pool_cache is not None:
                    keys, vals, tier_q, tier_masks = pool_cache
                    cur = flat.reshape_as(grid)
                    seat_delta = self._pool_seat_multihead(keys, vals, tier_q, tier_masks, cur[:, players_slice])
                    cur = torch.cat((
                        cur[:, :players_slice.start],
                        cur[:, players_slice] + seat_delta,
                        cur[:, players_slice.stop:],
                    ), dim=1)
                    flat = cur.flatten(0, 1)
                if depth_states is not None:
                    depth_states.append(flat.reshape_as(grid))
            state_final = flat.reshape_as(grid).masked_fill(~state_masks.unsqueeze(-1), 0.0)
            if self.use_depth_readout:
                state_policy = self._mix_depth(
                    depth_states, self.depth_policy_norm, self.depth_policy_query, self.depth_policy_bias, state_masks
                )
                state_value = self._mix_depth(
                    depth_states, self.depth_value_norm, self.depth_value_query, self.depth_value_bias, state_masks
                )
            else:
                state_policy = state_value = state_final
        else:
            state_policy, state_value, state_final, state_masks = self._encode_state(
                entity_tokens, entities, unknown_cards, pool_card_tokens, decision_context,
                keep_grid=query_owners is None and not self.training,
            )
            if self.action_context_heads is not None:
                actor, opponents = self._seats(entity_tokens, entities, state_value)
        scores, scorer_input, hidden = self._score_candidates(
            state_policy,
            state_masks,
            candidate_action_tokens,
            entity_reference_indices,
            eligible_nobles,
            decision_context,
            candidates,
            query_layout,
            query_owners,
            actor,
        )
        policy = candidates.logits(scores)
        if self.value_pool_heads is None:
            if actor is not None:
                wdl = self.value_head(self._seat_readout(state_value, state_masks, actor, opponents))
            else:
                wdl = self._state_value(state_value, state_masks, entity_tokens, entities)
        else:
            readout = (self._value_readout(state_value, state_masks) if actor is None
                       else self._seat_readout(state_value, state_masks, actor, opponents))
            wdl = self._pool_value(readout, scorer_input, hidden, candidates)
        if rows:
            return policy, wdl, state_final, state_masks, scorer_input[:, : state_final.shape[-1]], hidden
        return policy, wdl

    def _pool_value(
        self, readout: Tensor, scorer_input: Tensor, hidden: Tensor, candidates: RowLayout
    ) -> Tensor:
        """Per-head softmax over legal candidates weights its pooled features."""
        heads = self.value_pool_heads
        rows = scorer_input.shape[0]
        features = self.value_pool_mlp(scorer_input.float())
        with _float32(readout.device.type):
            scores = self.value_pool_scorer(hidden.detach().float()).float()
            weights = candidates.unpad(
                torch.softmax(candidates.pad(scores, MASKED_LOGIT), dim=1)
            )
            weighted = (
                features.float().reshape(rows, heads, -1) * weights.unsqueeze(-1)
            ).reshape(rows, -1)
            pooled = candidates.sum_rows(weighted)
        return self.value_pool_head(torch.cat((readout.float(), pooled), dim=-1))

    def value_packed(
        self,
        entity_tokens: Tensor,
        entity_pad_index: Tensor,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        decision_context: Tensor,
    ) -> Tensor:
        """State-readout WDL logits; no candidates or policy."""
        if self.value_pool_heads is not None or self.action_context_heads is not None:
            raise ValueError("the candidate-pool or action-context value readout needs the candidates")
        entities = RowLayout(decision_context.shape[0], ENTITY_COUNT, entity_pad_index)
        _, state_value, _, masks = self._encode_state(
            entity_tokens, entities, unknown_cards, pool_card_tokens, decision_context
        )
        return self._state_value(state_value, masks, entity_tokens, entities)

    def _value_readout(self, state: Tensor, state_masks: Tensor) -> Tensor:
        # `state` is already the padded grid.
        attention = self.value_cross_attention
        attended = attention.read(
            self.value_query.reshape(-1), self.value_state_norm(state), state_masks
        )
        return attention.output(attended)

    def forward(
        self,
        entity_tokens: Tensor,
        entity_masks: Tensor,
        candidate_action_tokens: Tensor,
        entity_reference_indices: Tensor,
        action_masks: Tensor,
        decision_context: Tensor,
        eligible_nobles: Tensor,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Dense `sml-eat-onnx-interface-v4` entry: candidates padded to `K`."""
        batch_size, width = action_masks.shape
        candidate_pad_index = torch.nonzero(action_masks.reshape(-1)).squeeze(-1)
        candidates = RowLayout(batch_size, width, candidate_pad_index)
        entities = entity_masks
        if self.training or self.variants is not None or self.action_context_heads is not None:
            entity_index = torch.nonzero(entity_masks.reshape(-1)).squeeze(-1)
            entities = RowLayout(batch_size, ENTITY_COUNT, entity_index)
            entity_tokens = entity_tokens.flatten(0, 1).index_select(0, entity_index)
        return self._policy_value(
            entity_tokens,
            candidate_action_tokens.flatten(0, 1).index_select(0, candidate_pad_index),
            entity_reference_indices.flatten(0, 1).index_select(0, candidate_pad_index),
            decision_context,
            eligible_nobles.flatten(0, 1).index_select(0, candidate_pad_index),
            candidates=candidates, entities=entities, unknown_cards=unknown_cards,
            pool_card_tokens=pool_card_tokens, query_layout=candidates, query_owners=None,
        )

    def forward_packed(
        self,
        entity_tokens: Tensor,
        entity_pad_index: Tensor,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        candidate_action_tokens: Tensor,
        entity_reference_indices: Tensor,
        candidate_pad_index: Tensor,
        action_masks: Tensor,
        decision_context: Tensor,
        eligible_nobles: Tensor,
        *,
        query_chunk: int | None = POLICY_QUERY_CHUNK,
        rows: bool = False,
    ) -> tuple[Tensor, ...]:
        """Packed entry; pad indices place rows. Policy queries pad to
        `query_chunk`-wide single-decision chunks (`None`: full grid). `rows` adds
        training-only state grid, mask, candidate rows and the policy scorer's hidden layer."""
        batch_size, width = action_masks.shape
        # Contiguous chunks: reduce without padding to the largest legal set (ONNX
        # pads).
        lengths = (
            action_masks.sum(dim=1) if query_chunk is not None and action_masks.is_cuda else None
        )
        candidates = RowLayout(batch_size, width, candidate_pad_index, lengths=lengths)
        query_layout, query_owners = (
            (candidates, None)
            if query_chunk is None
            else candidates.chunks(query_chunk)
        )
        return self._policy_value(
            entity_tokens,
            candidate_action_tokens,
            entity_reference_indices,
            decision_context,
            eligible_nobles,
            candidates=candidates,
            entities=RowLayout(batch_size, ENTITY_COUNT, entity_pad_index),
            unknown_cards=unknown_cards,
            pool_card_tokens=pool_card_tokens,
            query_layout=query_layout,
            query_owners=query_owners,
            rows=rows,
        )


def build_eat_model(
    config: Mapping[str, Any], parameter_seed: int
) -> EatPolicyValueModel:
    if isinstance(parameter_seed, bool) or not isinstance(parameter_seed, int):
        raise TypeError("parameter_seed must be a uint64")
    if not 0 <= parameter_seed < 1 << 64:
        raise ValueError("parameter_seed must be a uint64")
    resolved = resolve_eat_model_config(config)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(parameter_seed)
        return EatPolicyValueModel(resolved)


def load_eat_state(
    config: Mapping[str, Any],
    state: Mapping[str, Tensor],
    *,
    device: str | torch.device = "cpu",
) -> EatPolicyValueModel:
    """Instantiate directly from `state` without random parameter initialization."""
    with torch.device("meta"):
        model = EatPolicyValueModel(config)
    model.to_empty(device=device)
    model.load_state_dict(state, strict=True)
    return model


def save_eat_checkpoint(path: str | Path, model: EatPolicyValueModel) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_contract": EAT_CHECKPOINT_CONTRACT,
        "model_config": dict(model.config),
        "interface": eat_interface(),
        "model_state": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
    }
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=f".{destination.name}.", delete=False
    ) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def load_eat_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> EatPolicyValueModel:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping) or set(payload) != {
        "checkpoint_contract",
        "model_config",
        "interface",
        "model_state",
    }:
        raise ValueError("EAT checkpoint fields do not match the contract")
    if payload["checkpoint_contract"] != EAT_CHECKPOINT_CONTRACT:
        raise ValueError("unsupported EAT checkpoint contract")
    if payload["interface"] != eat_interface():
        raise ValueError("EAT checkpoint semantic interface is incompatible")
    return load_eat_state(payload["model_config"], payload["model_state"], device=map_location)


__all__ = [
    "EatPolicyValueModel",
    "EatTensorBatch",
    "build_eat_model",
    "load_eat_checkpoint",
    "load_eat_state",
    "save_eat_checkpoint",
]
