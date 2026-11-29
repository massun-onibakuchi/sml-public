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
    CANDIDATE_REFERENCE_RANGES,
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
    EAT_CHECKPOINT_CONTRACT, REFERENCE_ARCHITECTURE,
    eat_interface, policy_law, resolve_eat_model_config, value_readout,
)


# The contiguous state-row span `[low, end)` each reference role may name; a reference
# value is an absolute entity row, so the span's first row is what zero would name.
_REFERENCE_SPANS = tuple(
    (
        min(first for (first, _), _ in ranges),
        max(end for (_, end), _ in ranges),
    )
    for ranges in CANDIDATE_REFERENCE_RANGES
)
_REFERENCE_BASES = tuple(low for low, _ in _REFERENCE_SPANS)
# Policy-attention query chunk of the packed entry: a training batch's widest
# decision (~180 candidates at batch 1,024 against a mean of 26) would otherwise
# pad every decision's queries to its width.
POLICY_QUERY_CHUNK = 16


@contextmanager
def _float32(device_type: str) -> Iterator[None]:
    """Suspend autocast so a folded sum of partial products stays in float32.

    Outside autocast (float32 training, ONNX export) this is a no-op.
    """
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
    # `[batch, cards]`: each catalog card's membership in the actor's unknown pool.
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
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)

    def _split(self, inputs: Tensor) -> Tensor:
        return inputs.reshape(
            inputs.shape[0], inputs.shape[1], self.heads, self.head_width
        ).transpose(1, 2)

    def attend(
        self,
        query: Tensor,
        keys: Tensor,
        values: Tensor,
        key_masks: Tensor,
        bias: Tensor | None = None,
    ) -> Tensor:
        """Attend already-projected grids; returns pre-output-projection values.

        `bias`, `[batch, heads, queries, keys]`, adds to every head's scores."""
        split_query, split_keys, split_values = (
            self._split(query), self._split(keys), self._split(values)
        )
        if bias is not None:
            # An additive bias runs the explicit kernel (the exporter cannot decompose the
            # fused one with an additive mask), in float32 under autocast: `MASKED_LOGIT`
            # overflows float16. No key row is ever fully masked.
            with _float32(query.device.type):
                scores = torch.matmul(split_query.float(), split_keys.float().transpose(-2, -1))
                scores = scores * self.head_width**-0.5 + bias.float()
                scores = torch.where(key_masks[:, None, None, :], scores, MASKED_LOGIT)
                attended = torch.matmul(
                    torch.softmax(scores, dim=-1), split_values.float()
                ).to(split_values.dtype)
        elif query.device.type == "mps":
            # The MPS fused kernel's backward returns NaN gradients for some masked
            # batches; the explicit softmax is exact on the same inputs, and no key
            # row is ever fully masked.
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
        """One shared unprojected `[width]` query over unprojected `[batch, rows, width]` keys.

        Equals `attend` over the projected query, keys and values for a query every
        decision shares, without projecting a key row: the key projection folds into the
        query, whose key bias adds one score to every row and cancels in the softmax, and
        the value projection follows pooling because each head's weights sum to one.
        """
        heads, head_width = self.heads, self.head_width
        width = keys.shape[-1]
        with _float32(keys.device.type):
            keys = keys.float()
            key_weight = self.key.weight.reshape(heads, head_width, width)
            folded = torch.matmul(
                self.query(query).reshape(heads, 1, head_width), key_weight
            ).reshape(heads, width)
            scores = torch.matmul(keys, folded.transpose(0, 1)) * head_width**-0.5
            # Absent rows are excluded outright, as SDPA's boolean mask does; the
            # three deck-tier rows are always present, so no row is fully masked.
            scores = torch.where(key_masks.unsqueeze(-1), scores, float("-inf"))
            pooled = torch.matmul(torch.softmax(scores, dim=1).transpose(1, 2), keys)
            value_weight = self.value.weight.reshape(heads, head_width, width)
            # One product per head over the whole batch: `[heads, batch, head_width]`.
            attended = torch.matmul(
                pooled.transpose(0, 1), value_weight.transpose(1, 2)
            )
            return (
                attended.transpose(0, 1).reshape(keys.shape[0], width) + self.value.bias
            )


class _SwiGLU(nn.Module):
    """`W2(silu(Wg x) * (Wv x))`, Shazeer's gated feed forward; `hidden` is its gate width."""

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
        # Gated attention (Qiu et al., 2025): a query-dependent elementwise sigmoid gate
        # on each head's attended values, before the output projection.
        self.attention_gate = nn.Linear(width, width) if attention_gate else None

    def forward(
        self, rows: Tensor, layout: RowLayout, masks: Tensor, bias: Tensor | None = None
    ) -> Tensor:
        """One block over packed `rows`, placed on the grid by `layout`.

        Every row-wise tensor — both norms, all four projections and the feed
        forward — sees exactly the rows it is given.  Only the attention kernel
        needs the padded `[batch, width]` grid, so under the packed layout the
        padding a decision's absent entity rows would add is confined to it.
        """
        normalized = self.attention_norm(rows)
        attention = self.attention
        attended = layout.unpad(
            attention.attend(
                layout.pad(attention.query(normalized)),
                layout.pad(attention.key(normalized)),
                layout.pad(attention.value(normalized)),
                masks,
                bias,
            )
        )
        return self._update(rows, normalized, attended)

    def _update(self, rows: Tensor, normalized: Tensor, attended: Tensor) -> Tensor:
        if self.attention_gate is not None:
            attended = attended * torch.sigmoid(self.attention_gate(normalized))
        state = rows + self.attention_dropout(self.attention.output(attended))
        return state + self.feed_forward(self.feed_forward_norm(state))


def _start_hidden_information_inert(weight: Tensor) -> None:
    """Start the entity projection with no direct response to concealment.

    The concealed flag's weight starts at zero, and pool size `U` and deck count `D` start
    with one shared weight (their average), so the projection reads `U + D` and has no
    coefficient on `H = U - D` at fixed `U + D`. Both columns stay separately trainable.
    Rows without concealed reserves (flag 0, `U = D`) give the flag no gradient and `U`,
    `D` identical ones, so a model fit only on such rows answers an own concealed reserve
    as the known card until blind play trains the flag and `H`.
    """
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
        # How the scores `forward` returns become the policy; the network is the same.
        self.policy_law = policy_law(resolved)
        # Reserve the slot so parameter order matches every published checkpoint's
        # positional optimizer state; the module is constructed after the trunk, which
        # fixes the RNG prefix every published seed's initialization was drawn from.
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
        self.state_blocks = nn.ModuleList(
            _TransformerBlock(
                width,
                heads,
                feed_forward_width,
                dropout,
                feed_forward=architecture["feed_forward"],
                attention_gate=architecture["attention_gate"],
            )
            for _ in range(resolved["state_layers"])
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
        self.value_pool_heads = None if pool is None else pool["heads"]
        if pool is None:
            self.value_head = nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, width),
                nn.GELU(),
                nn.Linear(width, 3),
            )
        else:
            # The candidate-pool readout: each head pools its slice of the candidates'
            # scorer features by its own softmax over the decision's legal candidates,
            # scored by a value-owned map of the policy scorer's hidden layer (read with
            # stop-gradient); the WDL head reads the pooled features beside the state
            # readout.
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
        # Construct phase routing after the trunk to preserve seeded initialization
        # and checkpoint parameter order. The zero projection starts inert.
        self.context_projection = nn.Linear(DECISION_CONTEXT_WIDTH, width, bias=False)
        nn.init.zeros_(self.context_projection.weight)
        # Structural variants register and draw after the reference modules, so a variant
        # shares the reference's parameter order and, seed for seed, its initial values.
        self.variants = None
        if (
            architecture["relation_bias"]
            or architecture["unknown_pool"] != REFERENCE_ARCHITECTURE["unknown_pool"]
        ):
            self.variants = StructuralVariants(
                architecture, width=width, heads=heads, layers=resolved["state_layers"]
            )

    def value_readout_parameters(self) -> Iterator[nn.Parameter]:
        """The WDL readout's own parameters: its learned query, the state normalization it
        reads through, its attention and the head (with the candidate-pool readout, its
        scorer, feature MLP and head). The trunk and candidate features it reads are
        shared with the policy and are not among them."""
        yield self.value_query
        modules = (self.value_state_norm, self.value_cross_attention)
        if self.value_pool_heads is None:
            modules += (self.value_head,)
        else:
            modules += (self.value_pool_scorer, self.value_pool_mlp, self.value_pool_head)
        for module in modules:
            yield from module.parameters()

    def _pool_unknown(self, unknown_cards: Tensor, pool_card_tokens: Tensor) -> Tensor:
        """The pooled composition of each tier's unknown cards, `[batch, tiers, width]`.

        Added to the tier's summary row, which carries the pool and deck counts
        itself; a tier without unknown cards contributes nothing.  A pool card's row is
        the same in every decision, so the embedding, normalization and score product
        run once per batch on the pool table; each decision only weights the table rows
        its `unknown_cards` names.  Pooling the normalized rows before the value
        projection and folding the key projection into the tier queries computes the
        same tokens from two narrow products rather than projecting every row twice.
        """
        normalized = self.deck_pool_norm(self.entity_embedding(pool_card_tokens))
        tier_queries = self.deck_queries.transpose(0, 1)
        folded_queries = torch.matmul(
            self.deck_pool_key.weight.transpose(0, 1), tier_queries
        )
        row_scores = torch.matmul(normalized, folded_queries) + torch.matmul(
            self.deck_pool_key.bias, tier_queries
        )
        card_tiers = (
            pool_card_tokens[:, TIER_COLUMN_BASE : TIER_COLUMN_BASE + TIER_COUNT] > 0.5
        )
        # `[batch, tiers, cards]`: the unknown cards of each tier.
        tier_masks = unknown_cards.unsqueeze(1) & card_tiers.transpose(0, 1).unsqueeze(0)
        scores = row_scores.transpose(0, 1) * normalized.shape[-1] ** -0.5
        # `MASKED_LOGIT` overflows float16 under autocast, so the scores widen first.
        scores = torch.where(tier_masks, scores.float().unsqueeze(0), MASKED_LOGIT)
        maximum = scores.amax(dim=-1, keepdim=True)
        weights = torch.exp(scores - maximum) * tier_masks.to(scores.dtype)
        denominator = weights.sum(dim=-1, keepdim=True)
        pooled = self.deck_pool_value(
            torch.matmul(weights / denominator.clamp_min(1.0e-12), normalized)
        )
        has_cards = tier_masks.any(dim=-1)
        return pooled * has_cards.unsqueeze(-1).to(pooled.dtype)

    def _actor_rows(self, entity_tokens: Tensor) -> Tensor:
        """Mask of the packed state rows holding the acting player, by its seat columns."""
        actor = (entity_tokens[..., PLAYER_KIND_COLUMN] > 0.5) & (
            entity_tokens[..., ACTOR_SEAT_COLUMN] > 0.5
        )
        return actor.to(entity_tokens.dtype)

    def _encode_state(
        self,
        entity_tokens: Tensor,
        entities: RowLayout,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        decision_context: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """The entity rows, with each tier summary carrying its pooled composition.

        The packed layout leaves each present row at its own slot, so the grid a
        candidate reference indexes is the extractor's; absent rows only drop out of
        the row-wise arithmetic.  The decision phase enters the actor's row before
        the state blocks.
        """
        embeddings = self.entity_embedding(entity_tokens)
        masks = entities.occupancy()
        pooled = self._pool_unknown(unknown_cards, pool_card_tokens)
        width = embeddings.shape[-1]
        batch = torch.arange(entities.batch_size, device=embeddings.device).unsqueeze(-1)
        # Tier summary `t` of decision `b` sits at state slot `b * rows + TIER_ROW_BASE + t`.
        composition = embeddings.new_zeros((entities.batch_size * ENTITY_COUNT, width))
        tier_slots = (
            batch * ENTITY_COUNT
            + TIER_ROW_BASE
            + torch.arange(TIER_COUNT, device=embeddings.device)
        ).reshape(-1)
        composition = composition.index_copy(0, tier_slots, pooled.reshape(-1, width))
        variants = self.variants
        if variants is not None:
            grid = entities.pad(entity_tokens) if variants.reads_grid else None
            players = variants.rows(self, embeddings, entities, unknown_cards, pool_card_tokens)
            if players is not None:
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
        for layer, block in enumerate(self.state_blocks):
            state = block(state, entities, masks, None if bias is None else bias[layer])
        return entities.pad(state), masks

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
    ) -> tuple[Tensor, Tensor, Tensor]:
        """One raw score per packed candidate row, MAIN and CLEANUP alike, with each row's
        scorer input (the candidate beside its attended state) and the scorer's hidden
        layer, which the candidate-pool value readout reads.

        Every candidate-shaped projection runs on candidate rows; only the
        attention kernel needs a padded grid: `query_layout` places the queries,
        and `query_owners`, when given, names the decision whose state rows each
        of its grid rows attends.

        Referenced entity rows enter through the encoded state, never as
        numbers; a null reference reads a learned per-role vector.  The first
        embedding layer is linear in each reference, so each role's slice of it
        projects the few state rows that role may name, once per decision, and
        candidates gather those projections instead of multiplying a copied row.
        A MAIN row's noble slot instead reads the sum of its eligible nobles'
        projected rows, or the null vector when none is eligible; a CLEANUP row
        reads its selected noble.  A blind reservation's target is its tier's
        summary row, the law of the card it draws, through the same gather as a
        card target.
        """
        width = state.shape[-1]
        first, *rest = self.candidate_embedding
        role_weights = first.weight[:, CANDIDATE_WIDTH:].reshape(
            -1, CANDIDATE_REFERENCE_WIDTH, width
        )
        main_rows = layout.broadcast_index(decision_context[:, :1] > 0.5)
        # The partial products sum in float32, as inside the fused product they
        # replace, so a mixed-precision term cannot overflow before cancelling.
        with _float32(state.device.type):
            grid = state.float()
            hidden = F.linear(
                candidate_action_tokens.float(),
                first.weight[:, :CANDIDATE_WIDTH],
                first.bias,
            )
            for role, (low, end) in enumerate(_REFERENCE_SPANS):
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
                    # A MAIN row's noble reference is always null, so an empty set
                    # keeps `lookup`, the null noble vector.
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
        key_rows, value_rows, key_masks = (
            attention.key(keys),
            attention.value(keys),
            state_masks,
        )
        if query_owners is not None:
            key_rows, value_rows, key_masks = (
                grid.index_select(0, query_owners)
                for grid in (key_rows, value_rows, key_masks)
            )
        attended = query_layout.unpad(
            attention.attend(
                query_layout.pad(attention.query(self.policy_query_norm(candidates))),
                key_rows,
                value_rows,
                key_masks,
            )
        )
        return self._policy_scores(candidates, attended)

    def _policy_scores(self, candidates: Tensor, attended: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        scorer_input = torch.cat((candidates, self.policy_cross_attention.output(attended)), dim=-1)
        norm, hidden_layer, activation, output = self.policy_scorer
        hidden = activation(hidden_layer(norm(scorer_input)))
        return output(hidden).squeeze(-1), scorer_input, hidden

    def _policy_value(
        self,
        entity_tokens: Tensor,
        candidate_action_tokens: Tensor,
        entity_reference_indices: Tensor,
        decision_context: Tensor,
        eligible_nobles: Tensor,
        *,
        candidates: RowLayout,
        entities: RowLayout,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        query_layout: RowLayout,
        query_owners: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        state, state_masks = self._encode_state(
            entity_tokens, entities, unknown_cards, pool_card_tokens, decision_context
        )
        scores, scorer_input, hidden = self._score_candidates(
            state,
            state_masks,
            candidate_action_tokens,
            entity_reference_indices,
            eligible_nobles,
            decision_context,
            candidates,
            query_layout,
            query_owners,
        )
        readout = self._value_readout(state, state_masks)
        if self.value_pool_heads is None:
            return candidates.logits(scores), self.value_head(readout)
        return candidates.logits(scores), self._pool_value(
            readout, scorer_input, hidden, candidates
        )

    def _pool_value(
        self, readout: Tensor, scorer_input: Tensor, hidden: Tensor, candidates: RowLayout
    ) -> Tensor:
        """Candidate-pool WDL logits: each head's softmax over the decision's legal
        candidates weights that head's slice of the candidates' pooled features.

        Scores, weights and the pooled sum stay in float32 under autocast; the padded
        grid makes every reduction a deterministic gather, and absent candidates take no
        weight, so padding and enumeration never change the WDL.
        """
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
            pooled = candidates.pad(weighted).sum(dim=1)
        return self.value_pool_head(torch.cat((readout.float(), pooled), dim=-1))

    def value_packed(
        self,
        entity_tokens: Tensor,
        entity_pad_index: Tensor,
        unknown_cards: Tensor,
        pool_card_tokens: Tensor,
        decision_context: Tensor,
    ) -> Tensor:
        """WDL logits without materializing candidates or evaluating the policy (the
        state readout only: the candidate-pool readout reads the candidates)."""
        if self.value_pool_heads is not None:
            raise ValueError("the candidate-pool value readout needs the candidates")
        entities = RowLayout(decision_context.shape[0], ENTITY_COUNT, entity_pad_index)
        state, masks = self._encode_state(
            entity_tokens, entities, unknown_cards, pool_card_tokens, decision_context
        )
        return self.value_head(self._value_readout(state, masks))

    def _value_readout(self, state: Tensor, state_masks: Tensor) -> Tensor:
        # One learned query reads the encoded state; the readout carries no
        # Transformer block of its own, so `state` is already the padded grid.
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
        """Dense `sml-eat-onnx-interface-v4` entry: candidates padded to `K`.

        Packs the present entity rows and legal candidates the masks select and
        runs the training computation on them, so the exported graph spends no
        row-wise arithmetic on absent entities or padded candidates.
        """
        batch_size, width = action_masks.shape
        candidate_pad_index = torch.nonzero(action_masks.reshape(-1)).squeeze(-1)
        entity_pad_index = torch.nonzero(entity_masks.reshape(-1)).squeeze(-1)
        return self.forward_packed(
            entity_tokens.reshape(-1, entity_tokens.shape[-1]).index_select(
                0, entity_pad_index
            ),
            entity_pad_index,
            unknown_cards,
            pool_card_tokens,
            candidate_action_tokens.reshape(batch_size * width, -1).index_select(
                0, candidate_pad_index
            ),
            entity_reference_indices.reshape(
                batch_size * width, CANDIDATE_REFERENCE_WIDTH
            ).index_select(0, candidate_pad_index),
            candidate_pad_index,
            action_masks,
            decision_context,
            eligible_nobles.reshape(batch_size * width, VISIBLE_NOBLE_COUNT).index_select(
                0, candidate_pad_index
            ),
            # Native chunks already group similar widths, so the batch grid is
            # tight; chunking pays off for the arbitrary widths of a training batch.
            query_chunk=None,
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
    ) -> tuple[Tensor, Tensor]:
        """Packed entry: candidate and entity rows packed, pad indices placing them.

        `entity_pad_index` carries the present entity rows at their own state slots
        (the tier summaries among them); `unknown_cards` names each decision's pool
        cards in the batch's `pool_card_tokens`.  The policy attention pads candidate
        queries into `query_chunk`-wide chunks of one decision each rather than to the
        widest decision; `None` pads them to the `[batch, width]` grid.
        """
        batch_size, width = action_masks.shape
        candidates = RowLayout(batch_size, width, candidate_pad_index)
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


def save_eat_checkpoint(path: str | Path, model: EatPolicyValueModel) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_contract": EAT_CHECKPOINT_CONTRACT,
        "model_config": resolve_eat_model_config(model.config),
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
    model = build_eat_model(payload["model_config"], 0)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.to(map_location)


__all__ = [
    "EatPolicyValueModel",
    "EatTensorBatch",
    "build_eat_model",
    "load_eat_checkpoint",
    "save_eat_checkpoint",
]
