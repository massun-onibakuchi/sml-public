"""Dense FP32 export: batch-local reference routing and fused state projections."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_SPANS, CANDIDATE_WIDTH, NOBLE_REFERENCE_COLUMN, TIER_COUNT, TIER_ROW_BASE,
)
from splendor_ai.eat.rows import MASKED_LOGIT


def _projections(rows, *layers):
    # The exporter folds the concatenation of checkpoint weights into one initializer.
    weights = torch.cat([layer.weight for layer in layers])
    biases = torch.cat([layer.bias for layer in layers])
    return F.linear(rows, weights, biases).split(layers[0].out_features, dim=-1)


def _attend(attention, q, k, v, key_mask):
    # Every decision has present state rows; no fully masked softmax needs SDPA's
    # generic NaN repair. Share the key mask across all queries and heads.
    query, keys, values = (attention._split(x) for x in (q, k, v))
    scores = (query @ keys.transpose(-2, -1)) * attention.head_width**-0.5
    weights = scores.masked_fill(~key_mask[:, None, None, :], float("-inf")).softmax(-1)
    return (weights @ values).transpose(1, 2).reshape(q.shape)


class DenseGraph(nn.Module):
    """Inference view of the candidate-pool network, sharing every trained parameter."""

    def __init__(self, model):
        super().__init__()
        if model.variants is not None or model.value_pool_heads is None:
            raise ValueError('dense inference needs the canonical candidate-pool trunk')
        self.model = model
        self.config = model.config

    def _candidates(self, state, tokens, references, eligible, context):
        m = self.model
        first, activation, output = m.candidate_embedding
        hidden = F.linear(tokens, first.weight[:, :CANDIDATE_WIDTH], first.bias)
        weights = first.weight[:, CANDIDATE_WIDTH:].reshape(first.out_features, len(CANDIDATE_REFERENCE_SPANS), -1)
        for role, (low, end) in enumerate(CANDIDATE_REFERENCE_SPANS):
            # Route K candidates against the small constant span for this role.
            # In particular, do not expand the noble table to [B,K,nobles,width].
            select = references[..., role:role + 1] == torch.arange(low, end, device=state.device)
            if role == NOBLE_REFERENCE_COLUMN:
                main = context[:, None, :1] > 0.5
                select = (main & eligible) | (~main & select)
            weight = weights[:, role]
            routed = select.to(state.dtype) @ F.linear(state[:, low:end], weight)
            hidden = hidden + torch.where(select.any(dim=-1, keepdim=True), routed,
                                          F.linear(m.candidate_null_references[role], weight))
        return output(activation(hidden))

    def forward(self, entity_tokens, entity_masks, candidate_action_tokens, entity_reference_indices,
                action_masks, decision_context, eligible_nobles, unknown_cards, pool_card_tokens):
        m = self.model
        # Work on [batch, rows, width] throughout; no flatten/expand round trips.
        state = m.entity_embedding(entity_tokens)
        tiers = slice(TIER_ROW_BASE, TIER_ROW_BASE + TIER_COUNT)
        state = torch.cat((state[:, :tiers.start],
                           state[:, tiers] + m._pool_unknown(unknown_cards, pool_card_tokens),
                           state[:, tiers.stop:]), dim=1)
        state = state + m.context_projection(decision_context).unsqueeze(1) * m._actor_rows(entity_tokens).unsqueeze(-1)
        for block in m.state_blocks:
            attn = block.attention
            norm = block.attention_norm(state)
            q, k, v = _projections(norm, attn.query, attn.key, attn.value)
            state = block._update(state, norm, _attend(attn, q, k, v, entity_masks))
        state = torch.where(entity_masks.unsqueeze(-1), state, 0.)
        tokens = torch.where(action_masks.unsqueeze(-1), candidate_action_tokens, 0.)
        candidates = self._candidates(state, tokens, entity_reference_indices, eligible_nobles, decision_context)
        attn = m.policy_cross_attention
        k, v = _projections(m.policy_state_norm(state), attn.key, attn.value)
        attended = _attend(attn, attn.query(m.policy_query_norm(candidates)), k, v, entity_masks)
        scores, features, hidden = m._policy_scores(candidates, attended)
        logits = m.value_pool_scorer(hidden)
        weights = torch.where(action_masks.unsqueeze(-1), logits, MASKED_LOGIT).softmax(dim=1)
        features = m.value_pool_mlp(features).reshape(*action_masks.shape, m.value_pool_heads, -1)
        pooled = (features * weights.unsqueeze(-1)).sum(dim=1).flatten(1)
        readout = m._value_readout(state, entity_masks)
        return (torch.where(action_masks, scores, MASKED_LOGIT),
                m.value_pool_head(torch.cat((readout, pooled), dim=-1)))
