"""Deployment views of the trained network over native feature grids."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from splendor_ai.eat.layout import (
    CANDIDATE_REFERENCE_SPANS, CANDIDATE_WIDTH, NOBLE_REFERENCE_COLUMN,
    PLAYER_COUNT, PLAYER_ROW_BASE,
)
from splendor_ai.eat.rows import MASKED_LOGIT, RowLayout


class DenseGraph(nn.Module):
    bind_pool_values = False

    def __init__(self, model):
        super().__init__()
        if model.variants is not None or model.action_context_heads is not None:
            raise ValueError('this export does not support structural variants or action context')
        self.model = model
        self.config = model.config

    def _candidate_input(self, state, tokens, references, eligible, context):
        m = self.model
        first = m.candidate_embedding[0]
        hidden = F.linear(tokens, first.weight[:, :CANDIDATE_WIDTH], first.bias)
        weights = first.weight[:, CANDIDATE_WIDTH:].reshape(first.out_features, len(CANDIDATE_REFERENCE_SPANS), -1)
        for role, (low, end) in enumerate(CANDIDATE_REFERENCE_SPANS):
            # Never expand to [B,K,nobles,width].
            select = references[..., role:role + 1] == torch.arange(low, end, device=state.device)
            if role == NOBLE_REFERENCE_COLUMN:
                main = context[:, None, :1] > 0.5
                select = (main & eligible) | (~main & select)
            weight = weights[:, role]
            routing = select.to(state.dtype)
            routed = routing @ F.linear(state[:, low:end], weight)
            hidden = hidden + torch.where(routing.amax(dim=-1, keepdim=True) > 0, routed,
                                          F.linear(m.candidate_null_references[role], weight))
        return hidden

    def _state_block(self, block, state, mask, v0=None, *, return_v: bool = False):
        attn = block.attention
        norm = block.attention_norm(state)
        q, k, v = attn.project_state(norm, with_query=True).split(attn.query.out_features, dim=-1)
        if block.value_residual_gate is not None and v0 is not None:
            gate = torch.sigmoid(block.value_residual_gate).to(v.dtype)
            v = v + gate * (v0.to(v.dtype) - v)
        updated = block._update(state, norm, attn.attend_grid(q, k, v, mask))
        return (updated, v) if return_v else updated

    def _encode(self, entity_tokens, entity_masks, unknown_cards, pool_card_tokens, decision_context):
        m = self.model
        tokens = torch.where(entity_masks.unsqueeze(-1), entity_tokens, 0.)
        state, pool_cache = m._embed_grid(
            tokens, unknown_cards, pool_card_tokens, decision_context,
            bind_values=self.bind_pool_values, return_pool=True,
        )
        need_depth = m.use_depth_readout or (m.use_depth_attention and len(m.state_blocks) > 1)
        depth_states = [state] if need_depth else None
        players_slice = slice(PLAYER_ROW_BASE, PLAYER_ROW_BASE + PLAYER_COUNT)
        v0 = None
        for layer, block in enumerate(m.state_blocks):
            if m.use_depth_attention and layer > 0:
                state = m._mix_depth(
                    depth_states,
                    m.depth_block_norms[layer - 1],
                    m.depth_block_queries[layer - 1],
                    m.depth_block_biases[layer - 1],
                    entity_masks,
                )
            if m.use_value_residual and layer == 0:
                state, v0 = self._state_block(block, state, entity_masks, return_v=True)
            else:
                state = self._state_block(block, state, entity_masks, v0=v0)
            if layer == 0 and pool_cache is not None:
                keys, vals, tier_q, tier_masks = pool_cache
                seat_delta = m._pool_seat_multihead(
                    keys, vals, tier_q, tier_masks, state[:, players_slice], bind_values=self.bind_pool_values
                )
                state = torch.cat((
                    state[:, :players_slice.start],
                    state[:, players_slice] + seat_delta,
                    state[:, players_slice.stop:],
                ), dim=1)
            if depth_states is not None:
                depth_states.append(state)
        state_final = torch.where(entity_masks.unsqueeze(-1), state, 0.)
        if m.use_depth_readout:
            state_policy = m._mix_depth(
                depth_states, m.depth_policy_norm, m.depth_policy_query, m.depth_policy_bias, entity_masks
            )
            state_value = m._mix_depth(
                depth_states, m.depth_value_norm, m.depth_value_query, m.depth_value_bias, entity_masks
            )
            return state_policy, state_value
        return state_final, state_final

    def forward(self, entity_tokens, entity_masks, candidate_action_tokens, entity_reference_indices,
                action_masks, decision_context, eligible_nobles, unknown_cards, pool_card_tokens):
        state_policy, state_value = self._encode(
            entity_tokens, entity_masks, unknown_cards, pool_card_tokens, decision_context
        )
        tokens = torch.where(action_masks.unsqueeze(-1), candidate_action_tokens, 0.)
        inputs = self._candidate_input(state_policy, tokens, entity_reference_indices, eligible_nobles, decision_context)
        return self._heads(state_policy, state_value, entity_tokens, entity_masks, inputs, action_masks)

    def _heads(self, state_policy, state_value, entity_tokens, entity_masks, inputs, action_masks):
        m = self.model
        _, activation, output = m.candidate_embedding
        candidates = output(activation(inputs))
        attn = m.policy_cross_attention
        k, v = attn.project_state(m.policy_state_norm(state_policy), with_query=False).split(attn.key.out_features, dim=-1)
        attended = attn.attend_grid(attn.query(m.policy_query_norm(candidates)), k, v, entity_masks)
        scores, features, hidden = m._policy_scores(candidates, attended)
        policy_logits = torch.where(action_masks, scores, MASKED_LOGIT)
        if m.value_pool_heads is None:
            return policy_logits, m._state_value(state_value, entity_masks, entity_tokens, entity_masks)
        logits = m.value_pool_scorer(hidden)
        weights = torch.where(action_masks.unsqueeze(-1), logits, MASKED_LOGIT).softmax(dim=1)
        features = m.value_pool_mlp(features).reshape(*weights.shape, -1)
        pooled = (features * weights.unsqueeze(-1)).sum(dim=1).flatten(1)
        readout = m._value_readout(state_value, entity_masks)
        return policy_logits, m.value_pool_head(torch.cat((readout, pooled), dim=-1))


class CudaGraph(DenseGraph):
    """Native ORT deployment; compacts candidates only when packed."""

    bind_pool_values = True

    def __init__(self, model, *, packed: bool):
        # Strict graph and parity oracle keep original weights.
        super().__init__(deepcopy(model))
        self.packed = packed
        for index, block in enumerate(self.model.state_blocks):
            # Its rounding error reaches every residual and the WDL.
            if index:
                block.attention.half()
            block.feed_forward.half()
            if block.attention_gate is not None:
                block.attention_gate.half()
        m = self.model
        m.candidate_embedding[2].half()
        m.policy_query_norm.half()
        m.policy_cross_attention.half()
        if m.use_policy_gate:
            m.policy_cross_gate.half()

    def forward(self, entity_tokens, entity_masks, candidate_action_tokens, entity_reference_indices,
                action_masks, decision_context, eligible_nobles, unknown_cards, pool_card_tokens):
        if not self.packed:
            return super().forward(entity_tokens, entity_masks, candidate_action_tokens,
                                   entity_reference_indices, action_masks, decision_context,
                                   eligible_nobles, unknown_cards, pool_card_tokens)
        state_policy, state_value = self._encode(
            entity_tokens, entity_masks, unknown_cards, pool_card_tokens, decision_context
        )
        layout = RowLayout(*action_masks.shape, torch.nonzero(action_masks.flatten()).squeeze(-1))
        rows = self._packed_candidate_input(
            state_policy, candidate_action_tokens, entity_reference_indices, eligible_nobles, decision_context, layout)
        return self._heads(state_policy, state_value, entity_tokens, entity_masks, rows, action_masks, layout)

    def _packed_candidate_input(self, state, tokens, references, eligible, context, layout):
        """`_candidate_input` of the legal candidates alone, in packed order. Each role projects
        its entities once per decision; a candidate gathers the row it references (a noble
        choice the nobles it may attract) instead of routing every padded slot."""
        m = self.model
        indices = layout.pad_index
        batch = layout._rows()
        first = m.candidate_embedding[0]
        hidden = F.linear(tokens.flatten(0, 1).index_select(0, indices), first.weight[:, :CANDIDATE_WIDTH],
                          first.bias)
        references = references.flatten(0, 1).index_select(0, indices)
        weights = first.weight[:, CANDIDATE_WIDTH:].reshape(first.out_features, len(CANDIDATE_REFERENCE_SPANS), -1)
        for role, (low, end) in enumerate(CANDIDATE_REFERENCE_SPANS):
            weight = weights[:, role]
            span = end - low
            projected = F.linear(state[:, low:end], weight).flatten(0, 1)
            reference = references[:, role]
            if role == NOBLE_REFERENCE_COLUMN:
                main = (context[:, :1] > 0.5).index_select(0, batch)
                choices = (main & eligible.flatten(0, 1).index_select(0, indices)) | (
                    ~main & (reference.unsqueeze(-1) == torch.arange(low, end, device=state.device)))
                routing = choices.to(state.dtype)
                routed = routing[:, :1] * projected.index_select(0, batch * span)
                for slot in range(1, span):
                    routed = routed + routing[:, slot:slot + 1] * projected.index_select(0, batch * span + slot)
                present = choices.any(dim=-1, keepdim=True)
            else:
                present = ((reference >= low) & (reference < end)).unsqueeze(-1)
                routed = projected.index_select(0, batch * span + (reference - low).clamp(0, span - 1))
            hidden = hidden + torch.where(present, routed, F.linear(m.candidate_null_references[role], weight))
        return hidden

    def _heads(self, state_policy, state_value, entity_tokens, mask, rows, legal, layout=None):
        m = self.model
        width = state_policy.shape[-1]
        if layout is None:
            rows = rows.flatten(0, 1)

        _, activation, embedding = m.candidate_embedding
        candidates = embedding(activation(rows.half()))
        attn = m.policy_cross_attention
        q_norm = m.policy_query_norm(candidates)
        q = attn.query(q_norm)
        q = layout.pad(q) if layout is not None else q.reshape(*legal.shape, width)
        kv = attn.project_state(m.policy_state_norm(state_policy).flatten(0, 1).half(), with_query=False)
        k, v = kv.reshape(*mask.shape, 2 * width).split(width, dim=-1)
        attended = self._policy_attention(attn, q, k, v, mask)
        attended = layout.unpad(attended) if layout is not None else attended.flatten(0, 1)
        if m.use_policy_gate:
            attended = attended * torch.sigmoid(m.policy_cross_gate(q_norm))
        features = torch.cat((candidates, attn.output(attended)), dim=-1)

        pn, pp, gelu, policy = m.policy_scorer
        normalized = F.layer_norm(features, pn.normalized_shape, eps=pn.eps)
        if m.value_pool_heads is None:
            weight = (pp.weight * pn.weight).half()
            bias = (pp.bias + pp.weight @ pn.bias).half()
            policy_hidden = gelu(F.linear(normalized, weight, bias)).float()
            scores = policy(policy_hidden)
            scores = layout.pad(scores).squeeze(-1) if layout is not None else scores.reshape(*legal.shape)
            policy_logits = torch.where(legal, scores, MASKED_LOGIT)
            return policy_logits, m._state_value(state_value, mask, entity_tokens, mask)

        vn, vp, _, output = m.value_pool_mlp
        weight = torch.cat((pp.weight * pn.weight, vp.weight * vn.weight)).half()
        bias = torch.cat((pp.bias + pp.weight @ pn.bias, vp.bias + vp.weight @ vn.bias)).half()
        policy_hidden, values = gelu(F.linear(normalized, weight, bias)).float().split(width, dim=-1)
        scorer = m.value_pool_scorer
        scores = F.linear(policy_hidden, torch.cat((policy.weight, scorer.weight)),
                          torch.cat((policy.bias, scorer.bias)))
        if layout is not None:
            scores, values = layout.pad(scores), layout.pad(values)
        else:
            scores = scores.reshape(*legal.shape, -1)
            values = values.reshape(*legal.shape, width)
        policy_logits = torch.where(legal, scores[..., 0], MASKED_LOGIT)
        weights = torch.where(legal.unsqueeze(-1), scores[..., 1:], MASKED_LOGIT).softmax(dim=1)
        # Head weights sum to one: project after pooling.
        pooled = weights.transpose(1, 2) @ values
        heads = m.value_pool_heads
        matrix = output.weight.reshape(heads, -1, output.in_features)
        projected = pooled.transpose(0, 1) @ matrix.transpose(1, 2)
        pooled = projected.transpose(0, 1).flatten(1) + output.bias
        readout = m._value_readout(state_value, mask)
        return policy_logits, m.value_pool_head(torch.cat((readout, pooled), dim=-1))

    def _state_block(self, block, state, mask, v0=None, *, return_v: bool = False):
        a = block.attention
        norm = block.attention_norm(state)
        source = norm.to(a.query.weight.dtype)
        v_out = None
        if self.model.use_value_residual:
            width = a.query.out_features
            qkv = a.project_state(source.flatten(0, 1), with_query=True).reshape(*state.shape[:2], 3 * width)
            q, k, v = qkv.split(width, dim=-1)
            if block.value_residual_gate is not None and v0 is not None:
                gate = torch.sigmoid(block.value_residual_gate).to(v.dtype)
                v = v + gate * (v0.to(v.dtype) - v)
            if return_v:
                v_out = v
            attended = self._policy_attention(a, q, k, v, mask)
        else:
            qkv = (a.query, a.key, a.value)
            attended = torch.onnx.ops.symbolic(
                "com.microsoft::Attention",
                (source, torch.cat([p.weight for p in qkv]).T, torch.cat([p.bias for p in qkv]),
                 mask.to(torch.int32)),
                {"num_heads": a.heads}, dtype=source.dtype, shape=source.shape, version=1,
            )
        dtype = a.output.weight.dtype
        attended = attended.flatten(0, 1).to(dtype)
        if block.attention_gate is not None:
            gate = block.attention_gate(norm.flatten(0, 1).to(block.attention_gate.weight.dtype))
            attended = attended * gate.to(dtype).sigmoid()
        state = state + a.output(attended).reshape_as(state).to(state.dtype)
        ffn = block.feed_forward
        # Exports as Gemm with bias.
        rows = block.feed_forward_norm(state).flatten(0, 1).to(next(ffn.parameters()).dtype)
        update = ffn(rows).reshape_as(state)
        updated = state + update.to(state.dtype)
        return (updated, v_out) if return_v else updated

    def _policy_attention(self, attn, q, k, v, mask):
        return torch.onnx.ops.symbolic(
            "com.microsoft::MultiHeadAttention", (q, k, v, None, mask.to(torch.int32)),
            {"num_heads": attn.heads}, dtype=q.dtype, shape=q.shape, version=1,
        )
