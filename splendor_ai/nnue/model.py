"""NNUE-form networks in float form (docs/specs/nnue.md#fitting).

Inference tables are fixed linear maps (*folds*) of fitted parameters, exactly what the native
quantizers round. Folds are network state, so a trained model reopens without row tables.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import torch
import torch.nn.functional as F
from torch import nn

from splendor_ai.bindings import _cppsml as _native
from splendor_ai.nnue.config import resolve_nnue_model_config

# Fits int8 at the coarsest quantizer scale.
_TAIL_WEIGHT_LIMIT = 127.0 / 64.0
# ~Active rows per frame; initial scale.
_TYPICAL_ACTIVE_ROWS = 150
# ~Rows per choice; initial scale.
_TYPICAL_CHOICE_ROWS = 30


class _Fold(nn.Module):
    """`table[row_index[i]] += parameters[parameter_index[i]]`."""

    def __init__(self, rows: int, parameters: int, row_index: np.ndarray | torch.Tensor,
                 parameter_index: np.ndarray | torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("shape", torch.tensor([rows, parameters], dtype=torch.int64))
        self.register_buffer("row_index", torch.as_tensor(row_index, dtype=torch.int64))
        self.register_buffer("parameter_index", torch.as_tensor(parameter_index, dtype=torch.int64))
        self.rows, self.parameters = rows, parameters
        self._bag_plan: tuple[torch.device, torch.Tensor, torch.Tensor] | None = None

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._bag_plan = None
        super()._load_from_state_dict(*args, **kwargs)

    @classmethod
    def from_state(cls, state: Mapping[str, torch.Tensor], prefix: str) -> _Fold:
        rows, parameters = (int(value) for value in state[prefix + "shape"])
        return cls(rows, parameters, state[prefix + "row_index"], state[prefix + "parameter_index"])

    def fold(self, parameters: torch.Tensor) -> torch.Tensor:
        if parameters.ndim <= 2 and parameters.device.type != "mps":
            plan = self._bag_plan
            if plan is None or plan[0] != parameters.device:
                # Stable grouping keeps sum order and eliminates CUDA index_add atomics.
                rows, order = self.row_index.sort(stable=True)
                starts = torch.searchsorted(rows, torch.arange(self.rows, device=rows.device))
                plan = (parameters.device, self.parameter_index.index_select(0, order), starts)
                self._bag_plan = plan
            _, ordered_params, starts = plan
            if parameters.ndim == 1:
                return F.embedding_bag(
                    ordered_params, parameters.unsqueeze(1), starts, mode="sum"
                ).squeeze(1)
            return F.embedding_bag(ordered_params, parameters, starts, mode="sum")
        table = parameters.new_zeros(self.rows, *parameters.shape[1:])
        return table.index_add(0, self.row_index, parameters[self.parameter_index])


class _FoldBuilder:
    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.parameters = 0
        self._rows: list[np.ndarray] = []
        self._parameters: list[np.ndarray] = []

    def increments(self, rows: np.ndarray, group: np.ndarray) -> None:
        """A group's k-th row reads its first k rows' parameters."""
        if len(rows) == 0:
            return
        position = np.arange(len(rows))
        first = np.r_[True, group[1:] != group[:-1]]
        start = np.maximum.accumulate(np.where(first, position, 0))
        spans = position - start + 1
        self._rows.append(np.repeat(rows, spans))
        self._parameters.append(self.parameters + np.repeat(start, spans) + _ranges(spans))
        self.parameters += len(rows)

    def classes(self, rows: np.ndarray, key: np.ndarray) -> None:
        if len(rows) == 0:
            return
        _, inverse = np.unique(key, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        self._rows.append(rows)
        self._parameters.append(self.parameters + inverse)
        self.parameters += int(inverse.max()) + 1

    def free(self, rows: np.ndarray) -> None:
        self._rows.append(rows)
        self._parameters.append(self.parameters + np.arange(len(rows)))
        self.parameters += len(rows)

    def build(self) -> _Fold:
        empty = np.zeros(0, np.int64)
        return _Fold(self.rows, self.parameters, np.concatenate(self._rows or [empty]),
                     np.concatenate(self._parameters or [empty]))


def _ranges(spans: np.ndarray) -> np.ndarray:
    ends = np.cumsum(spans)
    return np.arange(int(ends[-1]) if len(ends) else 0) - np.repeat(ends - spans, spans)


def _column(table: pa.Table, name: str) -> np.ndarray:
    return table.column(name).to_numpy(zero_copy_only=False)


def _is(table: pa.Table, name: str) -> np.ndarray:
    return pc.equal(table.column("family"), name).to_numpy(zero_copy_only=False)


def _state_rows(builder: _FoldBuilder, table: pa.Table, offset: int = 0) -> None:
    """Counts are increments; a card relation row sums two attribute-class parameters;
    other rows are their own."""
    ordered = _column(table, "ordered").astype(bool)
    relation = _is(table, "card_relation")
    group = _column(table, "group")
    counts = np.nonzero(ordered)[0]
    builder.increments(offset + counts, group[counts])
    rows = np.nonzero(relation)[0]
    base = np.stack([_column(table, name)[rows].astype(np.int64)
                     for name in ("seat_offset", "zone", "value")], 1)
    for attributes in (("card_tier", "card_bonus"), ("card_prestige",)):
        key = np.concatenate([base] + [_column(table, name)[rows, None].astype(np.int64)
                                       for name in attributes], 1)
        builder.classes(offset + rows, key)
    builder.free(offset + np.nonzero(~ordered & ~relation)[0])


def _nnue_row_sharing(row_table: pa.Table) -> _Fold:
    builder = _FoldBuilder(row_table.num_rows)
    _state_rows(builder, row_table)
    return builder.build()


def _nnue_choice_sharing(row_table: pa.Table, choice_row_table: pa.Table) -> _Fold:
    """State rows as `_nnue_row_sharing`; ordered identity counts are increments."""
    state = row_table.num_rows
    builder = _FoldBuilder(state + choice_row_table.num_rows)
    _state_rows(builder, row_table)
    ordered = _column(choice_row_table, "ordered").astype(bool)
    counts = np.nonzero(ordered)[0]
    builder.increments(state + counts, _column(choice_row_table, "group")[counts])
    builder.free(state + np.nonzero(~ordered)[0])
    return builder.build()


def _accumulate(table: torch.Tensor, bias: torch.Tensor, rows: torch.Tensor,
                offsets: torch.Tensor) -> torch.Tensor:
    """Clipped `[bags, width]`: bias plus each bag's rows."""
    return (F.embedding_bag(rows, table, offsets, mode="sum") + bias).clamp(0.0, 1.0)


class NnueValueNetwork(nn.Module):
    """Per-frame accumulators, a shared clipped tail, one score per seat (softmax: win
    shares)."""

    def __init__(self, sharing: _Fold, seat_offsets: int, width: int = 256,
                 hidden: tuple[int, int] = (32, 32)) -> None:
        super().__init__()
        self.sharing = sharing
        self.seat_offsets = seat_offsets
        self.parameters_table = nn.Parameter(
            torch.randn(sharing.parameters, width) * (0.5 / _TYPICAL_ACTIVE_ROWS ** 0.5))
        self.bias = nn.Parameter(torch.full((width,), 0.5))
        self.layer1 = nn.Linear(2 * width, hidden[0])
        self.layer2 = nn.Linear(hidden[0], hidden[1])
        self.output = nn.Linear(hidden[1], 1)

    def table(self) -> torch.Tensor:
        return self.sharing.fold(self.parameters_table)

    def forward(self, rows: torch.Tensor, offsets: torch.Tensor, decisions: int, seats: int) -> torch.Tensor:
        """Scores `[decisions, seats]`; frame `decision * seats + j` is seat `(actor +
        j) mod seats`."""
        return self.scores_from_table(self.table(), rows, offsets, decisions, seats)

    def scores_from_table(
        self, table: torch.Tensor, rows: torch.Tensor, offsets: torch.Tensor,
        decisions: int, seats: int,
    ) -> torch.Tensor:
        """Reusable while parameters are frozen."""
        lanes = _accumulate(table, self.bias, rows, offsets).view(decisions, seats, -1)
        others = (lanes.sum(1, keepdim=True) - lanes) / max(seats - 1, 1)
        hidden = self.layer1(torch.cat([lanes, others], -1)).clamp(0.0, 1.0)
        return self.output(self.layer2(hidden).clamp(0.0, 1.0)).squeeze(-1)

    @torch.no_grad()
    def clip_tail_(self) -> None:
        for layer in (self.layer1, self.layer2, self.output):
            layer.weight.clamp_(-_TAIL_WEIGHT_LIMIT, _TAIL_WEIGHT_LIMIT)


class NnuePolicyNetwork(nn.Module):
    """Choice logit: signed sum over its rows (`nnue_choice_rows`) of `<E_r, h> + b_r`,
    `h` the clipped actor accumulator."""

    def __init__(self, state_sharing: _Fold, choice_sharing: _Fold,
                 seat_offsets: int, width: int = 1024) -> None:
        super().__init__()
        self.state_sharing = state_sharing
        self.choice_sharing = choice_sharing
        self.seat_offsets = seat_offsets
        self.state_parameters = nn.Parameter(
            torch.randn(state_sharing.parameters, width) * (0.5 / _TYPICAL_ACTIVE_ROWS ** 0.5))
        self.bias = nn.Parameter(torch.full((width,), 0.5))
        self.choice_parameters = nn.Parameter(
            torch.randn(choice_sharing.parameters, width) / (_TYPICAL_CHOICE_ROWS * width) ** 0.5)
        self.choice_bias = nn.Parameter(torch.zeros(choice_sharing.parameters))

    def state_table(self) -> torch.Tensor:
        return self.state_sharing.fold(self.state_parameters)

    def choice_table(self) -> torch.Tensor:
        return self.choice_sharing.fold(self.choice_parameters)

    def row_scores(self, rows: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        """Choice row scores `[decisions, choice rows]`."""
        h = _accumulate(self.state_table(), self.bias, rows, offsets)
        sharing = self.choice_sharing
        bias = sharing.fold(self.choice_bias)
        if h.device.type == "cpu" and h.shape[0] <= h.shape[1] and not torch.is_autocast_enabled("cpu"):
            # Small batches project the smaller parameter table first.
            return sharing.fold(self.choice_parameters @ h.T).T + bias
        return h @ self.choice_table().T + bias

    def forward(self, rows: torch.Tensor, offsets: torch.Tensor, entry_rows: torch.Tensor,
                entry_signs: torch.Tensor, entry_choices: torch.Tensor,
                choice_decisions: torch.Tensor) -> torch.Tensor:
        """Logits `[choices]`: entry `e` adds `entry_signs[e]` times row
        `entry_rows[e]`'s score."""
        scores = self.row_scores(rows, offsets)
        width = scores.shape[1]
        flat = choice_decisions[entry_choices] * width + entry_rows
        values = scores.reshape(-1)[flat] * entry_signs
        return values.new_zeros(len(choice_decisions)).index_add(0, entry_choices, values)


class NnuePolicyValueModel(nn.Module):
    """Jointly fitted networks of one `sml-nnue-policy-value-v1` configuration."""

    policy_law = "leaf"

    def __init__(self, config: Mapping[str, Any], value: NnueValueNetwork,
                 policy: NnuePolicyNetwork) -> None:
        super().__init__()
        self.config = dict(config)
        self.seat_offsets = config["seat_offsets"]
        self.value = value
        self.policy = policy


def build_nnue_model(
    config: Mapping[str, Any], parameter_seed: int, *, catalog_path: str | Path
) -> NnuePolicyValueModel:
    if isinstance(parameter_seed, bool) or not isinstance(parameter_seed, int):
        raise TypeError("parameter_seed must be a uint64")
    if not 0 <= parameter_seed < 1 << 64:
        raise ValueError("parameter_seed must be a uint64")
    resolved = resolve_nnue_model_config(config)
    seats = resolved["seat_offsets"]
    row_table = _native._nnue_row_table(str(catalog_path), seats)
    choice_table = _native._nnue_choice_row_table(seats)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(parameter_seed)
        value = NnueValueNetwork(_nnue_row_sharing(row_table), seats, resolved["value"]["width"],
                                 tuple(resolved["value"]["hidden"]))
        policy = NnuePolicyNetwork(_nnue_row_sharing(row_table),
                                   _nnue_choice_sharing(row_table, choice_table), seats,
                                   resolved["policy"]["width"])
    return NnuePolicyValueModel(resolved, value, policy)


def load_nnue_model(
    config: Mapping[str, Any], state: Mapping[str, torch.Tensor]
) -> NnuePolicyValueModel:
    """Folds included; reads no row table."""
    resolved = resolve_nnue_model_config(config)
    seats = resolved["seat_offsets"]
    # No random init, no aliasing of checkpoint storage.
    with torch.device("meta"):
        value = NnueValueNetwork(_Fold.from_state(state, "value.sharing."), seats,
                                 resolved["value"]["width"], tuple(resolved["value"]["hidden"]))
        policy = NnuePolicyNetwork(_Fold.from_state(state, "policy.state_sharing."),
                                   _Fold.from_state(state, "policy.choice_sharing."), seats,
                                   resolved["policy"]["width"])
        model = NnuePolicyValueModel(resolved, value, policy)
    model.to_empty(device="cpu")
    model.load_state_dict(state, strict=True)
    return model


__all__ = [
    "NnuePolicyNetwork",
    "NnuePolicyValueModel",
    "NnueValueNetwork",
    "build_nnue_model",
    "load_nnue_model",
]
