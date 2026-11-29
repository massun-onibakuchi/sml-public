"""The NNUE-form networks in float form (docs/specs/nnue.md#fitting).

The native layouts own what a row means and publish it as row tables. This module owns how
rows share fitted parameters: every inference table is a fixed linear map (a *fold*) of the
fitted parameters, so sharing can change without touching a layout, an extractor or a
weights format. `NnueValueNetwork.table()`, `NnuePolicyNetwork.state_table()` and
`NnuePolicyNetwork.choice_table()` are exactly what the native quantizers round. A fold is
part of its network's state, so a trained model reopens without the row tables it was
built from.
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

# A tail weight this large still fits int8 at the coarsest scale the quantizer accepts.
_TAIL_WEIGHT_LIMIT = 127.0 / 64.0
# Rows a frame activates, roughly: sets the table's initial scale.
_TYPICAL_ACTIVE_ROWS = 150
# Choice rows a choice lists, roughly: sets the choice table's initial scale.
_TYPICAL_CHOICE_ROWS = 30


class _Fold(nn.Module):
    """`table[row_index[i]] += parameters[parameter_index[i]]` for every pair `i`, over a
    table of `rows` rows and `parameters` fitted parameters."""

    def __init__(self, rows: int, parameters: int, row_index: np.ndarray | torch.Tensor,
                 parameter_index: np.ndarray | torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("shape", torch.tensor([rows, parameters], dtype=torch.int64))
        self.register_buffer("row_index", torch.as_tensor(row_index, dtype=torch.int64))
        self.register_buffer("parameter_index", torch.as_tensor(parameter_index, dtype=torch.int64))
        self.rows, self.parameters = rows, parameters

    @classmethod
    def from_state(cls, state: Mapping[str, torch.Tensor], prefix: str) -> _Fold:
        """The fold a module saved under `prefix`."""
        rows, parameters = (int(value) for value in state[prefix + "shape"])
        return cls(rows, parameters, state[prefix + "row_index"], state[prefix + "parameter_index"])

    def fold(self, parameters: torch.Tensor) -> torch.Tensor:
        """The table `[rows, *]` of fitted `parameters` `[parameters, *]`."""
        if parameters.device.type == "cpu" and parameters.ndim == 2:
            # Reduce each row directly into the result, without gathering a wide
            # parameter vector per contribution. Stable grouping keeps sum order.
            rows, order = self.row_index.sort(stable=True)
            starts = torch.searchsorted(rows, torch.arange(self.rows, device=rows.device))
            return F.embedding_bag(self.parameter_index[order], parameters, starts, mode="sum")
        table = parameters.new_zeros(self.rows, *parameters.shape[1:])
        return table.index_add(0, self.row_index, parameters[self.parameter_index])


class _FoldBuilder:
    def __init__(self, rows: int) -> None:
        self.rows = rows
        self.parameters = 0
        self._rows: list[np.ndarray] = []
        self._parameters: list[np.ndarray] = []

    def increments(self, rows: np.ndarray, group: np.ndarray) -> None:
        """Rows of ordered groups, ascending within each group: the k-th row of a group
        reads the parameters of its first k rows."""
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
        """One parameter per distinct `key` row, shared by every row with that key."""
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
    """`0..s-1` for each span `s`, concatenated."""
    ends = np.cumsum(spans)
    return np.arange(int(ends[-1]) if len(ends) else 0) - np.repeat(ends - spans, spans)


def _column(table: pa.Table, name: str) -> np.ndarray:
    return table.column(name).to_numpy(zero_copy_only=False)


def _is(table: pa.Table, name: str) -> np.ndarray:
    """Rows of `table` whose family is `name`."""
    return pc.equal(table.column("family"), name).to_numpy(zero_copy_only=False)


def _state_rows(builder: _FoldBuilder, table: pa.Table, offset: int = 0) -> None:
    """The state layout's sharing, its rows numbered from `offset`.

    - A count's rows are increments: the row of value `k` is the sum of the parameters of
      values `1..k`, so neighbouring values share what they have in common.
    - A card relation row is the sum of two parameters selected by the card's attributes:
      (seat offset, zone, tier and bonus colour, deficit) and (seat offset, zone, prestige,
      deficit). Ninety cards share twenty-one attribute classes per deficit.
    - Every other row is its own parameter.
    """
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


def nnue_row_sharing(row_table: pa.Table) -> _Fold:
    """How fitted parameters fold into the rows of one native state layout
    (`nnue_row_table`); see `_state_rows`."""
    builder = _FoldBuilder(row_table.num_rows)
    _state_rows(builder, row_table)
    return builder.build()


def nnue_choice_sharing(row_table: pa.Table, choice_row_table: pa.Table) -> _Fold:
    """How fitted parameters fold into the choice layout: its state rows as
    `nnue_row_sharing` shares them, then its identity rows (`nnue_choice_row_table`):
    ordered identity counts (gold paid, returns, eligible nobles) are increments, every
    other identity row is its own parameter.
    """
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
    """Clipped accumulators `[bags, width]`: bag `i` sums the table rows
    `rows[offsets[i]:offsets[i + 1]]` onto the bias."""
    return (F.embedding_bag(rows, table, offsets, mode="sum") + bias).clamp(0.0, 1.0)


class NnueValueNetwork(nn.Module):
    """One accumulator per frame, a shared clipped tail, one score per seat.

    A frame's accumulator is the bias plus the table rows active in it. The tail reads the
    frame's clipped accumulator beside the mean of the other frames' and gives the frame's
    seat a score; the softmax of the scores over the seated seats is their win shares.
    """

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
        """Scores `[decisions, seats]`: frame `j` of a decision is seat `(actor + j) mod seats`.

        Frames are numbered `decision * seats + j`; frame `f` holds the active rows
        `rows[offsets[f]:offsets[f + 1]]` (`offsets` holds each frame's start).
        """
        return self.scores_from_table(self.table(), rows, offsets, decisions, seats)

    def scores_from_table(
        self, table: torch.Tensor, rows: torch.Tensor, offsets: torch.Tensor,
        decisions: int, seats: int,
    ) -> torch.Tensor:
        """Score frames with a folded table, reusable while the parameters are frozen."""
        lanes = _accumulate(table, self.bias, rows, offsets).view(decisions, seats, -1)
        others = (lanes.sum(1, keepdim=True) - lanes) / max(seats - 1, 1)
        hidden = self.layer1(torch.cat([lanes, others], -1)).clamp(0.0, 1.0)
        return self.output(self.layer2(hidden).clamp(0.0, 1.0)).squeeze(-1)

    @torch.no_grad()
    def clip_tail_(self) -> None:
        """Keeps every tail weight inside the range an int8 weight can hold."""
        for layer in (self.layer1, self.layer2, self.output):
            layer.weight.clamp_(-_TAIL_WEIGHT_LIMIT, _TAIL_WEIGHT_LIMIT)


class NnuePolicyNetwork(nn.Module):
    """A clipped accumulator `h` of the actor's frame on its own table, and one logit per
    choice: the signed sum, over the choice's rows (`nnue_choice_rows`), of the row's score
    `<E_r, h> + b_r`.

    A choice's rows are its consequence (rows it adds to the actor's frame, +1, and removes,
    -1) and its identity, so its logit is a bilinear score of the decision and the
    consequence, linear in the rows a choice changes and nonlinear in the decision.
    """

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
        """Every choice row's score `[decisions, choice rows]` for each decision whose
        actor frame holds `rows[offsets[i]:offsets[i + 1]]`."""
        h = _accumulate(self.state_table(), self.bias, rows, offsets)
        sharing = self.choice_sharing
        bias = sharing.fold(self.choice_bias)
        if h.device.type == "cpu" and h.shape[0] <= h.shape[1] and not torch.is_autocast_enabled("cpu"):
            # Each choice row is a sum of fitted vectors. Project the smaller
            # parameter table first, then sum batch-length scores instead of
            # width-length vectors. Keep the wide GEMM for larger batches.
            return sharing.fold(self.choice_parameters @ h.T).T + bias
        return h @ self.choice_table().T + bias

    def forward(self, rows: torch.Tensor, offsets: torch.Tensor, entry_rows: torch.Tensor,
                entry_signs: torch.Tensor, entry_choices: torch.Tensor,
                choice_decisions: torch.Tensor) -> torch.Tensor:
        """Logits `[choices]`. Entry `e` adds `entry_signs[e]` times the score of row
        `entry_rows[e]` to choice `entry_choices[e]`, which belongs to decision
        `choice_decisions[choice]`."""
        scores = self.row_scores(rows, offsets)
        width = scores.shape[1]
        flat = choice_decisions[entry_choices] * width + entry_rows
        values = scores.reshape(-1)[flat] * entry_signs
        return values.new_zeros(len(choice_decisions)).index_add(0, entry_choices, values)


class NnuePolicyValueModel(nn.Module):
    """The value and policy networks of one resolved `sml-nnue-policy-value-v1`
    configuration, fitted jointly by one learner and exported as one actor."""

    # The policy network's logits are a leaf law: their softmax is the policy.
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
    """A fresh model of `config` whose folds share parameters by the native row tables of
    the catalog at `catalog_path`, its parameters drawn from `parameter_seed`."""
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
        value = NnueValueNetwork(nnue_row_sharing(row_table), seats, resolved["value"]["width"],
                                 tuple(resolved["value"]["hidden"]))
        policy = NnuePolicyNetwork(nnue_row_sharing(row_table),
                                   nnue_choice_sharing(row_table, choice_table), seats,
                                   resolved["policy"]["width"])
    return NnuePolicyValueModel(resolved, value, policy)


def load_nnue_model(
    config: Mapping[str, Any], state: Mapping[str, torch.Tensor]
) -> NnuePolicyValueModel:
    """The model of `config` holding `state`, its folds included: no row table is read."""
    resolved = resolve_nnue_model_config(config)
    seats = resolved["seat_offsets"]
    # The checkpoint supplies every parameter and buffer. Allocate their destinations
    # without drawing random weights or borrowing mutable storage from the checkpoint.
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
    "nnue_choice_sharing",
    "nnue_row_sharing",
]
