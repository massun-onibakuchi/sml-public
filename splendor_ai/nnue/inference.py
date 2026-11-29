"""Batch native NNUE rows as embedding bags and signed choice entries, without fit targets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import torch

from splendor_ai.nnue.model import NnuePolicyNetwork
from splendor_ai.bindings import _cppsml as _native


def _offsets(lists: pa.ListArray) -> np.ndarray:
    """A (possibly sliced) list array's offsets, relative to its first item."""
    offsets = lists.offsets.to_numpy().astype(np.int64)
    return offsets - offsets[0]


def _spans(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Indices `starts[i] .. starts[i] + lengths[i] - 1`, concatenated."""
    ends = np.cumsum(lengths)
    return np.repeat(starts - (ends - lengths), lengths) + np.arange(int(ends[-1]) if len(ends) else 0)


def _bag_offsets(lengths: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)


class Frames:
    """A block's frames as flat buffers."""

    def __init__(self, frames: pa.ListArray, decisions: int) -> None:
        lists = frames.flatten()
        self.frames_per_decision = _offsets(frames)
        self.offsets = _offsets(lists)
        self.rows = lists.flatten().to_numpy()
        if len(self.frames_per_decision) != decisions + 1:
            raise ValueError("the extractor returned another number of decisions")

    def bags(self, frames: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Rows and bag offsets of `frames`, in order."""
        lengths = self.offsets[frames + 1] - self.offsets[frames]
        rows = self.rows[_spans(self.offsets[frames], lengths)].astype(np.int64)
        return torch.from_numpy(rows).to(device), torch.from_numpy(_bag_offsets(lengths)).to(device)


class PolicyInputs:
    """One decision block in engine choice order; only batch slices cross to the device."""

    def __init__(self, decisions: pa.Table, catalog_path: Path, max_game_plies: int,
                 seat_offsets: int) -> None:
        extracted = _native._extract_nnue_choice_rows_arrow(
            str(catalog_path), max_game_plies, seat_offsets,
            decisions.select(["observation", "decision_phase"]).to_reader(),
        ).read_all()
        self.frames = Frames(extracted.column("frames").combine_chunks(), decisions.num_rows)
        choices = extracted.column("choices").combine_chunks()
        choice_lists = choices.flatten()
        self.choices_per_decision = _offsets(choices)
        self.entry_offsets = _offsets(choice_lists)
        # A writable copy: batches hand slices of it to torch without copying again.
        self.entries = choice_lists.flatten().to_numpy(zero_copy_only=False, writable=True)
        self.decisions = decisions.num_rows

    def inputs(self, first: int, last: int, device: torch.device):
        """The network's six input tensors and batch-local choice offsets."""
        rows, offsets = self.frames.bags(self.frames.frames_per_decision[first:last], device)
        boundaries = self.choices_per_decision[first:last + 1]
        low, high = boundaries[0], boundaries[-1]
        begin, end = self.entry_offsets[low], self.entry_offsets[high]
        codes = torch.from_numpy(self.entries[begin:end]).to(device)
        starts = torch.from_numpy(boundaries - low).to(device)
        entry_counts = torch.from_numpy(np.diff(self.entry_offsets[low:high + 1])).to(device)
        choice_decisions = torch.repeat_interleave(starts.diff(), output_size=int(high - low))
        entry_choices = torch.repeat_interleave(entry_counts, output_size=int(end - begin))
        return (rows, offsets, codes.abs().long() - 1, codes.sign().float(), entry_choices, choice_decisions), starts


@torch.no_grad()
def nnue_policy_logits(
    network: NnuePolicyNetwork,
    decisions: pa.Table,
    *,
    catalog_path: str | Path,
    max_game_plies: int,
    device: str | torch.device = "cpu",
    batch_decisions: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Flat logits in engine choice order, and the choice count of every decision."""
    rows = PolicyInputs(decisions, Path(catalog_path), max_game_plies, network.seat_offsets)
    device = torch.device(device)
    was_training = network.training
    network.eval()
    try:
        logits = []
        for first in range(0, rows.decisions, batch_decisions):
            inputs, _ = rows.inputs(first, min(first + batch_decisions, rows.decisions), device)
            logits.append(network(*inputs).cpu().numpy())
    finally:
        network.train(was_training)
    return (np.concatenate(logits) if logits else np.empty(0, np.float32),
            np.diff(rows.choices_per_decision))


__all__ = ["Frames", "PolicyInputs", "nnue_policy_logits"]
