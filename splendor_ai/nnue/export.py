"""Publishes fitted NNUE-form networks as one integer actor (docs/specs/nnue.md#artifacts).

The native quantizers own rounding, the integer scales and the weights files; this module
hands them the folded float networks as typed buffers, then has the native integer
networks score check decisions and compares them with the float networks they were rounded
from.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import torch

from splendor_ai import bindings
from splendor_ai.artifacts.identity import (
    canonical_json_bytes,
    manifest_payload_sha256,
    sha256_file,
)
from splendor_ai.artifacts.kinds import NNUE_ACTOR_KIND
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.bindings import _cppsml as _native
from splendor_ai.nnue.actor import (
    POLICY_WEIGHTS,
    VALUE_WEIGHTS,
    NnueActorArtifact,
    open_nnue_actor,
)
from splendor_ai.nnue.inference import nnue_policy_logits
from splendor_ai.nnue.model import NnuePolicyNetwork, NnueValueNetwork


def _float32(tensor: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(tensor.detach().cpu().numpy(), dtype=np.float32)


def _descriptor(path: Path) -> dict[str, str]:
    return {"path": path.name, "byte_count": str(path.stat().st_size), "sha256": sha256_file(path)}


def _write_value(
    network: NnueValueNetwork, weights: Path, decisions: pa.Table, catalog_path: Path,
    max_game_plies: int,
) -> dict[str, Any]:
    """Round the value network into `weights`; its manifest entry, with how far the
    integer network's win share for the actor is from the float network's on `decisions`."""
    quantization = _native._write_nnue_weights(
        str(catalog_path), str(weights), network.seat_offsets,
        _float32(network.table()), _float32(network.bias),
        _float32(network.layer1.weight), _float32(network.layer1.bias),
        _float32(network.layer2.weight), _float32(network.layer2.bias),
        _float32(network.output.weight[0]), float(network.output.bias[0]),
    )
    integer = _native._evaluate_nnue_arrow(
        str(catalog_path), max_game_plies, str(weights), decisions.to_reader(),
    ).read_all().column("share").combine_chunks()
    seats = len(integer.values) // max(decisions.num_rows, 1)
    integer_share = integer.values.to_numpy().reshape(decisions.num_rows, seats)[:, 0]
    frames = _native._extract_nnue_rows_arrow(
        str(catalog_path), max_game_plies, network.seat_offsets, decisions.to_reader(),
    ).read_all().column("frames").combine_chunks().flatten()
    offsets = frames.offsets.to_numpy().astype(np.int64)
    device = network.bias.device
    row = torch.from_numpy(frames.flatten().to_numpy().astype(np.int64)).to(device)
    starts = torch.from_numpy(offsets[:-1] - offsets[0]).to(device)
    float_share = network(row, starts, decisions.num_rows, seats).softmax(-1)[:, 0].cpu().numpy()
    gap = np.abs(integer_share - float_share)
    return {
        "contract": bindings.NNUE_VALUE_CONTRACT,
        "width": int(network.bias.shape[0]),
        "hidden": [int(network.layer1.out_features), int(network.layer2.out_features)],
        "quantization": quantization,
        "integer_check": {"decisions": str(decisions.num_rows),
                          "share_abs_error_mean": float(gap.mean()),
                          "share_abs_error_max": float(gap.max())},
        "weights": _descriptor(weights),
    }


def _write_policy(
    network: NnuePolicyNetwork, weights: Path, decisions: pa.Table, catalog_path: Path,
    max_game_plies: int,
) -> dict[str, Any]:
    """Round the policy network into `weights`; its manifest entry, with the share of
    `decisions` whose first-maximum choice differs between the integer and float policies,
    the mean KL divergence of the integer policy from the float one, and the largest logit
    difference."""
    flat = lambda tensor: _float32(tensor).reshape(-1)  # noqa: E731
    quantization = _native._write_nnue_policy_weights(
        str(catalog_path), str(weights), network.seat_offsets, int(network.bias.shape[0]),
        flat(network.state_table()), flat(network.bias), flat(network.choice_table()),
        flat(network.choice_sharing.fold(network.choice_bias)),
    )
    integer = _native._evaluate_nnue_policy_arrow(
        str(catalog_path), max_game_plies, str(weights), decisions.to_reader(),
    ).read_all().column("logits").combine_chunks()
    integer_logits = integer.flatten().to_numpy()
    float_logits, counts = nnue_policy_logits(
        network, decisions, catalog_path=catalog_path, max_game_plies=max_game_plies,
        device=network.bias.device)
    flips, divergence = _policy_gap(float_logits, integer_logits, counts)
    return {
        "contract": bindings.NNUE_POLICY_CONTRACT,
        "width": int(network.bias.shape[0]),
        "quantization": quantization,
        "integer_check": {"decisions": str(decisions.num_rows), "top1_flip_share": flips,
                          "kl_mean": divergence,
                          "logit_abs_error_max": float(np.abs(float_logits - integer_logits).max())},
        "weights": _descriptor(weights),
    }


@torch.no_grad()
def export_nnue_actor(
    value: NnueValueNetwork,
    policy: NnuePolicyNetwork,
    output: str | Path,
    *,
    catalog_path: str | Path,
    max_game_plies: int,
    check_decisions: pa.Table,
    source_checkpoint: Mapping[str, str] | None = None,
) -> NnueActorArtifact:
    """Publish `output` as one `sml-nnue-actor-v1` of the two networks, which must index
    one row layout; `source_checkpoint`, when given, is the trained state they came from.

    `check_decisions` are staged decisions (`observation`, `decision_phase`): the manifest
    records each network's rounding error measured on the artifact itself.
    """
    if value.seat_offsets != policy.seat_offsets:
        raise ValueError("the NNUE value and policy networks index different row layouts")
    catalog_path = Path(catalog_path)
    decisions = check_decisions.select(["observation", "decision_phase"])
    value, policy = value.eval(), policy.eval()
    with atomic_output(output, "NNUE actor") as scratch:
        value_entry = _write_value(
            value, scratch / VALUE_WEIGHTS, decisions, catalog_path, max_game_plies)
        policy_entry = _write_policy(
            policy, scratch / POLICY_WEIGHTS, decisions, catalog_path, max_game_plies)
        catalog = {value_entry["quantization"].pop("catalog_sha256"),
                   policy_entry["quantization"].pop("catalog_sha256")}
        if len(catalog) != 1:
            raise RuntimeError("the NNUE weights files bind different catalogs")
        manifest = {
            "artifact_contract": NNUE_ACTOR_KIND,
            "row_contract": bindings.NNUE_ROW_CONTRACT,
            "choice_row_contract": bindings.NNUE_CHOICE_ROW_CONTRACT,
            "catalog_sha256": catalog.pop(),
            "seat_offsets": value.seat_offsets,
            "value": value_entry,
            "policy": policy_entry,
            "source_checkpoint": None if source_checkpoint is None else dict(source_checkpoint),
        }
        manifest["payload_sha256"] = manifest_payload_sha256(manifest)
        (scratch / "manifest.json").write_bytes(canonical_json_bytes(manifest))
        open_nnue_actor(scratch)
    return open_nnue_actor(output)


def _policy_gap(reference: np.ndarray, rounded: np.ndarray, counts: np.ndarray) -> tuple[float, float]:
    """Share of decisions whose first-maximum choice differs, and the mean KL divergence of
    the rounded policy from the reference, decisions given by consecutive `counts` choices."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    decision = np.repeat(np.arange(len(counts)), counts)

    def log_policy(logits: np.ndarray) -> np.ndarray:
        top = np.maximum.reduceat(logits, starts)
        shifted = logits - top[decision]
        return shifted - np.log(np.add.reduceat(np.exp(shifted), starts))[decision]

    def first_maximum(logits: np.ndarray) -> np.ndarray:
        top = np.maximum.reduceat(logits, starts)
        position = np.arange(len(logits)) - starts[decision]
        return np.minimum.reduceat(np.where(logits == top[decision], position, len(logits)), starts)

    reference_log, rounded_log = log_policy(reference.astype(np.float64)), log_policy(rounded.astype(np.float64))
    divergence = np.add.reduceat(np.exp(reference_log) * (reference_log - rounded_log), starts)
    flips = first_maximum(reference) != first_maximum(rounded)
    return float(flips.mean()), float(divergence.mean())


__all__ = ["export_nnue_actor"]
