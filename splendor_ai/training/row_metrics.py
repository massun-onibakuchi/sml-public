"""Per-decision-row checkpoint diagnostics for offline group aggregation.

The experiment's primary endpoints (group-averaged WDL Brier score, group-averaged
policy KL) are computed offline over independent groups, not in-process aggregate
scalars. This module runs one deterministic forward pass per prepared row of an
arbitrary evaluation cache -- including a cache built from sources the checkpoint
never trained on -- and publishes one immutable ``sml-checkpoint-row-metrics-v3``
artifact: a Parquet payload, one row per decision with its MAIN/CLEANUP phase, plus a
``manifest.json`` sidecar, atomically written.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from splendor_ai.artifacts.output import atomic_output
from splendor_ai.preparation.cache import PreparedCache
from splendor_ai.preparation.composition import EPISODE_ELIGIBILITY
from splendor_ai.artifacts.identity import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)
from splendor_ai.training.checkpoint import (
    LearnerCheckpoint,
    open_learner_checkpoint,
)
from splendor_ai.training.data import evaluation_loader
from splendor_ai.eat.config import EAT_MODEL_CONTRACT
from splendor_ai.training.network import EatTrainingNetwork
from splendor_ai.training.objective import evaluation_metrics
from splendor_ai.training.runtime import (
    deterministic_evaluation,
    evaluation_autocast,
    validate_execution,
)

ARTIFACT_CONTRACT = "sml-checkpoint-row-metrics-v3"

# Fixed column order and dtype: the on-disk Parquet layout offline group
# aggregation, reliability curves, and horizon stratification depend on.
_SCHEMA = pa.schema(
    [
        ("start_coordinate", pa.uint64()),
        ("orientation", pa.uint8()),
        ("decision_ordinal", pa.uint32()),
        ("wdl_brier", pa.float32()),
        ("wdl_logloss", pa.float32()),
        ("policy_kl", pa.float32()),
        ("policy_cross_entropy", pa.float32()),
        ("policy_target_entropy", pa.float32()),
        ("value_mae", pa.float32()),
        ("policy_accuracy", pa.float32()),
        ("wdl_accuracy", pa.float32()),
        ("behavior_agreement", pa.float32()),
        ("p_loss", pa.float32()),
        ("p_draw", pa.float32()),
        ("p_win", pa.float32()),
        ("wdl_target", pa.uint8()),
        ("candidate_count", pa.uint16()),
        ("decision_phase", pa.uint8()),
    ]
)
_ROW_METRIC_COLUMNS = (
    "wdl_brier",
    "wdl_logloss",
    "policy_kl",
    "policy_cross_entropy",
    "policy_target_entropy",
    "value_mae",
    "policy_accuracy",
    "wdl_accuracy",
    "behavior_agreement",
    "p_loss",
    "p_draw",
    "p_win",
)


# Packed (unaligned) row-identity layout: little-endian uint64 + uint8 + uint32,
# 13 bytes/row with no struct padding -- verified against np.dtype default packing.
_ROW_IDENTITY_DTYPE = np.dtype(
    [("start_coordinate", "<u8"), ("orientation", "<u1"), ("decision_ordinal", "<u4")]
)


def _row_identity_sha256(
    start_coordinate: np.ndarray, orientation: np.ndarray, decision_ordinal: np.ndarray
) -> str:
    """SHA-256 over the packed little-endian row-identity tuple of every row, in
    array order -- the sidecar digest cross-unit test-set identity checks key on."""
    packed = np.empty(start_coordinate.shape[0], dtype=_ROW_IDENTITY_DTYPE)
    packed["start_coordinate"] = start_coordinate
    packed["orientation"] = orientation
    packed["decision_ordinal"] = decision_ordinal
    return sha256_bytes(packed.tobytes())


def _validate_row_metrics_cache(cache: PreparedCache, resolved_run: Mapping[str, Any]) -> None:
    """An external evaluation cache must share extraction contracts, not sources.

    Unlike ``evaluate_checkpoint`` this deliberately skips the source-identity
    check: the whole point of a row-metrics dump is scoring a checkpoint
    against a cache built from sources it never trained on. The cache's policy
    target contract chooses the evaluation label (stored or noise-cleaned),
    independently of the target the checkpoint trained on.
    """
    inputs = cache.manifest["inputs"]
    preparation = resolved_run["preparation"]
    if (
        inputs["feature_contract"] != preparation["feature_contract"]
        or inputs["value_target_contract"] != preparation["value_target_contract"]
        or inputs["episode_eligibility"] != EPISODE_ELIGIBILITY
    ):
        raise ValueError("prepared cache contracts do not match the checkpoint")


def _row_metric_arrays(
    network: EatTrainingNetwork, batches: Any, row_count: int
) -> dict[str, np.ndarray]:
    columns = {name: np.empty(row_count, dtype=np.float32) for name in _ROW_METRIC_COLUMNS}
    wdl_target = np.empty(row_count, dtype=np.uint8)
    offset = 0
    with torch.no_grad():
        for batch in batches:
            policy_logits, wdl_logits = network.outputs(batch)
            rows = evaluation_metrics(
                policy_logits,
                wdl_logits,
                batch["policy_targets"],
                batch["wdl_target"],
                batch["action_masks"],
                batch["selected_action_index"],
            )
            batch_size = batch["wdl_target"].shape[0]
            span = slice(offset, offset + batch_size)
            # One host transfer per batch instead of 13.
            stacked = torch.stack(
                [rows[name] for name in _ROW_METRIC_COLUMNS]
                + [batch["wdl_target"].to(dtype=torch.float32)]
            )
            stacked_np = stacked.detach().cpu().numpy()
            for index, name in enumerate(_ROW_METRIC_COLUMNS):
                columns[name][span] = stacked_np[index]
            wdl_target[span] = stacked_np[len(_ROW_METRIC_COLUMNS)].astype(np.uint8)
            offset += batch_size
    if offset != row_count:
        raise RuntimeError("evaluation loader produced a different row count than the split")
    columns["wdl_target"] = wdl_target
    return columns


def dump_checkpoint_row_metrics(
    checkpoint: str | Path | LearnerCheckpoint,
    cache: PreparedCache,
    destination: str | Path,
    *,
    split: str,
    device_type: str = "cpu",
    data_workers: int = 0,
) -> Path:
    """Run deterministic inference over one split and publish a per-row dump."""
    validate_execution(device_type, data_workers)
    selected = (
        checkpoint
        if isinstance(checkpoint, LearnerCheckpoint)
        else open_learner_checkpoint(checkpoint)
    )
    resolved = selected.manifest["resolved_run"]
    _validate_row_metrics_cache(cache, resolved)
    if resolved["model"]["contract"] != EAT_MODEL_CONTRACT:
        raise ValueError("checkpoint row metrics describe EAT WDL heads")
    rows = cache.rows(split)
    if not len(rows):
        raise ValueError(f"prepared cache has no enabled {split} split")
    optimization = resolved["optimization"]
    loader = evaluation_loader(
        cache, split, optimization["batch_size"], data_workers, device_type == "cuda"
    )
    device = torch.device(device_type)
    network = EatTrainingNetwork(selected.model().to(device).eval())

    non_blocking = device_type == "cuda"
    device_batches = (
        network.prepare(
            {
                name: value.to(device, non_blocking=non_blocking)
                for name, value in batch.items()
            }
        )
        for batch in loader
    )
    with deterministic_evaluation(device_type), evaluation_autocast(resolved, device_type):
        columns = _row_metric_arrays(network, device_batches, len(rows))

    candidate_count = cache.candidate_counts(rows).astype(np.uint16)
    start_coordinate = cache.row_values("start_coordinate", rows)
    orientation = cache.row_values("orientation", rows)
    decision_ordinal = cache.row_values("decision_ordinal", rows)
    table = pa.table(
        {
            "start_coordinate": start_coordinate,
            "orientation": orientation,
            "decision_ordinal": decision_ordinal,
            **{name: columns[name] for name in _ROW_METRIC_COLUMNS},
            "wdl_target": columns["wdl_target"],
            "candidate_count": candidate_count,
            "decision_phase": (
                cache.row_values("decision_context", rows)[:, 1] > 0.5
            ).astype(np.uint8),
        },
        schema=_SCHEMA,
    )
    manifest = {
        "artifact_contract": ARTIFACT_CONTRACT,
        "checkpoint": {"payload_sha256": selected.manifest["payload_sha256"]},
        "cache_key": cache.cache_key,
        "split": split,
        "row_count": len(rows),
        "group_count": int(np.unique(start_coordinate).size),
        "row_identity_sha256": _row_identity_sha256(start_coordinate, orientation, decision_ordinal),
        "model_config_sha256": resolved["model"]["config_sha256"],
        "optimizer_step": selected.manifest["progress"]["optimizer_step"],
    }

    destination_path = Path(destination).absolute()
    with atomic_output(destination_path, "row-metrics") as temporary:
        pq.write_table(table, temporary / "row_metrics.parquet", compression="zstd")
        manifest["payload_sha256"] = sha256_file(temporary / "row_metrics.parquet")
        (temporary / "manifest.json").write_bytes(canonical_json_bytes(manifest))
    return destination_path


__all__ = ["dump_checkpoint_row_metrics"]
