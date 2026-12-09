"""Learner checkpoints and `sml-eat-checkpoint-v5` weights files (parameters only), one
interface for both, and their publication as ONNX (EAT) or integer (NNUE) actors."""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import torch

from splendor_ai.bindings import STANDARD_CATALOG
from splendor_ai.eat.actor import OnnxModelArtifact
from splendor_ai.eat.config import EAT_CHECKPOINT_CONTRACT
from splendor_ai.eat.model import EatPolicyValueModel, load_eat_checkpoint, load_eat_state
from splendor_ai.eat.onnx_export import publish_onnx_actor
from splendor_ai.nnue.actor import NnueActorArtifact
from splendor_ai.nnue.config import NNUE_MODEL_CONTRACT
from splendor_ai.nnue.export import export_nnue_actor
from splendor_ai.nnue.model import NnuePolicyValueModel, load_nnue_model
from splendor_ai.artifacts.envelope import (
    open_manifest,
    payload_descriptor,
    seal_manifest,
    verify_descriptor,
    verify_inventory,
)
from splendor_ai.artifacts.kinds import PV_LEARNER_CHECKPOINT_KIND
from splendor_ai.artifacts.output import atomic_output
from splendor_ai.preparation.cache import PreparedCache
from splendor_ai.preparation.composition import PVSource, open_pv_source
from splendor_ai.sources.payload import iter_decision_batches
from splendor_ai.artifacts.scalars import decimal_uint, json_uint, sha256_digest
from splendor_ai.artifacts.identity import (
    ManifestArtifact,
    manifest_payload_sha256,
    sha256_file,
)
from splendor_ai.training.contracts import resolve_training_run, training_identity

if TYPE_CHECKING:
    import lightning as L

_RUNTIME_FIELDS = {
    "device_type",
    "device_name",
    "python_version",
    "pytorch_version",
    "lightning_version",
    "cuda_version",
    "cudnn_version",
    "data_workers",
    "intraop_threads",
    "interop_threads",
}
# Callback key of the selected validation state inside the resume checkpoint.
SELECTION_STATE_KEY = "sml.validation-best-checkpoint"


def _validate_runtime_evidence(evidence: Any) -> None:
    if not isinstance(evidence, Mapping) or set(evidence) != _RUNTIME_FIELDS:
        raise ValueError("learner checkpoint runtime evidence is invalid")
    if evidence["device_type"] not in {"cpu", "cuda", "mps"}:
        raise ValueError("learner checkpoint device type is invalid")
    for name in (
        "device_name",
        "python_version",
        "pytorch_version",
        "lightning_version",
    ):
        if not isinstance(evidence[name], str) or not evidence[name]:
            raise ValueError("learner checkpoint runtime string is invalid")
    for name in ("cuda_version", "cudnn_version"):
        if evidence[name] is not None and (
            not isinstance(evidence[name], str) or not evidence[name]
        ):
            raise ValueError("learner checkpoint nullable runtime string is invalid")
    for name in ("data_workers", "intraop_threads", "interop_threads"):
        json_uint(evidence[name], 16, f"runtime_evidence.{name}")


@dataclass(frozen=True)
class LearnerCheckpoint(ManifestArtifact):
    _loaded_model_state: Mapping[str, torch.Tensor] | None = field(
        default=None, repr=False, compare=False
    )
    _loaded_selection_state: bool = field(default=False, repr=False, compare=False)
    _loaded_optimizer_state: Mapping[str, Any] | None = field(
        default=None, repr=False, compare=False
    )

    @property
    def model_config(self) -> Mapping[str, Any]:
        return self.manifest["resolved_run"]["model"]["resolved_config"]

    def model(self) -> EatPolicyValueModel | NnuePolicyValueModel:
        if self.manifest["resolved_run"]["model"]["contract"] == NNUE_MODEL_CONTRACT:
            return load_nnue_model(self.model_config, self.model_state())
        return load_eat_state(self.model_config, self.model_state())

    def model_state(self) -> dict[str, torch.Tensor]:
        if self._loaded_model_state is None:
            raise ValueError("learner checkpoint model state is unavailable")
        return dict(self._loaded_model_state)

    def optimizer_state(self) -> Mapping[str, Any]:
        if self._loaded_optimizer_state is None:
            raise ValueError("learner checkpoint optimizer state is unavailable")
        return self._loaded_optimizer_state


@dataclass(frozen=True)
class WeightsCheckpoint:
    """Referenced by file SHA-256; no optimizer state or provenance."""

    path: Path
    artifact_ref: Mapping[str, str]
    model_config: Mapping[str, Any]
    _model_state: Mapping[str, torch.Tensor] = field(repr=False, compare=False)

    def model(self) -> EatPolicyValueModel:
        return load_eat_state(self.model_config, self._model_state)

    def model_state(self) -> dict[str, torch.Tensor]:
        return dict(self._model_state)

    def optimizer_state(self) -> None:
        return None


def open_model_checkpoint(path: str | Path) -> LearnerCheckpoint | WeightsCheckpoint:
    """A directory is a learner checkpoint, a file a weights file."""
    location = Path(path).absolute()
    if location.is_dir():
        return open_learner_checkpoint(location)
    model = load_eat_checkpoint(location)
    return WeightsCheckpoint(
        location,
        {"kind": EAT_CHECKPOINT_CONTRACT, "payload_sha256": sha256_file(location)},
        model.config,
        model.state_dict(),
    )


def load_eat_model(path: str | Path) -> EatPolicyValueModel:
    if not Path(path).is_dir():
        return load_eat_checkpoint(path)
    model = open_learner_checkpoint(path).model()
    if not isinstance(model, EatPolicyValueModel):
        raise ValueError("expected an EAT checkpoint, not NNUE")
    return model


def export_onnx_model(
    checkpoint: str | Path | LearnerCheckpoint | WeightsCheckpoint,
    destination: str | Path,
    *,
    row_layout: str = "packed",
) -> OnnxModelArtifact:
    source = (
        open_model_checkpoint(checkpoint)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    model = source.model()
    if not isinstance(model, EatPolicyValueModel):
        raise ValueError("an ONNX actor exports an EAT checkpoint; export NNUE with export_nnue_checkpoint")
    return publish_onnx_actor(model, dict(source.artifact_ref), destination, row_layout=row_layout)


def export_nnue_checkpoint(
    checkpoint: str | Path | LearnerCheckpoint,
    destination: str | Path,
    *,
    check_source: str | Path | PVSource,
    check_decisions: int = 4096,
    catalog_path: str | Path = STANDARD_CATALOG,
) -> NnueActorArtifact:
    """Rounding is measured on the first `check_decisions` decisions of `check_source`."""
    source = (
        open_learner_checkpoint(checkpoint)
        if isinstance(checkpoint, (str, Path))
        else checkpoint
    )
    model = source.model()
    if not isinstance(model, NnuePolicyValueModel):
        raise ValueError("an NNUE actor exports an NNUE checkpoint")
    check = open_pv_source(check_source) if isinstance(check_source, (str, Path)) else check_source
    batches, collected = [], 0
    for batch in iter_decision_batches(
        check.decision_parts, columns=("observation", "decision_phase")
    ):
        batches.append(batch.slice(0, check_decisions - collected))
        collected += batches[-1].num_rows
        if collected == check_decisions:
            break
    return export_nnue_actor(
        model.value, model.policy, destination, catalog_path=catalog_path,
        max_game_plies=check.manifest["max_game_plies"],
        check_decisions=pa.Table.from_batches(batches),
        source_checkpoint=source.artifact_ref,
    )


def export_checkpoint_actor(
    checkpoint: LearnerCheckpoint,
    destination: Path,
    *,
    check_source: PVSource,
    catalog_path: str | Path,
) -> OnnxModelArtifact | NnueActorArtifact:
    if checkpoint.model_config["contract"] == NNUE_MODEL_CONTRACT:
        return export_nnue_checkpoint(
            checkpoint, destination, check_source=check_source, catalog_path=catalog_path)
    return export_onnx_model(checkpoint, destination)


def _manifest_progress(progress: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "epoch_index": int(progress["epoch_index"]),
        "next_batch_index": str(progress["next_batch_index"]),
        "optimizer_step": str(progress["optimizer_step"]),
    }


def publish_checkpoint(
    trainer: L.Trainer | None,
    destination: Path,
    resolved_run: Mapping[str, Any],
    identity: str,
    runtime_evidence: Mapping[str, Any],
    *,
    source_checkpoint: Path | bytes | None = None,
    progress: Mapping[str, Any] | None = None,
) -> LearnerCheckpoint:
    with atomic_output(destination, "checkpoint") as temporary:
        checkpoint_path = temporary / "checkpoint.ckpt"
        if source_checkpoint is None:
            if trainer is None:
                raise ValueError("trainer is required to publish live checkpoint state")
            trainer.save_checkpoint(checkpoint_path)
        elif isinstance(source_checkpoint, bytes):
            checkpoint_path.write_bytes(source_checkpoint)
        else:
            shutil.copyfile(source_checkpoint, checkpoint_path)
        if progress is None:
            if trainer is None:
                raise ValueError("progress is required when publishing a detached checkpoint")
            module = trainer.lightning_module
            progress = {
                "epoch_index": module.progress_epoch,
                "next_batch_index": module.progress_next_batch,
                "optimizer_step": trainer.global_step,
            }
        encoded_progress = _manifest_progress(progress)
        manifest: dict[str, Any] = {
            "artifact_contract": PV_LEARNER_CHECKPOINT_KIND,
            "training_identity": identity,
            "resolved_run": resolved_run,
            "progress": encoded_progress,
            "checkpoint": payload_descriptor(temporary, "checkpoint.ckpt"),
            "runtime_evidence": dict(runtime_evidence),
        }
        (temporary / "manifest.json").write_bytes(seal_manifest(manifest))
        verified = _published(temporary)
    return replace(verified, root=destination.absolute())


def validate_cache(cache: PreparedCache, resolved_run: Mapping[str, Any]) -> None:
    inputs = cache.manifest["inputs"]
    if inputs["sources"] != [
        source["payload_sha256"] for source in resolved_run["sources"]
    ]:
        raise ValueError("prepared cache sources do not match the training run")
    preparation = resolved_run["preparation"]
    expected = {
        "feature_contract": preparation["feature_contract"],
        "policy_target_contract": preparation["policy_target_contract"],
        "value_target_contract": preparation["value_target_contract"],
        "split": preparation["split"],
        "sampling": preparation["sampling"],
    }
    if any(inputs[field] != value for field, value in expected.items()):
        raise ValueError("prepared cache contracts do not match the training run")
    if resolved_run["objective"]["search_value_mix"] is not None:
        if len(cache.manifest["root_value_search_contracts"]) != 1:
            raise ValueError(
                "searched-value mixing requires one self-play search algorithm"
            )
        training_rows = cache.rows("train")
        if not any(
            bool(np.any(cache.row_values("has_root_value", training_rows[lo : lo + 16384])))
            for lo in range(0, len(training_rows), 16384)
        ):
            raise ValueError(
                "searched-value mixing requires a self-play v2 training row"
            )


_MANIFEST_FIELDS = {
    "artifact_contract",
    "training_identity",
    "resolved_run",
    "progress",
    "checkpoint",
    "runtime_evidence",
    "payload_sha256",
}
_PROGRESS_FIELDS = {"epoch_index", "next_batch_index", "optimizer_step"}


def _read(
    path: str | Path, *, verify_checkpoint_digest: bool = True
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Root, manifest, re-resolved run and framework payload, after the envelope, identity, progress
    encoding and payload-digest checks."""
    root, manifest = open_manifest(path, "checkpoint artifact")
    if (
        not isinstance(manifest, Mapping)
        or set(manifest) != _MANIFEST_FIELDS
        or manifest["artifact_contract"] != PV_LEARNER_CHECKPOINT_KIND
    ):
        raise ValueError("learner checkpoint manifest is invalid")
    resolved = resolve_training_run(manifest["resolved_run"])
    if training_identity(resolved) != manifest["training_identity"]:
        raise ValueError("learner checkpoint training identity is invalid")
    if manifest_payload_sha256(manifest) != manifest["payload_sha256"]:
        raise ValueError("learner checkpoint payload identity is invalid")
    progress = manifest["progress"]
    if not isinstance(progress, Mapping) or set(progress) != _PROGRESS_FIELDS:
        raise ValueError("learner checkpoint progress is invalid")
    json_uint(progress["epoch_index"], 32, "epoch_index")
    json_uint(progress["next_batch_index"], 64, "next_batch_index")
    json_uint(progress["optimizer_step"], 64, "optimizer_step")
    if not isinstance(progress["epoch_index"], int) or any(
        not isinstance(progress[name], str)
        for name in ("next_batch_index", "optimizer_step")
    ):
        raise ValueError("learner checkpoint progress encoding is invalid")
    if verify_checkpoint_digest:
        checkpoint_path = verify_descriptor(
            root, manifest["checkpoint"], "checkpoint.ckpt", "learner checkpoint"
        )
    else:
        descriptor = manifest["checkpoint"]
        if (
            not isinstance(descriptor, Mapping)
            or set(descriptor) != {"path", "byte_count", "sha256"}
            or descriptor["path"] != "checkpoint.ckpt"
        ):
            raise ValueError("learner checkpoint descriptor is invalid")
        byte_count = decimal_uint(descriptor["byte_count"], 64, "learner checkpoint byte_count")
        sha256_digest(descriptor["sha256"], "learner checkpoint sha256")
        checkpoint_path = root / "checkpoint.ckpt"
        if (
            checkpoint_path.is_symlink()
            or not checkpoint_path.is_file()
            or checkpoint_path.stat().st_size != byte_count
        ):
            raise ValueError("learner checkpoint payload is invalid")
    verify_inventory(root, {"manifest.json", "checkpoint.ckpt"}, "learner checkpoint")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return root, manifest, resolved, payload


def _learner_checkpoint(
    root: Path, manifest: dict[str, Any], payload: Mapping[str, Any]
) -> LearnerCheckpoint:
    model_state = {name.removeprefix("model."): value for name, value in payload["state_dict"].items()}
    callbacks = payload.get("callbacks")
    selection_state = isinstance(callbacks, Mapping) and SELECTION_STATE_KEY in callbacks
    return LearnerCheckpoint(
        root, manifest, model_state, selection_state, payload["optimizer_states"][0]
    )


def open_learner_checkpoint(path: str | Path) -> LearnerCheckpoint:
    """Verifies the envelope, identities and payload digest. The framework payload's agreement with
    its manifest was established at publication (`_published`); readers trust it."""
    root, manifest, _, payload = _read(path)
    return _learner_checkpoint(root, manifest, payload)


def _published(path: Path) -> LearnerCheckpoint:
    """Publication validation of a staged checkpoint: runtime evidence, and a framework payload that
    holds the manifest's run, progress, loader, RNG, optimizer and schedule state."""
    root, manifest, resolved, payload = _read(path, verify_checkpoint_digest=False)
    _validate_runtime_evidence(manifest["runtime_evidence"])
    state = payload.get("state_dict")
    if not isinstance(state, Mapping):
        raise ValueError("learner checkpoint framework payload is invalid")
    if not state or any(not name.startswith("model.") for name in state):
        raise ValueError("learner checkpoint model state is invalid")
    sml = payload.get("sml")
    if not isinstance(sml, Mapping) or set(sml) != {
        "training_identity",
        "resolved_run",
        "progress",
        "torch_rng_state",
        "cuda_rng_states",
    }:
        raise ValueError("learner checkpoint framework payload is incomplete")
    if sml["training_identity"] != manifest["training_identity"] or sml["resolved_run"] != resolved:
        raise ValueError("learner checkpoint framework payload is incompatible")
    progress = {
        "epoch_index": manifest["progress"]["epoch_index"],
        "next_batch_index": int(manifest["progress"]["next_batch_index"]),
        "optimizer_step": int(manifest["progress"]["optimizer_step"]),
    }
    if sml["progress"] != progress or payload.get("global_step") != progress["optimizer_step"]:
        raise ValueError("learner checkpoint framework progress is incompatible")
    loops = payload.get("loops")
    if not isinstance(loops, Mapping) or not isinstance(
        loops.get("fit_loop"), Mapping
    ):
        raise ValueError("learner checkpoint framework loop state is invalid")
    fit_loop_state = loops["fit_loop"].get("state_dict")
    if not isinstance(fit_loop_state, Mapping):
        raise ValueError("learner checkpoint fit-loop state is invalid")
    loader_states = fit_loop_state.get("combined_loader")
    if loader_states is not None and loader_states != [
        {
            "epoch_index": progress["epoch_index"],
            "next_batch_index": progress["next_batch_index"],
        }
    ]:
        raise ValueError("learner checkpoint training loader state is incompatible")
    if (
        not isinstance(sml["torch_rng_state"], torch.Tensor)
        or sml["torch_rng_state"].dtype != torch.uint8
        or sml["torch_rng_state"].ndim != 1
    ):
        raise ValueError("learner checkpoint framework RNG state is invalid")
    cuda_rng_states = sml["cuda_rng_states"]
    if manifest["runtime_evidence"]["device_type"] == "cuda":
        if not isinstance(cuda_rng_states, list) or not cuda_rng_states or any(
            not isinstance(state, torch.Tensor) or state.dtype != torch.uint8
            for state in cuda_rng_states
        ):
            raise ValueError("learner checkpoint CUDA RNG state is invalid")
    elif cuda_rng_states is not None:
        raise ValueError("non-CUDA learner checkpoint contains CUDA RNG state")
    if not isinstance(payload.get("optimizer_states"), list) or len(
        payload["optimizer_states"]
    ) != 1:
        raise ValueError("learner checkpoint optimizer state is invalid")
    schedulers = payload.get("lr_schedulers")
    expects_scheduler = resolved["optimization"]["schedule"] is not None
    if not isinstance(schedulers, list) or bool(schedulers) != expects_scheduler:
        raise ValueError("learner checkpoint scheduler state is invalid")
    return _learner_checkpoint(root, manifest, payload)


def validate_warm_start(
    resolved_run: Mapping[str, Any], checkpoint: LearnerCheckpoint | WeightsCheckpoint
) -> None:
    """Same model config; a weights-file parent gives fresh AdamW moments."""
    initialization = resolved_run["initialization"]
    if initialization["kind"] != "warm_start":
        raise ValueError("train_warm_start requires warm_start initialization")
    if initialization["checkpoint"] != checkpoint.artifact_ref:
        raise ValueError("warm-start checkpoint reference does not match the artifact")
    if resolved_run["model"]["resolved_config"] != checkpoint.model_config:
        raise ValueError("warm-start checkpoint has an incompatible PV model")
    # Inherited moments are bias-corrected under the parent's betas.
    if isinstance(checkpoint, LearnerCheckpoint) and (
        resolved_run["optimization"]["adamw"]["betas"]
        != checkpoint.manifest["resolved_run"]["optimization"]["adamw"]["betas"]
    ):
        raise ValueError("warm-start checkpoint was trained with different AdamW betas")


__all__ = [
    "LearnerCheckpoint",
    "SELECTION_STATE_KEY",
    "WeightsCheckpoint",
    "export_checkpoint_actor",
    "export_nnue_checkpoint",
    "export_onnx_model",
    "load_eat_model",
    "open_learner_checkpoint",
    "open_model_checkpoint",
    "publish_checkpoint",
    "validate_cache",
    "validate_warm_start",
]
