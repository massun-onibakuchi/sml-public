"""Read and verify published NNUE actors without importing the training stack
(docs/specs/nnue.md#artifacts)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from splendor_ai import bindings
from splendor_ai.artifacts.envelope import open_manifest, verify_inventory, verify_payload
from splendor_ai.artifacts.identity import manifest_payload_sha256
from splendor_ai.artifacts.kinds import NNUE_ACTOR_KIND, PV_LEARNER_CHECKPOINT_KIND
from splendor_ai.artifacts.scalars import artifact_ref, closed, decimal_uint, sha256_digest
from splendor_ai.nnue.config import NNUE_MODEL_CONTRACT

VALUE_WEIGHTS = "value.nnue"
POLICY_WEIGHTS = "policy.nnue"
MANIFEST_FIELDS = frozenset({
    "artifact_contract",
    "row_contract",
    "choice_row_contract",
    "catalog_sha256",
    "seat_offsets",
    "value",
    "policy",
    "source_checkpoint",
    "payload_sha256",
})
_NETWORK_FIELDS = {
    "value": {"contract", "width", "hidden", "quantization", "integer_check", "weights"},
    "policy": {"contract", "width", "quantization", "integer_check", "weights"},
}
# Seat offsets a row layout may hold (`NnueRowLayout`).
_SEAT_OFFSETS = range(2, 5)


@dataclass(frozen=True)
class NnueActorArtifact:
    """A published NNUE actor: its integer value and policy networks, which index one row
    layout of `seat_offsets` offsets and so play decisions of up to that many seats."""

    root: Path
    manifest: Mapping[str, Any]
    files = ("manifest.json", VALUE_WEIGHTS, POLICY_WEIGHTS)

    @property
    def model_config(self) -> dict[str, Any]:
        value, policy = self.manifest["value"], self.manifest["policy"]
        return {
            "contract": NNUE_MODEL_CONTRACT,
            "seat_offsets": self.seat_offsets,
            "value": {"width": value["width"], "hidden": value["hidden"]},
            "policy": {"width": policy["width"]},
        }

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": self.manifest["artifact_contract"],
            "payload_sha256": self.manifest["payload_sha256"],
        }

    @property
    def seat_offsets(self) -> int:
        return self.manifest["seat_offsets"]

    @property
    def value_path(self) -> Path:
        return self.root / VALUE_WEIGHTS

    @property
    def policy_path(self) -> Path:
        return self.root / POLICY_WEIGHTS

    policy_law = "leaf"
    # Integer arithmetic on the calling thread: no ONNX Runtime, no accelerator.
    uses_onnx_runtime = False

    @property
    def native(self) -> dict[str, str]:
        """The actor as native drivers open it (`cppsml::ActorSource`)."""
        return {
            "family": "nnue",
            "value": str(self.value_path),
            "policy": str(self.policy_path),
            "identity": self.manifest["payload_sha256"],
        }


def _contract_mismatch(manifest: Mapping[str, Any]) -> str | None:
    """Name the first contract of `manifest` this build does not implement."""
    for field, contract in (
        (manifest["row_contract"], bindings.NNUE_ROW_CONTRACT),
        (manifest["choice_row_contract"], bindings.NNUE_CHOICE_ROW_CONTRACT),
        (manifest["value"]["contract"], bindings.NNUE_VALUE_CONTRACT),
        (manifest["policy"]["contract"], bindings.NNUE_POLICY_CONTRACT),
    ):
        if field != contract:
            return f"{field!r} where this build has {contract!r}"
    return None


def open_nnue_actor(path: str | Path) -> NnueActorArtifact:
    """Open a published NNUE actor after checking its envelope, its weights payloads and
    that this build implements its row and network contracts. The native loaders check the
    files' catalog binding and shapes when a driver opens them."""
    root, manifest = open_manifest(path, "NNUE actor")
    if not isinstance(manifest, Mapping) or set(manifest) != MANIFEST_FIELDS:
        raise ValueError("NNUE actor manifest is invalid")
    if manifest["artifact_contract"] != NNUE_ACTOR_KIND:
        raise ValueError("unsupported NNUE actor contract")
    for name, fields in _NETWORK_FIELDS.items():
        closed(manifest[name], fields, f"NNUE actor {name}")
    mismatch = _contract_mismatch(manifest)
    if mismatch is not None:
        raise ValueError(f"NNUE actor does not match this build: {mismatch}; re-export it")
    sha256_digest(manifest["catalog_sha256"], "NNUE actor catalog_sha256")
    seat_offsets = manifest["seat_offsets"]
    if isinstance(seat_offsets, bool) or seat_offsets not in _SEAT_OFFSETS:
        raise ValueError("NNUE actor seat_offsets is invalid")
    if manifest["source_checkpoint"] is not None:
        artifact_ref(
            manifest["source_checkpoint"], PV_LEARNER_CHECKPOINT_KIND, "NNUE source checkpoint")
    for name, weights in (("value", VALUE_WEIGHTS), ("policy", POLICY_WEIGHTS)):
        descriptor = closed(manifest[name]["weights"], {"path", "byte_count", "sha256"},
                            f"NNUE {name} weights")
        if descriptor["path"] != weights:
            raise ValueError(f"NNUE {name} weights descriptor is invalid")
        verify_payload(
            root, weights, decimal_uint(descriptor["byte_count"], 64, f"NNUE {name} byte_count"),
            descriptor["sha256"], f"NNUE {name} weights")
    if manifest_payload_sha256(manifest) != manifest["payload_sha256"]:
        raise ValueError("NNUE actor payload identity is invalid")
    verify_inventory(root, NnueActorArtifact.files, "NNUE actor")
    return NnueActorArtifact(root, manifest)


__all__ = ["NnueActorArtifact", "POLICY_WEIGHTS", "VALUE_WEIGHTS", "open_nnue_actor"]
