"""Read and verify published ONNX actors without importing model implementations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from splendor_ai.eat.config import (
    EAT_CHECKPOINT_CONTRACT, EAT_MODEL_CONTRACT, eat_interface, policy_law,
    resolve_eat_model_config,
)
from splendor_ai.eat.layout import EAT_INPUT_CONTRACT
from splendor_ai.artifacts.envelope import open_manifest, verify_inventory, verify_payload
from splendor_ai.artifacts.kinds import EAT_ONNX_KIND, PV_LEARNER_CHECKPOINT_KIND
from splendor_ai.artifacts.scalars import artifact_ref, decimal_uint
from splendor_ai.artifacts.identity import (
    canonical_json_bytes, manifest_payload_sha256, sha256_bytes,
)


@dataclass(frozen=True)
class OnnxModelArtifact:
    root: Path
    manifest: Mapping[str, Any]
    files = ("manifest.json", "model.onnx")

    @property
    def model_config(self) -> Mapping[str, Any]:
        return self.manifest["model_config"]

    @property
    def artifact_ref(self) -> dict[str, str]:
        return {
            "kind": self.manifest["artifact_contract"],
            "payload_sha256": self.manifest["payload_sha256"],
        }

    @property
    def policy_law(self) -> str:
        """How the graph's policy scores become the actor's policy (its model
        configuration's law); every consumer reads its logits under it."""
        return policy_law(self.manifest["model_config"])

    uses_onnx_runtime = True

    @property
    def native(self) -> dict[str, str]:
        """The actor as native drivers open it (`cppsml::ActorSource`)."""
        return {
            "family": "eat",
            "graph": str(self.root / "model.onnx"),
            "law": self.policy_law,
            "identity": self.manifest["payload_sha256"],
        }


def _contract_mismatch(manifest: Mapping[str, Any]) -> str | None:
    """Name what differs between a manifest's contracts and interface and this build's."""
    for field, contract in (
        ("artifact_contract", EAT_ONNX_KIND),
        ("feature_contract", EAT_INPUT_CONTRACT),
        ("model_contract", EAT_MODEL_CONTRACT),
    ):
        if manifest[field] != contract:
            return f"{field} is {manifest[field]!r}, expected {contract!r}"
    actual = manifest["interface"]
    interface = eat_interface()
    if actual == interface:
        return None
    if not isinstance(actual, Mapping):
        return "interface is not an object"
    if actual.get("contract") != interface["contract"]:
        return f"interface is {actual.get('contract')!r}, expected {interface['contract']!r}"
    differing = []
    for key in sorted(interface.keys() | actual.keys()):
        if actual.get(key) == interface.get(key):
            continue
        members = actual.get(key)
        if (
            key not in {"inputs", "outputs"}
            or not isinstance(members, list)
            or not all(isinstance(t, Mapping) and isinstance(t.get("name"), str) for t in members)
        ):
            differing.append(key)
            continue
        declared = {tensor["name"]: tensor for tensor in members}
        built = {tensor["name"]: tensor for tensor in interface[key]}
        names = sorted(
            name for name in declared.keys() | built.keys() if declared.get(name) != built.get(name)
        )
        differing.extend([f"{key} {name}" for name in names] or [f"{key} order"])
    return f"{interface['contract']} declarations differ: {', '.join(differing)}"


def open_onnx_model(path: str | Path) -> OnnxModelArtifact:
    root, manifest = open_manifest(path, "ONNX artifact")
    fields = {
        "artifact_contract",
        "feature_contract",
        "model_contract",
        "model_config",
        "model_config_sha256",
        "interface",
        "source_checkpoint",
        "graph",
        "payload_sha256",
    }
    if not isinstance(manifest, Mapping) or set(manifest) != fields:
        raise ValueError("ONNX manifest is invalid")
    mismatch = _contract_mismatch(manifest)
    if mismatch is not None:
        raise ValueError(
            f"ONNX artifact does not match this build: {mismatch}; "
            "re-export its source checkpoint"
        )
    config = resolve_eat_model_config(manifest["model_config"])
    config_digest = sha256_bytes(canonical_json_bytes(config))
    if (
        manifest["model_config"] != config
        or config["contract"] != manifest["model_contract"]
        or manifest["model_config_sha256"] != config_digest
    ):
        raise ValueError("ONNX model configuration is invalid")
    artifact_ref(
        manifest["source_checkpoint"],
        {PV_LEARNER_CHECKPOINT_KIND, EAT_CHECKPOINT_CONTRACT},
        "ONNX source checkpoint",
    )
    graph = manifest["graph"]
    if (
        not isinstance(graph, Mapping)
        or set(graph) != {"path", "byte_count", "sha256"}
        or graph["path"] != "model.onnx"
    ):
        raise ValueError("ONNX graph descriptor is invalid")
    byte_count = decimal_uint(graph["byte_count"], 64, "ONNX graph byte_count")
    verify_payload(root, "model.onnx", byte_count, graph["sha256"], "ONNX graph")
    if manifest_payload_sha256(manifest) != manifest["payload_sha256"]:
        raise ValueError("ONNX payload identity is invalid")
    verify_inventory(root, OnnxModelArtifact.files, "ONNX artifact")
    return OnnxModelArtifact(root, manifest)


def located_onnx_model(
    reference: Mapping[str, str], location: str | Path | OnnxModelArtifact, role: str
) -> OnnxModelArtifact:
    """The actor `reference` names, opened from its execution `location` (or opened there
    already): a locator that holds another artifact is an error naming `role`."""
    model = location if isinstance(location, OnnxModelArtifact) else open_onnx_model(location)
    if model.artifact_ref != dict(reference):
        raise ValueError(f"{role} locator does not match its artifact reference")
    return model


__all__ = ["OnnxModelArtifact", "located_onnx_model", "open_onnx_model"]
