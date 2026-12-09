"""Open `sml-eat-onnx-v5` or `sml-nnue-actor-v1` actors without the training stack; both expose
`native`, a `cppsml::ActorSource` description."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from splendor_ai.artifacts.envelope import open_manifest
from splendor_ai.artifacts.kinds import EAT_ONNX_KIND, NNUE_ACTOR_KIND
from splendor_ai.bindings.execution import native_inference_uses_gpu
from splendor_ai.eat.actor import OnnxModelArtifact, open_onnx_model
from splendor_ai.nnue.actor import NnueActorArtifact, open_nnue_actor

PublishedActor = OnnxModelArtifact | NnueActorArtifact


def open_actor(path: str | Path) -> PublishedActor:
    root = Path(path).absolute()
    try:
        opened = open_manifest(root, "actor")
        kind = opened[1].get("artifact_contract")
    except (OSError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"{root} holds no actor manifest") from error
    if kind == EAT_ONNX_KIND:
        return open_onnx_model(root, opened=opened)
    if kind == NNUE_ACTOR_KIND:
        return open_nnue_actor(root, opened=opened)
    raise ValueError(f"{root} holds no supported actor: {kind!r}")


def located_actor(
    reference: Mapping[str, str], location: str | Path | PublishedActor, role: str
) -> PublishedActor:
    """A locator holding another artifact is an error naming `role`."""
    actor = (
        location if isinstance(location, OnnxModelArtifact | NnueActorArtifact)
        else open_actor(location)
    )
    if actor.artifact_ref != dict(reference):
        raise ValueError(f"{role} locator does not match its artifact reference")
    return actor


def actors_use_gpu(actors: Iterable[PublishedActor | None]) -> bool:
    """ONNX Runtime on GPU: drivers then give each worker its own sessions."""
    return any(
        actor is not None and actor.uses_onnx_runtime for actor in actors
    ) and native_inference_uses_gpu()


__all__ = ["PublishedActor", "actors_use_gpu", "located_actor", "open_actor"]
