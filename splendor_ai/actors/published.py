"""Open published actors of any model family without importing the training stack.

An actor is an EAT ONNX graph (`sml-eat-onnx-v5`) or a pair of NNUE integer networks
(`sml-nnue-actor-v1`). Both expose `artifact_ref`, `uses_onnx_runtime` and `native`, the
description native drivers open as a `cppsml::ActorSource`, so arenas, self-play and boards
compose an actor without naming its family.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from splendor_ai.artifacts.kinds import EAT_ONNX_KIND, NNUE_ACTOR_KIND
from splendor_ai.bindings.execution import native_inference_uses_gpu
from splendor_ai.eat.actor import OnnxModelArtifact, open_onnx_model
from splendor_ai.nnue.actor import NnueActorArtifact, open_nnue_actor

PublishedActor = OnnxModelArtifact | NnueActorArtifact


def open_actor(path: str | Path) -> PublishedActor:
    """The actor published at `path`, opened by the reader of its manifest's kind."""
    root = Path(path).absolute()
    try:
        kind = json.loads((root / "manifest.json").read_bytes()).get("artifact_contract")
    except (OSError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"{root} holds no actor manifest") from error
    if kind == EAT_ONNX_KIND:
        return open_onnx_model(root)
    if kind == NNUE_ACTOR_KIND:
        return open_nnue_actor(root)
    raise ValueError(f"{root} holds no supported actor: {kind!r}")


def located_actor(
    reference: Mapping[str, str], location: str | Path | PublishedActor, role: str
) -> PublishedActor:
    """The actor `reference` names, opened from its execution `location` (or opened there
    already): a locator that holds another artifact is an error naming `role`."""
    actor = (
        location if isinstance(location, OnnxModelArtifact | NnueActorArtifact)
        else open_actor(location)
    )
    if actor.artifact_ref != dict(reference):
        raise ValueError(f"{role} locator does not match its artifact reference")
    return actor


def actors_use_gpu(actors: Iterable[PublishedActor | None]) -> bool:
    """Whether some actor runs on ONNX Runtime under a GPU provider: native drivers then
    give each worker its own sessions and default to GPU-sized batches."""
    return any(
        actor is not None and actor.uses_onnx_runtime for actor in actors
    ) and native_inference_uses_gpu()


__all__ = ["PublishedActor", "actors_use_gpu", "located_actor", "open_actor"]
