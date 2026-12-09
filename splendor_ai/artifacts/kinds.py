"""Artifact kinds, shared by manifests and references so they cannot disagree."""

from __future__ import annotations

EAT_ONNX_KIND = "sml-eat-onnx-v5"
NNUE_ACTOR_KIND = "sml-nnue-actor-v1"
# Every actor kind a model policy, arena, self-play run or board may play.
ACTOR_KINDS = frozenset({EAT_ONNX_KIND, NNUE_ACTOR_KIND})
PV_LEARNER_CHECKPOINT_KIND = "sml-pv-learner-checkpoint-v5"
START_STATE_SET_KIND = "sml-start-state-set-v2"

__all__ = [
    "ACTOR_KINDS",
    "EAT_ONNX_KIND",
    "NNUE_ACTOR_KIND",
    "PV_LEARNER_CHECKPOINT_KIND",
    "START_STATE_SET_KIND",
]
