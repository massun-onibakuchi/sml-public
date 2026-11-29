"""The artifact kinds a manifest publishes and an artifact reference names.

A published artifact states its kind once in its own manifest, and every
reference to it repeats that kind. Producers and validators of both spellings
read the identity from here so that a reference and the manifest it points at
cannot disagree.
"""

from __future__ import annotations

EAT_ONNX_KIND = "sml-eat-onnx-v5"
NNUE_ACTOR_KIND = "sml-nnue-actor-v1"
# Published policy-value actors: every kind a model policy, arena, self-play run or
# board may play.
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
