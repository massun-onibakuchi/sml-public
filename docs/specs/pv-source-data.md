---
title: Policy-Value Source Data
description: Feature-free episode storage, target provenance, alignment, and publication guarantees.
date: 2026-09-16
status: active
tags: [specs, data, ml]
---

# Policy-Value Source Data

## Scope and ownership

`sml-supervised-pv-data-v3` and `sml-self-play-pv-data-v9` are complete,
feature-free two-player episodes: Parquet episode/decision tables and a JSON
manifest. [Experiment system](experiment-system.md) owns artifact envelopes,
starts, seeds, composition, and paired-cap eligibility; [staged actions](../../extern/splendor-game/docs/specs/staged-actions.md)
owns decisions/choice order; [search](search.md) owns searched targets;
[observations](../../extern/splendor-game/docs/specs/observations.md) owns what a row may contain about hidden cards.

A source has one start-source kind. Supplied continuations retain absolute ply and fresh
episode draws. Readers check supported game/decision contracts before preparation.
Groups contain one seat-rotated orientation per seat (two in today's two-seat game)
sharing a start coordinate and distinct episode seeds; splitting never separates them.

## Artifact layout and physical rules

Only `manifest.json`, `episodes/part-NNNNN.parquet`, and
`decisions/part-NNNNN.parquet` are present. Parts use Zstandard, contiguous
five-digit ordinals, and lexical descriptor order. Shared path/digest/publication
rules belong to [artifact identity](experiment-system.md#artifact-identity-and-publication).
Episode order is `(group_id, orientation)`; decision order adds `decision_ordinal`.
A decision part never splits an episode.

Arrow schema types, nullability and fixed semantic lengths are authoritative; readers
reject unknown schemas/enum codes and verify payload integrity. State layout is owned by
[native Arrow schemas](../../cppsml/src/arrow/schema.cpp);
[experiment system](experiment-system.md#artifact-identity-and-publication) owns JSON
integers and payload descriptors.

Generation may window consecutive groups or stream finished episodes to bound memory,
but the same rows MUST produce identical part bytes regardless of window or stream
boundaries. Recompression may preserve table semantics while changing artifact identity.

## Decision tables

A row represents a pre-choice MAIN or CLEANUP decision with more than one legal choice,
subject to the teacher post-draw exclusion below. Other decisions execute without rows;
an episode may have zero rows. Each row binds group/orientation, contiguous recorded
ordinal, the actor's observation of the decision and its phase, selected key, count,
and aligned policy target.
Supported schemas are `sml-pv-decisions-v3` and `sml-self-play-pv-decisions-v9`.

The native [Arrow schema](../../cppsml/src/arrow/schema.cpp) owns field types.
Shared row fields bind group/orientation, recorded ordinal, observation, phase,
candidate count, selected key and policy target.

`sml-candidate-policy-target-v1` is a float32 distribution in authoritative staged
choice order: finite, nonnegative, sum within `1e-5` of one under float64 accumulation.
Regeneration from the observation must yield the stored count and nonempty unique
keys, with exactly one selected-key match. CLEANUP is post-primary/post-draw.
Coordinates are unique; rows satisfy [observation noninterference](../../extern/splendor-game/docs/specs/observations.md#noninterference).

Self-play additionally records candidate keys, raw/noise visit counts and totals, root
value/priors/evaluator value, completed root/model simulations, turn ordinal, full-search
class, root resolution and per-choice mean action values. Fast rows carry no training target.

Key/visit/prior lists have choice-count length. Preserve:

- Saved/regenerated keys match exactly in order; every aligned list has choice count length.
- Noise visits are nonnegative and at most raw visits; totals are sums. Gumbel and
  CLEANUP-allocation roots have zero noise attribution.
- Root value is finite in `[-1,1]`, acting-seat relative. Completed simulations measure
  this invocation, while visits may include reuse. The manifest search identifies
  every row's algorithm; no per-row algorithm tag is needed.
- MAIN/CLEANUP of one turn share `observation.game_ply - start_game_ply`, below turn count.
- Root priors are finite, nonnegative and sum within `1e-4` of one; they are diagnostics,
  never training targets. Model simulations are zero when the actor conceals no card.
- A mean action value is the choice's backed-up acting-seat utility total over its root
  visits, in `[-1,1]`, null exactly where the root never visited the choice. With the visits
  and priors it is what [improvement targets](search.md#gumbel-alphazero) are computed from
  offline; it is evidence, never a stored target.
- Stored targets remain authoritative.
  [Training target transformations](model-training.md#prepared-rows-and-objective)
  operate at preparation without rewriting sources.
  The published target is the round-to-nearest float32 narrowing of the search's float64
  target. Masses that round to zero stay zero (no floor, no replacement mass), so Gumbel
  improved and CLEANUP targets may give zero mass to a visited choice. Ordinary PUCT raw-visit
  and resolved targets keep every positive mass. Float64 targets are not PV data.

## Episode tables

`sml-supervised-pv-episodes-v1` and `sml-self-play-pv-episodes-v2` retain group/orientation,
start coordinate, episode seed, decision count, terminal reason, winner and physical-seat
prestige/purchased-card tie-break facts. Supervised episodes add seat teacher indices;
self-play adds starting absolute ply and completed turn count.
Groups are contiguous from zero and contain exactly orientations 0 through seats - 1.
Cap termination has null winner. Turn count includes forced/terminal turns and equals
final absolute ply minus start ply.

Supervised episodes reference exactly two seat teacher indices. The acting seat's
teacher produced both target and selected action at every exposed decision, MAIN and
CLEANUP alike; there are no per-decision teacher mixtures or value estimates. A
decision's target is the distribution the teacher sampled from, over its legal choices
from the actor's view at that decision: a CLEANUP after a draw is chosen, and recorded,
knowing the drawn card. Choices outside the teacher's support stay present with zero
target mass.

Self-play uses one generator actor/search for both seats and all episodes.
Terminal WDL (`sml-terminal-wdl-v1`) is derived during preparation in acting-seat
`[loss, draw, win]` perspective, not duplicated in decision rows or inferred from margins.

## Manifest

The closed envelope is owned by [envelope.py](../../splendor_ai/sources/envelope.py).
It binds artifact/game/catalog/decision/target/seed contracts, safety limit, start source,
execution root, group/decision counts, table schemas/descriptors and source provenance.
Total decision count is positive even though individual episodes may have no rows.
Supplied references match game, catalog, decisions and safety limit; table boundaries
and exact bytes are identity-bearing.

### Supervised source

[supervised.py](../../splendor_ai/sources/supervised.py) owns teacher generation requests
and `teacher_play` provenance.

Matchups execute in array order with contiguous prefix-sum group ranges. Teacher A is
player 0 and teacher B player 1; player `p` occupies seat `(p + orientation) mod seats`. Deduplicate configurations
by contract/canonical-config SHA-256 in first-appearance order, examining A then B;
indices are contiguous from zero, all referenced and unique.
Resolved [teacher](rule-policy.md#resolution) JSON is exact provenance.

### Self-play source

[self_play.py](../../splendor_ai/sources/self_play.py) owns `search_self_play` provenance:
one leaf-law generator of either [actor kind](experiment-system.md#actors), supported
resolved search, optional [playout cap](self-play-loop.md#playout-cap), and nullable loop
identity/generation.

## Publication invariants

Before installation, writers establish schemas, counts, list coverage, and complete
cross-table semantics:

- Every declared group/orientation and contiguous decision row exists exactly once.
- Native play starts at the declared source/coordinate with correctly derived seeds;
  seat-swapped teachers reverse indices and self-play keeps one generator/search.
- Rows are exactly the eligible decisions in execution order; choice keys/targets
  arise from one authoritative choice list and conform to policy/search semantics.
- Applied choices, owed draws, completed-ply/actor transitions, and final reason,
  winner, prestige, purchased-card counts, and turn count reconcile with native play.

Consumers check only envelopes and their
[preparation boundary](experiment-system.md#composition-split-and-sampling), not episode
replay or repeated producer validation. Field meaning/type/nullability/order, target
meaning, or digest changes require a new schema/artifact contract.
