---
title: U Semantic Feature Schema
description: Actor-view information with relative seats, concealed reserves, tier summaries and the unknown pool; deliberate exclusions, semantic routing, and feature invariance.
date: 2026-10-23
status: active
tags: [specs, ml, features]
---

# U Semantic Feature Schema

## Boundary

`sml-eat-semantic-v5` encodes a [staged decision](../../extern/splendor-game/docs/specs/staged-actions.md) as its
[actor view](../../extern/splendor-game/docs/specs/observations.md), with authoritative ordered choices. Preserve CLEANUP's
temporary excess holdings and reached target; do not coerce it into a MAIN state.

### Privileged view

A `reveal` view uses the same layout and candidate tensors. It fills other
seats' concealed card attributes, keeps their concealment flags, and reduces the unknown
pool to the physical deck (`U == D`). Training reads it of recorded worlds; a search reads
it only of its own simulated worlds ([world-valued leaves](search.md#world-valued-leaves)). [Observations](../../extern/splendor-game/docs/specs/observations.md#observation) owns permission to use it.

The public extractor validates external decisions; the search adapter trusts
producer-valid successors and hidden worlds from its validated root. Its input is any
decision table carrying the staged-decision `observation` and `decision_phase` fields;
other columns are ignored.

Inputs are actor-relative: actor first, relative reserve ownership/starting-seat
relation. Physical seat swaps preserving that position produce identical tensors.
The representation is deliberately lean: derived additions require evidence of
benefit, not merely availability in source state.

The native extractor owns the layout
([features.hpp](../../cppsml/include/cppsml/eat/features.hpp)): Python
consumers read every dimension, row base, column base and reference range from the
extension and restate none, so a seat-count change edits one place.

The per-decision Python adapter returns writable, independently owned NumPy arrays;
advancing or destroying the episode does not invalidate them. Numeric payloads cross
as native buffers, not temporary Python scalar sequences. Masks use normalized boolean
storage without an intermediate integer-array copy.

## Information contract

Retain rules-relevant information:

- Every seat's tokens, bonuses, prestige, reserve occupancy and known contents, and
  starting-player relation, each seat and each reserved card tagged with its relative
  seat (the actor is seat 0, the next seat in turn order seat 1, …). A concealed reserve
  the actor owns keeps every attribute with the concealed flag; another seat's concealed
  reserve is a card row carrying only its owner, its tier and the flag.
- Bank, market, visible nobles, and the semantic membership of the actor's unknown pool
  per tier: the deck plus every other seat's concealed card of that tier. Each tier's
  summary carries the pool size `U` and the physical deck count `D = U − H`, where `H`
  counts the other seats' concealed reserves of that tier the actor cannot identify: `D`
  decides whether a blind reservation is legal and how many draws remain, so it is stated
  rather than left for the model to infer from counts.
- Decision phase; each choice's effect type, complete resource movement, its target (a
  card, or the tier summary a blind reservation draws from), its chosen noble, and MAIN's
  eligible nobles after primary.

Deliberate exclusions and rationale:

- IDs, physical seats/slots, action keys, deck order, and future draws are not
  trainable semantics. Use card/noble attributes; keys are alignment metadata and
  row indices route references, never embeddings of identity.
- Purchased-card count and total holdings are sums of retained vectors. Claimed-noble
  count adds no future dynamics once prestige and remaining nobles are retained.
  Do not add actor/opponent comparisons or deterministic post-action states.
- Target 15 and reserve-without-gold are fixed rule constants, not variable inputs.
  Trigger/trigger-seat state follows from prestige and starting-player relation.
- Ply, remaining/max plies, terminal reason, and owed-draw state are excluded.
  `max_game_plies` is a harness truncation, not the ordinary objective: search/episodes
  adjudicate it without network evaluation. Exposing it would teach a cap-dependent game.
- Do not collapse entity relations into card-level noble-demand summaries: individual
  noble requirements retain that structure. Noble prestige is fixed three, so noble rows
  write zero in the shared prestige column.
- Per-seat discounted costs and noble shortfalls (`max(requirement − bonuses, 0)`) are
  rectifications of retained vectors and are not inputs: the model relates a card's cost
  to each seat's bonuses through attention, as it relates every other pair of entities.

Bank tokens are the state's own; `validate_state` owns token conservation and the supply,
so the extractor restates neither. Bank remains an explicit entity.

Use the [game's color order](../../extern/splendor-game/docs/specs/staged-actions.md#game-rules); cost/bonus/requirement vectors
omit gold. Nominal fields are one-hot; absence uses masks. Fixed divisors are reference
scales, not clipping or validity limits: prestige `/15`, reserve count `/3`, and all
additive token/bonus/cost/requirement/net-delta quantities `/7`, including bank.
One additive semantic unit has the same divisor across entity kinds.

## Arrow interface

The native [layout](../../cppsml/include/cppsml/eat/features.hpp) owns dimensions,
row/column offsets and reference ranges. The Arrow row carries:

| Field | Meaning |
| --- | --- |
| `entity_tokens`, `entity_masks` | float32 semantic rows and presence |
| `candidate_action_tokens` | float32 effect and resource movement per choice |
| `entity_reference_indices` | int64 target/noble references; absent `-1` |
| `action_keys` | Ordered alignment metadata, outside the model |
| `decision_context` | float32 one-hot `[main,cleanup]` |
| `eligible_nobles` | MAIN eligibility per choice; false on CLEANUP |
| `unknown_cards` | Card-id-indexed membership of the actor's unknown pool |

A batch adds one pool table `pool_card_tokens` `[90, 45]` (float32): each catalog
card's entity row as a pool member, its attributes with the `unknown` zone, indexed by
card id (`eat_pool_card_tokens`). It is the same in every decision, so a decision
carries only its membership and a consumer embeds the table once per batch; the
prepared cache stores it once beside its per-row arrays.

A batcher may pad legal-choice count `K>=1`, adding a legal-action mask: zero candidate rows, `-1` reference
pairs, false eligible sets, empty keys. Normalize policy only over legal entries.

Arrow extraction preserves input batches and row order, rejects empty streams and
batches exceeding int32 list offsets, and equals per-decision extraction.
`splendor_ai.eat.features.extract_feature_columns` exposes that output to preparation
and analysis as native-typed NumPy columns: one row per decision or per candidate,
with candidate offsets and ordered Arrow action keys. Consumers align independent
labels with these rows; they do not reinterpret feature widths or dtypes.

## Entity layout

Entity blocks are bank, actor-relative seats, market, nobles, each seat's reserves,
and always-present tier summaries. Each row carries kind, relative seat/owner, zone,
tokens, bonuses, prestige, reserve count, tier, card bonus/cost, noble requirements,
starting-player and concealment flags, and normalized tier counts `U` and `D`.
Only applicable fields are populated.

The unknown pool uses membership over the shared pool table, not per-decision entity
rows. Membership preserves both semantic composition and count.

Within each unordered block, canonicalize present rows lexicographically by semantic
content; unused suffix rows are zero/masked. Block positions are routing, not game
semantics.

## Candidate layout

Candidates encode effect `[buy,reserve,resource_only]` and normalized signed movement
`token_delta-payment`, not complete-turn afterstates or duplicate payment fields.
Visible/reserved buys map to `buy`, either reservation to `reserve`, and take/no-op/pass
to `resource_only`; CLEANUP encodes negative return and selected noble.

References gather a target card or blind-reservation tier summary, and a noble.
MAIN supplies its eligible-noble set; CLEANUP supplies its selected noble. Remap both
through entity canonicalization; null never resolves to padding. Do not duplicate
target attributes in candidate rows: references distinguish which object is acted on.

Reordering choices only reorders corresponding policy outputs. Reordering entities
with remapped references/eligible sets leaves logits unchanged.

## Model consumption

[Model and training](model-training.md#u-policy-value-evaluator) owns relational encoding,
phase/noble routing, candidate-independent attention, and actor-relative WDL readout.
The extractor supplies information and alignment; it does not choose model topology.
