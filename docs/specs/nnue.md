---
title: Tonkotsu NNUE-Form Actor
description: Sparse state and choice rows, integer value and policy networks, the actor evaluator, weights artifacts, fitting and the native/Python boundary of the NNUE-form actor.
date: 2026-11-20
status: active
tags: [specs, model, features, search]
---

# Tonkotsu: NNUE-form actor

## Scope

An actor whose networks read sums of table rows selected by sparse facts about a decision,
followed by small integer arithmetic: a value network, a policy network over the decision's
legal choices, and the search evaluator that joins them. It is the second model family beside
the [EAT](model-training.md); it shares no feature, weight or artifact contract with it, and
its published actor enters every operation an EAT actor does through the
[actor capability](experiment-system.md#actors). This spec owns the rows, the arithmetic,
the actor artifact, the fitting boundary and what each may claim.

## Rows

### State rows

[rows.hpp](../../cppsml/include/cppsml/nnue/rows.hpp) owns
`sml-nnue-rows-v1`: families, caps, index arithmetic and the meaning of every row
(`NnueRowLayout::rows`).

- **Input.** One decision as one seat knows it (a `PlayerView`, MAIN or CLEANUP), of two to
  four seats. Nothing else is read; a reserve the view cannot identify is its tier.
- **Frames.** A decision yields one frame per seated seat. Frame `j` is seat
  `(actor + j) mod N`; inside a frame a seat-indexed fact is addressed by its offset from the
  frame's seat. Every frame holds the same knowledge. Renaming seats leaves every frame
  unchanged.
- **One row per fact.** A count activates one row (its value's), a seat and a card one
  relation row (their deficit's), so the first layer costs one row per fact. A frame never
  lists a row twice.
- **Seat counts.** A layout holds `seat_offsets` offsets and serves any decision of at most
  that many seats. Nothing but the layout's size depends on it.
- **Relations.** A card's deficit for a seat is `purchase_deficit`
  ([purchase.hpp](../../cppsml/include/cppsml/common/purchase.hpp)), zero exactly when the
  engine offers the seat that purchase; a noble's is `noble_deficit`. Rule policies and
  proof bounds read the same two functions.
- **Not rows.** Slot positions, physical seat numbers, ply counters, deck order,
  purchase-turn bounds and score envelopes.

The EAT's [feature contract](features.md) excludes derived shortfalls because attention
relates entities itself. An additive first layer cannot: a relation between a seat and a card
exists for it only as a row, so this layout carries them.

### Choice rows

[choice_rows.hpp](../../cppsml/include/cppsml/nnue/choice_rows.hpp) owns
`sml-nnue-choice-rows-v1`: a legal choice described in the vocabulary of the state.

- **Layout.** The state layout of the same `seat_offsets`, then identity rows
  (`NnueChoiceLayout::identity_rows`). A choice row and a frame row with one index mean one
  fact.
- **Consequence.** A choice's consequence rows are the actor's frame after the choice's
  deterministic effect minus the actor's frame before it: +1 for a row it adds, −1 for a row
  it removes. The effect is the primary's tokens, payment, card and reserve; the noble the
  turn claims (its prestige whenever one is eligible, its rows once it is known which); a
  vacated market slot; and the deck card that will refill it or fill a blind reservation.
  The refilled card itself is chance and is not a row. A take's effect already nets its
  returns; a reservation whose gold makes eleven tokens is described before its return, which
  is the CLEANUP decision's.
- **Identity.** What kind of choice it is and how it is made: the take's shape, a blind
  reservation's tier, gold paid, a cleanup's returns and noble, the number of nobles a MAIN
  choice makes claimable. The card a choice buys or reserves is named by its consequence.
- **Order and knowledge.** One row list per supplied choice, in the supplied order; nothing
  the view does not hold is read.
- **Cost.** The extractor recomputes only the rows a choice can change: the rows every frame
  shares, the actor's own rows, and other seats' relations to a card or noble that leaves
  the board. The definition above is the oracle it is tested against.

## Networks

### Value

[network.hpp](../../cppsml/include/cppsml/nnue/network.hpp) owns
`sml-nnue-value-v1`.

- Each frame's accumulator is the bias plus its active rows (int16). A shared tail of two
  clipped layers and a linear output reads a frame's clipped accumulator beside the mean of
  the other frames' and scores the frame's seat (int32). The softmax of the scores over the
  seated seats is their expected win shares.
- Nothing in the network depends on the seat count. A consumer that needs utilities applies
  the engine's outcome law to the shares, `(N * share - 1) / (N - 1)`, which is linear, so the
  result is the expectation of the law [search](search.md#utilities) uses at terminals.

### Policy

[policy.hpp](../../cppsml/include/cppsml/nnue/policy.hpp) owns
`sml-nnue-policy-v1`.

- An accumulator of the actor's frame on the policy's own table, clipped (`h`). Each choice
  row `r` has a score `<E_r, h>` plus its bias, `E` an action table as wide as the
  accumulator; a choice's logit is the signed sum of its rows' scores, and the softmax of the
  logits over the supplied choices is the policy (a leaf policy law). A logit is therefore a
  bilinear score of the decision and the choice's consequence: linear in the rows a choice
  changes, nonlinear in the decision.
- A row shared by several choices is scored once per evaluation.

### Arithmetic

[arithmetic_internal.hpp](../../cppsml/src/nnue/arithmetic_internal.hpp) is shared by
both networks.

- **No overflow by construction.** The accumulator bound sums, per lane, the largest
  admissible rows of the row layout's exclusion groups; the quantizer chooses the table's
  scale from it and a network refuses weights whose bound exceeds int16. Tail layers and
  choice rows are refused when a dot product with clipped activations could leave int32.
- Table int16 at `127 << f`, activation `clamp(acc >> f, 0, 127)`, int8 layers and int16
  choice rows at power-of-two scales. A choice row's score and a choice's logit are float.
- Evaluation is stateless and safe from any number of threads. A decision's accumulators are
  rebuilt from its rows; none is carried between decisions.
- The float forms and their integer roundings agree to rounding error, measured per export
  (below).

## Actor

[actor.hpp](../../cppsml/include/cppsml/nnue/actor.hpp): `NnueActorEvaluator`
extracts a decision's frames once, scores every seat's utility with the value network and the
supplied choices with the policy network, each only when the input's
[need](search.md#contract) reads it. A utility-only input defers its logits: a decision's
policy costs several times its value, and search reads the priors of only about a quarter
of the entries it expands. Both networks must index one row layout and one
catalog. Its identity is the actor artifact's payload digest; a caller that memoizes
evaluations follows [search's](search.md#seeds-and-reuse) identity rules. It is stateless and
shared by every driver worker.

## Artifacts

`sml-nnue-actor-v1` is one directory: `value.nnue`, `policy.nnue` and a `manifest.json`
([nnue/actor.py](../../splendor_ai/nnue/actor.py) reads it,
[nnue/export.py](../../splendor_ai/nnue/export.py) publishes it).

- `value.nnue` is written and read only by `save_nnue` and `NnueNetwork::load`;
  `policy.nnue` only by `save_nnue_policy` and `NnuePolicyNetwork::load`. A file binds its
  model contract, its row contracts and the catalog digest; loading against another
  catalog, a truncated file or trailing bytes fails.
- The manifest binds the row, choice-row, value and policy contracts, the catalog digest,
  the layout's seat offsets, each network's shapes, the scales its quantizer chose, the
  accumulator bound and its file's descriptor, the optional source checkpoint and
  `payload_sha256` under the [shared envelope](experiment-system.md#artifact-identity-and-publication).
  A reader rejects a contract this build does not implement.
- Each network's integer check is measured on the artifact's own files: for the value, the
  largest and mean difference between the integer and float win shares of the actor; for
  the policy, the share of check decisions whose first-maximum choice differs, the mean KL
  divergence of the integer policy from the float one, and the largest logit difference.

## Fitting

NNUE models train through the shared [preparation](experiment-system.md#artifacts-cache-and-overlapping-units)
and [learner](model-training.md#resolved-training-run): one `sml-training-run-v5` whose model
is `sml-nnue-policy-value-v1` ([nnue/config.py](../../splendor_ai/nnue/config.py): the
layout's seat offsets, the value's width and two hidden widths, the policy's width) fits the
value and policy networks jointly, with the learner's split, sampling, schedule, checkpoints,
resume and selection. [nnue/model.py](../../splendor_ai/nnue/model.py) owns the float
networks and row sharing.

- **Features.** The run's preparation reads `{contract: sml-nnue-choice-rows-v1, seat_offsets}`
  of its model's layout. A cache segment holds each admitted decision's frames (active state
  rows) and choices (signed choice rows, in the engine's choice order, checked against the
  regenerated choice keys) beside the shared targets
  ([features.py](../../splendor_ai/preparation/features.py)); extraction runs natively once
  per source, and a batch is gathered natively, one copy per decision's span.
- **Sharing is a training choice.** Every inference table is a fixed linear map of the
  fitted parameters, derived from the native row tables (`nnue_row_table_arrow`,
  `nnue_choice_row_table_arrow`) alone: a count's rows are increments; a card relation row
  is the sum of two parameters chosen by the card's tier and bonus colour and by its
  prestige; every other row is free. Changing the map changes neither a layout nor a weights
  file. The map is part of a model's state, so a checkpoint reopens without the catalog.
- **Objective.** The stored or noise-cleaned policy target's cross-entropy against the
  policy over the legal choices, plus `value_loss_weight` times the cross-entropy between
  target and predicted win shares of the two seats: the actor's target is its terminal win
  plus half a draw, mixed with `(1 + root_value) / 2` under `search_value_mix`. The value's
  tail weights are kept inside the int8 range after every step. A softened policy target
  reads EAT features and does not apply; checkpoint row metrics describe EAT WDL heads.
- **Export.** `export-nnue` publishes a checkpoint as an actor whose integer checks run on
  decisions of a named PV source; `source_checkpoint` binds the checkpoint.
  The [self-play loop](self-play-loop.md) exports its selected checkpoint against that
  generation's self-play source and plays the resulting integer actor.
- **Throughput.** Accumulators are gathered sums of table rows, and a policy batch scores
  every choice row once per decision before summing each choice's signed rows.

## Boundaries

- Native code owns rows, arithmetic, rounding and the weights files. Python owns parameter
  sharing, the float networks and the fits; it never restates a row index, a scale or a file
  layout.
- Bulk paths are Arrow streams and typed buffers
  ([arrow/nnue.hpp](../../cppsml/include/cppsml/arrow/nnue.hpp)): a decision stream
  in; frames, choice rows, win shares, logits or row tables out; weights as contiguous
  float32 buffers. No decision, frame, choice or row is a Python object in transit.
- `cppsml_nnue` owns rows, integer networks, their weights files and the actor. It links
  only the engine and cppsml's common helpers; the actor implements the seat-indexed
  [evaluator interface](../../cppsml/include/cppsml/common/evaluator.hpp) without depending
  on a search algorithm, EAT, ONNX Runtime or Arrow. The
  [actor capability](../../cppsml/include/cppsml/actor/actor.hpp) opens it from an actor's
  two weights files for every driver.

## Verification

- [nnue_test.cpp](../../cppsml/tests/nnue_test.cpp): state rows against the engine's legal
  purchases at two, three and four seats; seat renaming; noninterference of concealed
  reserves; choice rows against the engine's own step (primary effect, draw, the turn's
  noble) at two to four seats; integer against float value and policy; overflow rejection;
  weights round trips; the actor's utilities and logits.
- [test_nnue.py](../../tests/test_nnue.py): batching independence of the Arrow paths;
  choice rows and keys in the recorded choice order; parameter sharing against the row
  tables; cached rows gathered across segments equal to native extraction; a learner fit;
  the exported actor's integer checks and payload integrity; the actor searching and
  playing raw in an arena and generating self-play by reference.
