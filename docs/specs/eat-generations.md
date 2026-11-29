---
title: EAT Generations
description: Search-evidence stores, fit-time targets, window fits, offline metrics, chunked self-play and strength cells of EAT generations.
date: 2026-11-27
status: active
tags: [specs, eat, training, self-play]
---

# EAT Generations

## Scope and ownership

A generation turns [searched self-play](search.md) into a reusable evidence store, a fit and a
strength measurement. [PV source data](pv-source-data.md) owns the source artifact;
[model and training](model-training.md) owns supervised updates and actor export.

## Chunked generation

[`sources/generation.py`](../../splendor_ai/sources/generation.py) plays one generation as
independently published self-play sources. Chunk `(lane, index)` plays a fixed number of opening
groups from execution root `root + 1000·lane + index`; lanes and reruns never repeat games and a
rerun resumes at the first missing chunk. Each root records visits, noise-attributed visits,
priors and per-candidate mean action values, which a fit needs to re-anchor targets. The
operator is the deployed board search with self-play exploration (root noise, opening move
temperature); a different operator is a different generation, not a setting.

## Evidence store

[`evidence/store.py`](../../splendor_ai/preparation/evidence/store.py) owns the columns and the codebook. A
store keeps one row per decision and one per legal candidate:

- **Inputs are exact.** The writer must verify that every row round-trips to the original
  [feature values](features.md) bit for bit, or reject it.
- **Evidence, not labels.** Per candidate: visits `N`, noise visits, mean action values `Q`
  (NaN unvisited), the generator's prior and the generator-anchored target `qpi`; per decision:
  outcome, searched root value, unsearched evaluator value, public progress, phase, ply, seat,
  resolved flag and whether the stored target is the root's raw visit share. Policy targets for
  a fit are made from this evidence (below), so an old generation stays usable under any newer
  prior.
- **Ids.** Game and group ids are unique within a store: the source's ordinal in the build is
  in the high bits. Groups (both orientations of one opening) are the resampling unit.
- **Build.** [`evidence/build.py`](../../splendor_ai/preparation/evidence/build.py) extracts each source
  natively in bounded batches in its own process and concatenates the parts in source order;
  no float intermediate is written, and a finished store or part is reused.
- **Host memory.** Keep stores memory-mapped and shared across readers. Opening, slicing or
  joining stores must not expand their features; expand only the requested batch. For concurrent
  fits, follow the [host working-set limit](../remote-compute.md#choose-a-host).

Optional `reference_*` columns carry a fixed-state reference search over a store's decisions
(visits and values per candidate); metrics read them when present.

### Reuse by experiments

Use the evidence store and [window loader](../../splendor_ai/training/window/data.py) rather
than a study-specific codec or batch packer. Rebuild incompatible storage layouts from the
existing self-play source; do not replay the games.

## Targets at fit time

[`evidence/labels.py`](../../splendor_ai/preparation/evidence/labels.py) owns the formulas.

- **Policy.** On rows whose stored target is the raw visit share,
  `0.9 π̄(N, Q; P_A, v_A) + 0.1 N/ΣN`: `π̄` is the regularised policy PUCT approximates over
  completed, shrunk values; `P_A`, `v_A` are the anchor network's float32 policy and value on the
  row (an ensemble anchor averages its members' distributions). Other rows keep the stored
  target. Anchored at the generator, the target MUST reproduce the stored `qpi` within `1e-4`;
  a fit's label step checks this on the anchor's own generation before training.
- **Value.** Each source uses the [terminal/search WDL mix](model-training.md#prepared-rows-and-objective)
  or supplies a complete target distribution, such as a teacher's WDL.

## Window fit

The [window recipe](../../splendor_ai/training/window/fit.py) selects targets per source in an
ordered window of immutable stores and label files. EAT learner checkpoints and standalone
weights are interchangeable for initialization, anchoring and scoring. Initialization reads
weights only; resume restores the interrupted fit, including its optimizer, EMA and batch order.
A stability retry instead starts from the initial weights at a reduced rate.

- Keep initialization and row-order seeds independently selectable. Each shuffled pass visits
  every selected row once unless the step budget cuts it short.
- Prefetch [packed rows](model-training.md#training-row-layout) as codes for device decoding.
  Materialize targets by batch. Scoring needs no labels and must preserve decision and candidate
  order without keeping the whole store's predictions on device.
- Keep targets, losses and scores in float32 under mixed precision. CUDA compilation applies to
  the packed training forward, not scoring or monitoring.
- Publish final weights and any EMA weights separately from recovery state, alongside the fit
  report and per-set policy and WDL scores.

## Offline metrics

[`window/metrics.py`](../../splendor_ai/training/window/metrics.py) owns the definitions. Statistics
read unresolved MAIN decisions with more than one candidate unless named otherwise. Value is
the win-share log loss in millinats (a draw scores one half), also over every decision and by
the leader's public prestige band. Against a reference search the policy reads
`KL(reference visits ‖ policy)`, the top-1 NLL, the tail share (reference argmax below 1%) and
top-1 agreement. Contrasts are paired on decisions; intervals resample whole opening groups.
Offline metrics rank candidates and gate expensive work; they are not strength.

## Strength cells

[`arena/cells.py`](../../splendor_ai/arena/cells.py) plays a pairing of two published actors as
cells of seat-swapped fresh initial setups. Cell `k` of seed `s` starts from root
`root + offset + 7k + s`: cells pool, no two cells share openings, and a rerun resumes every cell
whose archive is intact (a mismatch with the recorded inputs is an error, never an overwrite).
Players use the deployed board search at their own simulation budgets (or the raw policy), and
every cell records the inference configuration, leaf batch, work counters and wall time. A
pairing at a cost ratio `r` gives the costlier actor `budget` simulations and the other
`round(budget · r)`; the ratio is measured on the target's own execution path.

## 3–4 players

Keep seat count out of the update engine. Before reusing a two-seat generation recipe, check
its codebook against the [feature layout](features.md#entity-layout) and follow the multi-seat
[source orientation](pv-source-data.md#episode-tables) and [arena rotation](experiment-system.md#evaluation-arenas-and-public-operations) contracts.
