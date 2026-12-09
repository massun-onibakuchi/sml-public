---
title: EAT Generations
description: Search-evidence stores, fit-time targets, window fits, offline metrics, chunked self-play and strength cells of EAT generations.
date: 2026-12-03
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
groups, or every start of fork set `index`, from execution root `root + 1000·lane + index`; lanes
and reruns never repeat games and a rerun resumes at the first missing chunk. Each root records
visits, noise-attributed visits, priors and per-candidate mean action values, which a fit needs
to re-anchor targets. EAT collection uses `EAT_SELF_PLAY` in
[`policies/deployed.py`](../../splendor_ai/policies/deployed.py) with root noise and opening
move temperature; a resumed lane must keep the same operator.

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
(visits and values per candidate, the searched root value per decision); metrics read them when
present.

### Reuse by experiments

Use the evidence store and [window loader](../../splendor_ai/training/window/data.py) rather
than a study-specific codec or batch packer. Rebuild incompatible storage layouts from the
existing self-play source; do not replay the games.

## Targets at fit time

[`evidence/labels.py`](../../splendor_ai/preparation/evidence/labels.py) selects rows for the
[native policy-target solver](../../cppsml/src/training/policy_targets.cpp).

- **Policy.** On rows whose stored target is the raw visit share,
  `0.9 π̄(N, Q; P_A, v_A) + 0.1 N/ΣN`: `π̄` is the regularised policy PUCT approximates over
  completed, shrunk values; `P_A`, `v_A` are the anchor network's policy and value on the
  row (an ensemble anchor averages its members' distributions), scored in float32 or, as a
  separately keyed target set, under CUDA bfloat16 autocast. Other rows keep the stored
  target. Anchored at a single generator on its own generation in float32, this must reproduce the
  stored `qpi` within `1e-4` under matched evaluation precision. That identity does not hold for an
  ensemble, older rows or bfloat16 scoring; a study adopts bfloat16 targets only after measuring
  their difference from the float32 ones on its own rows.
- **Value.** Each source uses the [terminal/search WDL mix](model-training.md#prepared-rows-and-objective),
  optionally blended with native same-seat `TD_seat(λ)` returns
  (`cppsml::trajectory_value_targets` in [policy_targets.cpp](../../cppsml/src/training/policy_targets.cpp),
  2–4 player symmetric: `G_t = (1 - λ) r_{t+1} + λ G_{t+1}` over unresolved MAIN turns of the same
  seat with `G_last = score`), or supplies a complete target distribution, such as a teacher's WDL.
  A `calibrated` mix passes every unresolved root through its store's calibration before the root
  term and the TD chain read it: per prestige band, the logistic map of the outcome on the root's
  win-share logit, fitted on the band's unresolved MAIN decisions (a band below 1,000 of them keeps
  its roots; a proven root is the outcome and stays as searched). Roots are under-confident on early
  positions, and a target without the outcome has no other term that restores their scale.
- **Surprise weighting and prediction cache.** Optional `surprise_weight` re-allocates policy loss
  mass toward high-`KL(qpi || prior)` roots (capped at `surprise_cap`× mean surprise, computed
  natively). [`window/scoring.py`](../../splendor_ai/training/window/scoring.py) caches individual
  member predictions per `(store, checkpoint, precision)` so multi-recipe ablations and coupled
  multi-anchor cadence loops re-mix targets on host without re-scoring cached checkpoints on GPU.
  The cache is host-local unless a unit places it under its published output (`--predictions`):
  hosts that restore it skip the scoring. Two hosts' predictions of one store differ in their last
  bits, so one unit owns the scoring of a store and checkpoint.
- **Row classes.** A [recipe](../../splendor_ai/training/window/recipe.py) mixes each lineage role's
  full searches and playout-capped fast turns separately (`generator`/`fast`, `older`/`older_fast`).
  `distill` rows are states the distillation teachers never fitted; with prior share 1 and teacher
  weight 1 their targets are the teachers' mean policy and WDL. Distilling on states a teacher
  fitted copies its memorised outcomes.

## Window fit

The [generation recipe](../../splendor_ai/training/window/recipe.py) selects the fit defaults,
including the step budget, warm-up share and EMA decay. A window plan names the anchor ensemble that
re-anchors searched rows, the lineages with their roles, chunk extents and names (lineage `<g>-<s>`
of the plans below publishes its hold-out's scores as `hold<g>-<s>`), an optional `teachers` ensemble
for `distill` rows, an optional `subset` of opening-group folds and an optional `init` checkpoint the
fit continues from; a `distill` lineage's hold-out chunks belong to another window and are left out
entirely. A window without a `generator` lineage re-anchors old evidence; a lineage of hold-out chunks
only is scored, never fitted. [`window/plan.py`](../../splendor_ai/training/window/plan.py)
(`sml window-plan`) writes a study arm's plan from its arms file, so studies keep only data.
[`window/fit.py`](../../splendor_ai/training/window/fit.py) executes the resulting spec over
an ordered window of immutable stores and label files. EAT learner checkpoints and standalone
weights are interchangeable for initialization, anchoring and scoring. Initialization reads
weights only; resume restores the interrupted fit, including its optimizer, EMA and batch order.
A from-scratch fit's stability retry instead starts from the initial weights at a reduced rate. A
continued fit (`init`) takes no stability retry; its auxiliary heads, which start fresh, read the
trunk without gradient for the first `min(1000, steps/10)` steps.

- Keep initialization and row-order seeds independently selectable. Each shuffled pass visits
  every selected row once unless the step budget cuts it short.
- Prefetch [packed rows](model-training.md#training-row-layout) as codes for device decoding.
  Materialize targets by batch. Scoring needs no labels and must preserve decision and candidate
  order without keeping the whole store's predictions on device.
- Keep targets, losses and scores in float32 under mixed precision. CUDA compilation applies to
  the packed training forward, not scoring or monitoring.
- Publish final weights and any EMA weights separately from recovery state, alongside the fit
  report and per-set policy and WDL scores.
- Optional training-only [auxiliary heads](../../splendor_ai/training/auxiliary.py) read the
  packed forward's encoded state grid and the played candidate's embedded row: `opp_next`
  predicts the next seat's following MAIN move (family, net token change over its turn,
  targeted market row) and `opp_soft` the same with family and market targets half the
  played move and half that MAIN's policy target; `fate` each market, noble and reserve
  row's final owner among none and each relative seat, masking reserves concealed from the
  actor and games that did not end, and `fate_near` the owner within eight plies;
  `progress` each seat's prestige and bonus gains over eight plies and the plies left;
  `future_value` the acting seat's future searched win shares `r_{t+4}` and `r_{t+8}` (clamped to
  terminal `score`, masked on non-MAIN/resolved rows, computed natively from the evidence store).
  `world` (against terminal outcome) and `world_td` (against `TD_seat(λ)`) train the model's own
  WDL on the [privileged view](features.md#privileged-view) of the batch's decisions whose other
  seats conceal reserves, built on the device from the actor-view rows and the concealed card ids
  (using `value_packed` without candidate scoring on state-only value readouts): the value a
  [world-valued leaf](search.md#world-valued-leaves) reads. Every training source then
  supplies the enabled heads' per-decision
  [trajectory targets](../../splendor_ai/preparation/evidence/trajectory.py) aligned with
  its store (store-native `future_value`/`td_value` require no parquet replay); each head's loss
  is its mean over present targets (`world`/`world_td`: its sum over the batch's decisions), added
  at its weight, optionally lowered on a half cosine over the last steps (`world`/`world_td`
  excepted). `policy_fast` is a second output projection of the policy
  scorer's hidden layer for rows whose main policy weight is zero (fast turns): the mean
  cross-entropy of those rows against their own targets, added at its weight, so the main policy
  loss keeps its weight whatever share of the window is fast. The heads register after the model (it draws
  its reference initial values), never enter a checkpoint or export, and the fit records each head's
  weighted trunk-gradient norm relative to the policy-value objective's.

[`window/arm.py`](../../splendor_ai/training/window/arm.py) (`sml fit-arm`) is the host unit of one
arm: plan, prepared window, scores of named checkpoints on the training chunks before the fit
(prequential: rows they never fitted), the fit, the published weights and their scores on the
window's hold-outs and extra sets, and on request the network's
[world-leaf calibration](search.md#world-valued-leaves) and actor. Each stage resumes or skips
finished work; host-local stores and targets are shared by every arm of the host. `--prepare-only`
stops once the window is prepared. Studies and loops run fits through it, not through their own
pipelines.

## Cadence loop

A cadence loop builds a generation as short cycles of one persistent learner per lineage
instead of one from-scratch fit after all self-play. Cycle `c` of lineage `l`:

1. plays the loop's chunks with `S_{c−1}`'s actor, operator and world-leaf calibration, on one lane
   per GPU of the generating host; each lane's first chunk is the cycle's hold-out;
2. continues `S_{c−1}` (`S_0` is the loop's start) on the window *this cycle (`generator`) +
   earlier cycles + the loop's base generations not yet retired + every restored cycle of another
   lineage (`older`)*, re-anchored on `S_{c−1}` (cycle 1: the loop's anchors; optionally also
   earlier own networks, against a learner that drifts from the searches it labels) and on the
   other lineage's latest fitted network (lineages that run a cycle together have each other's rows
   of that cycle and anchor on each other's `S_{c−1}`), scoring the new rows with `S_{c−1}` and `S_0`
   first;
3. publishes `S_c`'s actor and calibration for the next cycle. `S_c` of lineage `l` in generation `g`
   is named `S<g>c<c>-s<l>`.

The generation is the union of the cycles' chunks; its network is the last `S_K`. A loop is
data (including optional scoring `precision` and `known_world` calibration mode);
[`window/cadence.py`](../../splendor_ai/training/window/cadence.py) (`sml cadence-plan`)
writes a cycle's window and its self-play, scoring and fit units from it. Coupled lineages share a
cycle's stores and anchors: one `score` unit prepares the window and publishes the anchors'
predictions, and each lineage's fit restores them. Self-play units run unchanged on Colab or, through
[`scripts/kaggle/campaign.py`](../../scripts/kaggle/campaign.py), on Kaggle.

## Offline metrics

[`window/metrics.py`](../../splendor_ai/training/window/metrics.py) owns the definitions. Statistics
read unresolved MAIN decisions with more than one candidate unless named otherwise. Value is
the win-share log loss in millinats (a draw scores one half), also over every decision and by
the leader's public prestige band. Against a reference search the policy reads
`KL(reference visits ‖ policy)`, the top-1 NLL, the tail share (reference argmax below 1%) and
top-1 agreement. Contrasts are paired on decisions; intervals resample whole opening groups.
`sml compare-evidence` also reports the value's `health` on decisions below 7 prestige: the logistic
slope and bias of the outcome on the win-share logit (a slope above one is under-confidence), the
signed error per seat, and the loss after an affine recalibration fitted on the other half of the
opening groups, with its paired difference from the baseline. Read contrasts between value-target
compositions on the recalibrated loss, which separates resolution from calibration, and pool
hold-outs before reading a slope or a seat error: one chunk resolves neither.
Offline metrics rank candidates and gate expensive work; they are not strength.

[`window/currency.py`](../../splendor_ai/training/window/currency.py) (`sml offline-currency`) prices
a scored network against a baseline: per generation, the paired change in P<7 value loss on its
hold-out sets and in P<7 `KL(reference ‖ policy)` on its reference stores, as
`RawElo = −15·ΔV − 250·ΔKL`, averaged over generations. A fixed-state archive from elsewhere becomes
a reference store through `write_reference` in
[`evidence/reference.py`](../../splendor_ai/preparation/evidence/reference.py).

## Strength cells

[`arena/cells.py`](../../splendor_ai/arena/cells.py) plays a pairing of two published actors as
cells of seat-swapped fresh initial setups. Cell `k` of seed `s` starts from root
`root + offset + 7k + s`: cells pool, no two cells share openings, and a rerun resumes every cell
whose archive is intact (a mismatch with the recorded inputs is an error, never an overwrite).
Players default to `EAT_PLAY["eat"]` at leaf batch 16 unless the pairing selects another
operator. Every cell records the inference configuration, leaf batch, work counters and
wall time. A pairing at a cost ratio `r` gives the costlier actor `budget` simulations
and the other `round(budget · r)`; measure the ratio on the target's execution path.

## 3–4 players

Keep seat count out of the update engine. Before reusing a two-seat generation recipe, check
its codebook against the [feature layout](features.md#entity-layout) and follow the multi-seat
[source orientation](pv-source-data.md#episode-tables) and [arena rotation](experiment-system.md#evaluation-arenas-and-public-operations) contracts.
