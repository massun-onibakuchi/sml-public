---
title: Self-Play Loop
description: Generation lineage, playout-capped self-play, fixed paired promotion, asynchronous monitoring, Elo strength tracking, and recovery.
date: 2026-09-16
status: active
tags: [specs, self-play, training]
---

# Self-Play Loop

## Scope and architecture

This controller generates incumbent self-play, fits a challenger, chooses the next
incumbent, and recovers generations. [Training](model-training.md) owns
AdamW warm-start/resume; [search](search.md) owns targets/work;
[experiment system](experiment-system.md) owns artifacts, starts, seeds, and composition.

```mermaid
flowchart LR
  I[Incumbent] --> S[Self-play + replay]
  S --> T[Challenger fit]
  P[Challenger parent] --> T
  T -->|gate| A[Paired promotion arena]
  A --> I
  A --> P
  T -->|monitor: advance| I
  T -. published actor .-> M[Asynchronous reference monitor]
  M -. regression halts .-> I
```

`gate` blocks every generation on promotion. `monitor` advances every challenger
without arena work on the learning critical path, then evaluates published actors
asynchronously. This removes evaluation delay but lets a harmful update influence
later generations before detection; monitor halt is not rollback.

## Resolved loop

`sml-self-play-loop-v10` binds the initial actor/checkpoint pair, game/safety limit,
loop seed, self-play starts/search/group budget, optional playout cap and cap halt,
replay window/anchor, challenger training, and gate or monitor arena.
Exact closed fields/ranges belong to
[loop/contracts.py](../../splendor_ai/loop/contracts.py).

Challenger sampling is null: preflight assumes every eligible replay row participates.
Initial weights may be a learner checkpoint or a PPO verification checkpoint with its
qualified export. [Training](model-training.md#bootstrap) owns initialization.

Loop identity hashes RFC 8785 bytes of the resolved definition, excluding locations,
execution topology, checkpoint interval, and positive uint32 `generation_bound`.
The bound is an execution completion target, not a lineage revision. Raising it
preflights the full range before extending the same loop.

- `initial_incumbent.actor` is a [published actor](experiment-system.md#actors) of either
  family. Its `source_checkpoint` must name `initial_incumbent.checkpoint`; its model
  configuration must match the checkpoint and the challenger. An actor without a trained
  checkpoint can play an arena but cannot seed a warm-start lineage.
- Start sources and optional `sml-supervised-pv-data-v3` anchor match game, catalog,
  decision/target contracts and safety limit. Earlier training/supervised provenance
  is evidence, not a new eligibility gate; accepted lineage is experimenter judgment.
- Challenger settings resolve independently of sources. For each generation add only
  ordered sources, warm-start parent and
  `sample_order_seed = derive64(generation_root, "challenger-training")` to produce its
  exact training run. Successive fits therefore draw independent batch orders; an
  authored `sample_order_seed` is rejected.
- Pin search algorithm/target semantics; PUCT and Gumbel comparisons require distinct loops.
  Loop self-play and arena searches use the same algorithm; a playout cap needs PUCT.

## Preflight and execution

Before any generation, check the full requested self-play and arena start-address unions,
even in monitor mode. Reject an address appearing in both unions. Repeats within
one are valid under with-replacement selection. This compares authored addresses,
not state values, anchor/initial training ancestry, or process independence;
experimenters remain responsible for contamination beyond the guard.

Apply the split recipe to every exact replay window plus anchor using known addresses.
Every positive-weight split must have a group in every requested generation, preventing
training from discovering an empty split after collection. Evaluation/self-play seed
domains are fixed and separate, not additional proof of holdout independence.

Worker/concurrent-game settings are execution-only and preserve seed addressing,
resolved configuration, contracts, and emitted order. Batch-shape effects remain subject
to [parallel roots](search.md#parallel-roots); published self-play is authoritative on
resume even if execution settings change. Published manifests, not temporary work or
process state, determine progress.

## Generation lifecycle and lineage

For generation `g`, in dependency order:

1. In monitor mode, check transferred records for regression before new work.
2. Publish one complete incumbent-generated self-play source.
3. Compose the exact replay window/anchor and prepare its cache.
4. Warm-start from the challenger parent, fit using the run's feature contract, select a
   checkpoint, and publish it at `training/actor`. NNUE measures integer rounding on this
   generation's self-play decisions; EAT qualifies its ONNX export.
5. Gate through the frozen paired arena, or decide `advance` in monitor mode.
6. Publish the immutable generation record; derive diagnostics afterward.

Generation zero uses the initial checkpoint as parent. Lineage transitions are:

| Decision | Next incumbent | Next challenger parent |
| --- | --- | --- |
| Promote or advance | Challenger | Selected challenger checkpoint |
| Reject with observed pair mean `>=0.5` | Incumbent | Selected challenger checkpoint |
| Reject with pair mean `<0.5` | Incumbent | Incumbent checkpoint |

Parent state follows [warm-start semantics](model-training.md#training-lifecycle-and-checkpoints).
Recovery latest is never a lineage parent; interrupted training resumes its own run.
Keep referenced rejected parents available. At/above-parity rejection retains gains
below certification; below-parity rejection resets to avoid compounding drift.
Only the incumbent generates this generation's self-play.

### Challenger value means

`training/value-means.json` records mean expected utility of the acting seat on eligible
multi-candidate MAIN training rows of generation 0 (`bank`, fixed under its original
composition) and the newest source. EAT uses `p_win - p_loss`; NNUE converts the actor's
win share to the [seat utility](nnue.md#value). Executable owner:
[value_means.py](../../splendor_ai/training/value_means.py).
No eligible rows yields null; missing diagnostics yield no projection. The fixed bank
distinguishes value-head drift from changing replay composition.

## Self-play and replay

`group_budget` counts paired groups. Both seats use the incumbent and one search;
targets come from the selecting invocation. Midgame starts still use episode-relative
opening ordinals. [Training](model-training.md#prepared-rows-and-objective) owns target
transformations and anchor compatibility; locate any frozen reference before collection.
Cap games remain in sources and termination counts cover every game;
[composition](experiment-system.md#composition-split-and-sampling) owns training eligibility.

When `cap_halt_share` is supplied, the completed or reopened generation source is checked
before replay-window mutation, preparation, or fitting. If its capped share strictly exceeds
the threshold, `halt.json` records the generation, threshold, termination counts, and source
reference; the loop stops and subsequent invocations of that identity remain halted.
Omitting the field disables the halt.

For replay width `W`, use complete artifacts `max(0,g-W+1)..g` in generation order,
preceded by the fixed anchor when present. Every eligible row/group participates:
no source weighting, allocation, subsampling, partial artifact, or within-loop anchor
schedule. Row-uniform training makes anchor share depend on eligible row counts as
the window fills. Changing the anchor requires a new loop from an accepted pair.

### Playout cap

Each turn is full with `full_search_probability`, otherwise fast; MAIN and CLEANUP share
the class. [Search](search.md#playout-capped-self-play) owns fast/full allocation and reuse.
Record every searched decision; [composition](experiment-system.md#composition-split-and-sampling)
admits only full-search rows. The cap increases outcomes per trained row, not target budget.

## Arena and promotion

Gate arenas require at least 800 pairs; monitor arenas at least 200. Both use
`sml-promotion-gate-v2` with `0 < alpha <= 0.05`.

Freeze challenger/incumbent, identical search settings, start distribution, and full
coordinate/seed schedule before play. PUCT promotion uses no root noise, zero final
temperature, and no opening. Starts are independent with-replacement pair draws;
each pair shares its start, swaps challenger seats, and has distinct orientation seeds.
Same search configuration is budget-matched, not equal realized work.

The pair is the statistical unit because its games share a start. Incomplete pairs
are inadmissible. Run all predeclared pairs; do not inspect interim outcomes to add
pairs, substitute starts, retry seeds, or intervene before publication. Each game
scores win/draw/loss `1/0.5/0`; pair score is their mean. Cap games score draws with
reason retained; max-ply rates/work are evidence, not gate inputs.

For `n` pairs, mean `m`, Bessel-corrected SD `s`, and configured alpha:

```text
standard_error = s/sqrt(n)
lower_bound = m - t(1-alpha,n-1)*standard_error
```

Promote exactly when `lower_bound > 0.5`. Alpha is per evaluation with no family-wise
correction. The estimand is expected pair score under this exact start/policy/search
protocol, not Elo or strength on another distribution; [Elo](#elo-strength-tracking)
only chains it across generations. Supplemental rule/raw arenas are diagnostics, never
alternate promotion evidence.

## Asynchronous monitor

Monitor reads complete transferred generation records/actors and its records from the
same run root. Files transfer atomically, possibly out of order: partial directories
are pending; complete invalid artifacts fail. Evaluate the newest transferred generation
above the last evaluated and below the requested bound; skipped generations are not queued.

Reference starts at the initial incumbent and ratchets only on certified improvement.
Compare against it using that generation's preflighted arena schedule. With a symmetric
upper bound at the same alpha:

- `improved`: lower bound `>0.5`; move reference to evaluated actor.
- `regressed`: upper bound `<0.5`; halt.
- `inconclusive`: retain reference.

A fixed reference accumulates sub-threshold drift until measurable. Each evaluation is
an uncorrected test; smaller alpha reduces false halt risk. The 200-pair minimum trades
precision for detection lag, not equivalent precision to an 800-pair gate.
Records follow the ratchet in generation order. A one-shot monitor call evaluates at
most one generation; a following monitor continues until the final generation or regression.

### Halt on regression

Before each generation, any transferred regression record for this identity stops the
loop with the generation/reference named. In-transit evidence halts at the following
boundary. Do not roll back: replay already contains that lineage's data. Operator judgment
is needed to distinguish false alarm from collapse. Continuation requires a new loop
from the reference or another accepted pair; the halted identity never resumes training.

## Elo strength tracking

Elo is a disposable, within-lineage diagnostic, never a gate or recovery input.
[elo.py](../../splendor_ai/loop/elo.py) owns its calculation: chain log-odds
of paired means from the initial actor's zero rating, propagate uncertainty, and mark
boundary outcomes as censored. It is not absolute or Board Game Arena strength.
Ladder failures warn without suppressing other diagnostics.

## Durable generation record

`sml-loop-generation-v5` is completion/resume authority.
[records.py](../../splendor_ai/loop/records.py) owns the closed schema,
under the shared [artifact envelope](experiment-system.md#artifact-identity-and-publication).
Records bind:

- Loop identity, generation/root seed and incumbent pair.
- Published self-play, termination counts, exact replay window/anchor and cache key.
- Challenger parent, training identity, selected checkpoint and published actor.
- Frozen paired evidence/statistics, decision, resulting incumbent and next parent.

Arena/gate fields are null exactly for monitor-mode `advance`.
`sml-loop-monitor-v2` records the evaluated actor, reference and its generation (null for
the initial incumbent), paired evidence, lower/upper bounds and verdict. Pairs are
contiguous; games and seat summaries preserve physical-seat order.

Producer guarantees: pair counts/order, opposite seats, cap-as-draw, summaries, finite
statistics, strict gate rule, and lineage transitions reconcile. Schedule SHA-256 binds
RFC 8785 ordered pair/start/orientation/seed/seat addresses before outcomes; it authenticates
order, not holdout disjointness. Retain actual source/coordinate evidence for audit.
Consumers verify envelope/structural compatibility, not repeat producer adjudication.

Publish only after resulting artifacts/evidence reopen. Failed publication leaves the
destination unchanged. Payload-shape changes bump artifact contract. Preserve referenced
incumbent/parent payloads; other rejected payloads may be pruned after identity/evidence
retention. Rejected-generation self-play remains valid ordinary source data.

## Resume, observability, and failure

Valid records form a dense prefix from zero under one loop identity with incumbent and
parent links. Orphans, gaps, mismatches, or broken links fail rather than start a new
lineage. Compare historical reference identities; reopen only current incumbent/next parent.
Resume the first incomplete generation, never recompute completed records. A prefix
longer than the bound is validated/returned intact, not truncated.

Reuse incomplete-generation stage artifacts only when bound to exact resolved inputs.
Interrupted arena retries keep schedule/seeds, not outcome-driven retries or a bit-identity
promise. Training completion requires compatible terminal latest and selected checkpoints;
otherwise resume latest or restart only training, preserving completed self-play.
Invalid inputs or failed required operations publish no generation. In particular, an
NNUE checkpoint that cannot be represented safely at any integer scale is an export
failure, not an arena rejection; the checkpoint remains available for diagnosis.
Never silently relax settings or the gate to bypass failure.

TensorBoard is a rebuildable projection of records, sources and training-stage evidence,
never authority over progress, lineage, resume or promotion; projection failure warns.
Diagnostics distinguish eligible training rows from all-game turn/work/cap rates, and
MAIN from CLEANUP. Derive policy/prior mass and concealment search cost from existing
source columns with columnar kernels, not per-candidate Python objects or new durable
logging fields.
