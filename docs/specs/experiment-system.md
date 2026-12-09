---
title: Experiment System
description: Native/Python boundaries, artifact integrity, starts, composition, seeds, and execution.
date: 2026-11-11
status: active
tags: [specs, architecture, experiments]
---

# Experiment System

## Scope and ownership

This contract owns native/Python boundaries, artifact identity, starts, preparation,
splits, sampling, seeds and execution. [Staged actions](../../extern/splendor-game/docs/specs/staged-actions.md) owns the game;
[PV source data](pv-source-data.md) owns episodes and target provenance.

### Archived experiment scripts

Scripts under `artifacts/experiments/**/scripts/` are study evidence, not maintained
product entry points. Reproduce a study using its recorded source revision, dependency
lock and inputs, including separate revisions for compared arms; do not assume that its
script runs against HEAD. When the revision is not recorded, recover it from the study's
provenance or repository history before claiming reproduction. New studies record those
revisions alongside their results.

Product API cutovers migrate maintained callers under `splendor_ai/`, `scripts/` and
tests, not historical study scripts. Preserve archived scripts and results together
in Git history. When removing a retired study from the working tree, record its evidence
revision in the [experiment archive index](../../artifacts/experiments/README.md).
Porting a historical study creates a new experiment rather than rewriting its evidence.


## Architecture

```mermaid
flowchart LR
  S[Start source + native policy] --> E[Native episodes]
  E --> D[Feature-free PV source]
  D --> C[Disposable prepared cache]
  C --> L[Shared supervised PV learner]
  D --> W[EAT search-evidence window]
  W --> L
  L --> O[Published actor: EAT ONNX or NNUE]
  O --> E
  O --> A[Paired evaluation]
  O --> R[Raw self-play arenas]
  R --> P[PPO learner]
  P --> O
```

- The independent [native game and match library](../../extern/splendor-game/docs/specs/game-engine.md) owns rules,
  episode execution, clocks and adjudication. The AI target depends on it, never the
  reverse. Batched producers use its typed primitives without recorded-game rendering;
  search uses a native batched evaluator, not model topology.
- Native AI capabilities depend on one another through public interfaces only.
  [Rule policies](rule-policy.md) use the engine and cppsml's common helpers;
  [search](search.md) also uses the [sure-win solver](sure-win-proof.md), itself engine and
  common only. Neither uses the other, features, models or training. EAT and NNUE own
  their features and implement the same [seat-indexed evaluation interface](../../cppsml/include/cppsml/common/evaluator.hpp)
  without linking search or DF-PN. Native inference runs EAT graphs on ONNX Runtime.
  The actor capability opens a published actor
  of either family as one evaluator ([actors](#actors)); drivers (arenas, self-play,
  supervised generation, fixed-state targets, boards) compose actors, rule policies and
  search without naming a family. Arrow streams and the Cython bridge's typed buffers are
  outward adapters no capability depends on.
- Python resolves experiments and orchestrates training; it MUST NOT duplicate
  game, choice, feature, or search semantics or be called per decision/search leaf.
- The Python CLI composes the capability packages; they do not depend on the CLI.
  Arenas, episode producers, their contracts and published-actor access never import
  the training stack.
- Preparation builds prepared caches and [EAT evidence stores](eat-generations.md#evidence-store).
  Prepared caches and [evidence windows](eat-generations.md#window-fit) feed the same
  [supervised update engine](model-training.md#scope-and-ownership) through separate
  row sources; PPO owns its own update.
- Configuration ownership is split once. A configuration with a native struct (search,
  endgame proof, CLEANUP allocation, playout cap, rule policy, time allocation, actor
  source) crosses every boundary (Python, browser, tools) as its resolved JSON form: its
  owning capability's native parser (`parse_*` over the engine's [JSON value](../../extern/splendor-game/include/splendor/json.hpp))
  owns the closed shape and scalar types and writes the canonical form a Python resolver
  returns, and one native validator owns value semantics (ranges, relations, policy
  combinations) during resolution. Python resolvers own only what native code does not
  hold: artifact references, request envelopes and unit conversions at the boundary.
- The [Cython bridge](../../splendor_ai/bindings/_cppsml.pyx) exposes coarse batch
  operations. Its capability adapters share native types inside one extension. Bulk
  feature, sampling and arena-result payloads stay in Arrow or typed contiguous buffers,
  without per-element Python objects in transit. Framework objects, Arrow layouts and
  trees stay inside adapters; public surfaces expose domain values, opaque handles and
  capability operations.
- A pre-refill primary outcome is private, not a decision state or durable/feature
  input. Only the chance boundary may consume it.
- External selections use a key regenerated for the exact decision. A native
  fast path may accept only an exact member of that decision's freshly generated
  in-process choices, never a reconstructed or persisted choice.

## Game and policy contracts

The [standard catalog](../../cppsml/data/sml-standard-catalog-v1/catalog.json)
fixes IDs, card/noble semantics, and color order. Its identity is SHA-256 of the
RFC 8785 canonical parsed payload, excluding file formatting. Any value or ID
mapping change requires a new catalog contract.

The [staged game rules](../../extern/splendor-game/docs/specs/staged-actions.md#game-rules) own colors, supply, legal
actions, scoring, and the safety-limit distinction. Artifacts identify the game as
`sml-game-2p-blind-v1` and its decisions as `sml-staged-action-v3`: this repository's
names, each bound to exactly one engine contract version
([contracts.hpp](../../cppsml/include/cppsml/common/contracts.hpp)). A new engine version
requires a new name.

Evaluation policies are native [rule policies](rule-policy.md) or a model's raw or searched
policy over a published actor. [evaluation.py](../../splendor_ai/policies/evaluation.py)
owns their closed resolved union and [arena.hpp](../../cppsml/include/cppsml/arena/arena.hpp)
their value semantics.

### Actors

A published actor is an `sml-eat-onnx-v5` graph ([model and training](model-training.md#onnx-inference-model))
or an `sml-nnue-actor-v1` pair of integer networks ([NNUE](nnue.md#artifacts)); both kinds
(`ACTOR_KINDS` in [kinds.py](../../splendor_ai/artifacts/kinds.py)) enter every operation
that plays a model: arenas, timed arenas, search tuning, self-play generation, fixed-state
targets and the localhost board. [actors/published.py](../../splendor_ai/actors/published.py)
opens either by reference and locator without the training stack;
[actor.hpp](../../cppsml/include/cppsml/actor/actor.hpp) opens its files as one evaluator,
whose identity is the payload digest and whose logits follow the actor's policy law (an
NNUE policy is a leaf law). An evaluator that serializes its calls on an accelerator (an
EAT graph on CUDA) is opened per driver worker; any other is shared. Worker and batch
defaults are GPU-sized only when some actor of a run runs on a GPU provider. Arenas
whose models are all NNUE default to one live game per worker. Operations
bound to one family's training (the self-play loop's EAT learner, PPO) require their
family's kind.

Raw policies (`sml-pv-raw-policy-v7`) evaluate once; their logits are the actor's scores
under the actor's [policy law](model-training.md#policy-law), and π is their softmax.
`selection` decodes that evaluation: `greedy` takes the first maximum logit in choice
order, the heaviest leaf of π; `stage_greedy` takes the
[action tree](../../extern/splendor-game/docs/specs/staged-actions.md#action-tree)'s heaviest family, its heaviest intent, then
that intent's first maximum logit, ties going to the earlier in choice order (for a
staged-law actor, the first maximum score); `sampled` draws π at temperature one with the
`raw-policy` seed domain, which already samples every stage by its mass. `proof` (null, or the
search's `{horizon_turns, root_node_budget, entry_node_budget}`; greedy decoders only)
runs the [sure-win solver](sure-win-proof.md) before the decoder with the root rows of the
search's [endgame proofs](search.md#endgame-proofs): the seat's own proven win plays its
certified choice; otherwise, with a nonzero entry budget, every choice another seat can
force a win after is proven losing and excluded from every stage of the decoder
while some choice is not; and the choice about to be played is verified within another
root budget shared across reselections. Proofs read the actor's view and the configuration
only. It is a deployment rule, never a behavior law: a recorded player cannot use it.
`exploration` (sampled only; `{floor, reference: {null_share}}`) uses
μ = (1 − floor) π + floor q. Training rows retain the chosen action's behavior
log-probability log μ, never log π; they do not retain the reconstructible per-candidate
prior. Padding never participates.

### Stage reference

The declared stage reference `m` is a measure over a decision's
[action tree](../../extern/splendor-game/docs/specs/staged-actions.md#action-tree): uniform
over the families present, a family's intents and an intent's parameters. A declared null
share `ρ` (`reference.null_share`) instead gives the null move `ρ` of the take family (all
of it when alone) and the other take intents `1 − ρ` equally; without `ρ` the null is an
ordinary intent. [action_law.hpp](../../cppsml/include/cppsml/policy/action_law.hpp) owns
it; the [stage-wise regularizer](ppo-training.md#update) uses it too.

The exploration law q is the product measure of `m`. Every legal choice retains positive
support. The prior depends only on the decision's tree, not gold, reserve slots, card
buyability, score deficits or hidden state. A floor-free raw player samples π directly,
whether or not its training rows are recorded.

### Arena execution

An arena worker makes one request per actor per step, combining its pending raw
decisions, search leaves and belief updates across seats and matchups. Sharing an
evaluator does not share a seat's search tree, tracker or decoder. A rule policy decides every exposed MAIN and CLEANUP
decision of its seat from its view ([selection](rule-policy.md#selection)). A search
player with a `belief` (`{temperature, floor}`) [tracks](search.md#belief-tracking) the
other seats' concealed reserves under its own evaluator: workers batch every believing
slot's tracker views per evaluator into one call, and a slot's search starts only after
its tracker folded every exposed choice. On a clock that folding is the searching player's
decision time ([time-controlled arenas](#time-controlled-arenas)).

## Artifact identity and publication

Shared structures:

```text
artifact_ref = {kind: string, payload_sha256: sha256}
artifact_location = (artifact_ref, nonempty locator)
payload_descriptor = {path: string, row_count: uint64, byte_count: uint64, sha256: sha256}
```

`row_count` is omitted only for non-tabular files. Locators are execution inputs;
relocation changes no identity. JSON uint64 values are canonical unsigned-decimal
strings; SHA-256 is 64 lowercase hexadecimal characters.
Unless its owner is stricter, an artifact contains UTF-8 `manifest.json` and exactly
its named payloads and the directories holding them.
Paths are distinct relative UTF-8 paths below the root, with no empty/`.`/`..`
components or symlinks. Unknown manifest fields are rejected.
[envelope.py](../../splendor_ai/artifacts/envelope.py) checks these envelope rules for every
reader; owners keep their schemas, identities and compatibility.
`payload_sha256` hashes RFC 8785 bytes of the complete manifest with only that
field omitted: payload bytes and semantic provenance are both bound.

Producers stage outside publication, reopen and validate all payloads and semantic
invariants, then install the manifest last. Published artifacts are immutable.
Consumers verify versions, identity, descriptors, structure, and compatibility
introduced by their own composition; they trust producer-established semantics
rather than replaying publication validation.

## Start sources and public states

Every operation resolves exactly one start source:

- `initial_setup`: the native deterministic ordinary setup; its coordinate is the
  derived setup seed.
- `supplied_states`: a nonempty `sml-start-state-set-v2`; its coordinate is artifact-local.
- `forks` (search self-play only): a supplied-state set whose starts may carry a first choice,
  which each orientation plays unsearched before searching; group `g` plays start `g`.

A start address is `{start_source, start_coordinate}` with a complete artifact
reference, never a locator. Address equality proves reuse of an authored location,
not semantic equality or holdout independence.

`sml-decision-state-2p-v2` serializes [State](../../extern/splendor-game/docs/specs/observations.md) without history or deck
order. It retains physical-seat holdings, bank, market, nobles, unknown cards, actor,
starting seat, absolute ply and endgame status. Null concealed identities distinguish
views from complete worlds; deck counts are derived.

Native `validate_state` establishes catalog/card/token conservation, counters,
turn/endgame consistency and legal choices. Starts must be complete, nonterminal MAIN
states with `current_player=(starting_player+game_ply) mod 2`.

### Supplied start-state artifact

`sml-start-state-set-v2` contains a manifest and Zstandard `states/part-NNNNN.parquet`
parts with contiguous `{start_coordinate, state, first_choice}` rows (`sml-start-states-v3`;
`first_choice` is null for a plain start). The manifest binds game/catalog/
decision contracts, safety limit, counts and payloads.
[states.py](../../splendor_ai/starts/states.py) owns the exact schema.

Import validates every state and regenerated choice set before publication; selected-row
consumers trust that validation. Structural validity does not prove reachability.
Transient samples from an existing artifact need no additional durable artifact.

For root `r`, group `g`, supplied selection is
`derive64(r, "group-start", [g]) mod state_count`, independently with replacement;
there is no cycling, permutation, or exhaustion state. Continuations retain
absolute game ply and draw fresh chance from the state's unknown set.

### Sampled start states

`sample-start-states` authors reachable MAIN states from evaluator-free rollouts.
Its closed request is owned by
[starts/sampling.py](../../splendor_ai/starts/sampling.py).
Each trajectory draws weighted seat [rule policies](rule-policy.md), per-seat uniform-replacement
probabilities `max_uniform_mix * u01`, and one weighted stratum of inclusive leading
prestige/MAIN choice-count bounds. Emit one uniformly selected eligible turn start
at least `min_rollout_plies` into the rollout and no later than
`max_start_ply < max_game_plies`; another stratum never substitutes. Empty output fails.
Coordinate-indexed provenance binds the request, output reference, stratum attempts,
and source-start ancestry; its columns follow the native schema in
[schema.cpp](../../cppsml/src/arrow/schema.cpp).

An archive is a supplied-state set sampled from rollouts. Initial-setup/archive
mixtures use separate PV sources; episode-start proportions do not imply retained-row
or learner proportions. Preserve each archived state's rollout ancestry and report
cap exclusions and realized phase/row/search-work exposure. Evaluation ancestry stays
outside every training archive. Different operation roots alone do not prove disjoint
setup seeds. Rule prefixes supply starts, not supervision: the continuation's search
and terminal result supply its targets.

## Transient target views

An experiment may replace only policy targets in a transient candidate-aligned fit view:

- An overlay uses another evaluator/search on a common reachable corpus from one
  identified actor, binding source, evaluator, settings, and seeds.
- A derived view deterministically transforms that row's stored search statistics,
  including the experiment's own feedback sources.

Keep features, root values, terminal WDL, behavior provenance, row support/order,
and candidate alignment unchanged. Never publish the view as a source/cache or
contemporaneous self-play, or rewrite stored targets. Training identity excludes
it: the experiment MUST separately bind each fit to transform, ordered sources,
and trained-target digest, checking the binding before resume/reuse. Allocation
and adoption criteria remain experiment-design judgments.

## Artifacts, cache, and overlapping units

Sources and authored starts are durable; `sml-pv-training-cache-v7` is disposable.
Keep checkpoints needed for recovery/lineage and published actors needed for execution;
controller records retain decisions and evidence. No global registry or dependency
closure is implied by artifact references.

The cache materializes features, aligned targets, optional self-play root values,
splits, and group-aware row identities in two layers. Its `feature_contract` names the
model family whose features its segments hold, EAT semantic features or NNUE rows
([features.py](../../splendor_ai/preparation/features.py)); targets, identities, choice
order checks, splits and sampling are shared by every family.

- A source segment (`sml-pv-source-segment-v1`) holds one source's admitted rows in
  payload order. Its key depends only on the source digest, feature and target
  contracts, the feature family's storage format, and row eligibility.
- A window indexes retained rows over its segments (split, source, segment row) in
  source-then-payload order. Its key also binds source order, split, and optional sampling.

Missing, stale, incomplete, or invalid segments or windows rebuild from sources;
deletion invalidates no durable artifact. Rebuilt bytes may differ while prepared
semantics and keys remain unchanged. Every open verifies keys, contracts,
window-to-segment bindings, and array structure, not producer-established array values.

Feature extraction streams bounded batches/chunks in source/decision order and does
not retain earlier feature arrays. Planning and sampling retain scalar identity columns
and native ranking workspace proportional to the row/group population, not feature
payloads. Chunk size is execution-only. Padding follows [features](features.md).
Private ONNX sessions, evaluator memos, and search caches are disposable and reusable
only under identical evaluator/ONNX identity and execution-affecting runtime settings.

Independent units may overlap with one producer per cache key and at most one prefetched
cache. Handoffs verify preparation/training bindings, not producer-established payload
semantics. Failure stops advancement without substitution; completed publications survive.
Dependent self-play generations remain serial; monitoring may run off the critical path.

## Composition, split, and sampling

For a prepared-cache fit, resolve ordered, unique PV sources, one feature/model contract,
one training recipe, `sml-group-split-v2`, and optional `sml-cache-sampling-v1`. Reject
incompatible game, catalog, decision/target contracts, safety limits, checkpoints, or unavailable features.
A root-value mix cannot pool PUCT and Gumbel estimators as one search contract.

Preparation checks decoding, regenerated choice count, selected-key resolution,
saved self-play key order, and enabled split population;
it does not repeat producer validation. Retain a group only when both
orientations terminate by target-score equal turns; cap-only episodes remain in sources.
Of a retained self-play group, only full-search rows train
([playout cap](self-play-loop.md#playout-cap)).

Splitting follows these rules:

- Exact source routes precede weighted assignment, including zero-weight splits.
  Unrouted groups use stable seeded start-provenance hashing; weights are nonnegative
  with positive sum for unrouted input. Enabled splits and training must be nonempty.
- Both orientations and all decisions stay together. One start address MUST reach
  at most one split across all sources/routes. Equal states at different addresses
  still require experimenter judgment.
  `group_id` is local to a source; a cross-source start address uses the start source
  and `start_coordinate`.

Sampling follows splitting and pools each split. Exact closed fields are owned by
[split.py](../../splendor_ai/preparation/split.py) and
[sampling.py](../../splendor_ai/preparation/sampling.py); native
[sampling.cpp](../../cppsml/src/training/sampling.cpp) owns row selection. Routes sort by source
digest and reject duplicates.

- Null retains all eligible rows. Group quotas and row budgets retain exact counts
  by stable seeded rank; row budgets keep at least one row per retained
  `(start_coordinate, orientation)` game across the pooled sources. Infeasible quotas
  and budgets fail rather than dropping games, replacing groups, or duplicating rows.
  Split-wide training row budgets impose the 60% per-game cap.
- Ranks use the first 128 bits of SHA-256 over the canonical `sml-cache-sampling-v1`
  address, independent of requested count, features, model, targets, and outcome.
  Group rank ties use the coordinate; anchor ties use the decision ordinal; fill ties
  use the row identity. Equal identities keep original payload order.
  Selections are nested as limits grow within a mode.
- Entry seeds inherit the top-level seed when omitted. Explicit overrides, even equal
  ones, remain identity-bearing, as do mode and count. Native execution must preserve
  the selected rows and cache identity; it does not require artifact migration.

Split/sampling semantics are shared across feature/model families. Paired corpora
require equal native decisions and aligned targets, not equal tensor bytes. Training
presents retained rows uniformly once per epoch, with no source weights or within-run decay.

## Execution seeds

`derive64(root, domain, coordinates)` is the first eight SHA-256 bytes, unsigned
big-endian, of RFC 8785 JSON:

```text
{"contract":"sml-native-seed-derivation-v1", "root":decimal_string(root),
 "domain":domain, "coordinates":[decimal_string(x) for x in coordinates]}
```

The tag is the engine's seed namespace in every build of this repository; an engine built
under another tag plays different games from the same seeds.

| Event | Root | Domain | Coordinates |
| --- | --- | --- | --- |
| Setup | operation | `setup` | group |
| Supplied-state selector | operation | `group-start` | group |
| Episode | operation | `episode` | start, group, orientation |
| Seat-policy seed | episode | `policy` | destination seat |
| Turn seed (= MAIN decision) | seat-policy seed | `decision` | absolute ply |
| CLEANUP decision | turn seed | `cleanup` | none |
| Playout-cap class | turn seed | `playout-cap` | none |
| Loop generation | loop | `loop-generation` | generation |
| Loop self-play | generation | `self-play` | none |
| Loop arena | generation | `arena` | none |
| Loop challenger order | generation | `challenger-training` | none (the fit's `sample_order_seed`) |
| PPO rollout arena | PPO run seed | `ppo-rollout` | iteration, arena ordinal (0 self-play, then snapshots) |
| PPO probe arena | PPO run seed | `ppo-probe-greedy`, `ppo-probe-searched` | iteration |
| Arena setup | arena | `setup` | start index |
| Arena supplied-state selector | arena | `arena-start` | start index |
| Arena episode | arena | `arena-episode` | start, start index, rotation |
| Prepared-cache training row order | sample-order | `training-row-order` | epoch, Fisher-Yates position |
| Rule or teacher choice | decision | `teacher-selection` | none |
| Environment draw seed | episode | `draw` | absolute ply |
| Environment draw (refill or blind reveal) | environment draw seed | `episode-chance` | none |
| Search draw key | decision | `chance`, `belief`, `model-policy`, `model-chance`, `public-belief`, `gumbel`, `dirichlet` | none |
| Search stratification offset | decision | `stratum-offset` | none |
| PUCT move selection | decision | `visit-selection` | none |
| Additional uniform | event | `random` | zero-based draw ordinal |
| Sampling trajectory seed | operation | `sampler-trajectory` | trajectory |
| Sampling stratum | trajectory seed | `stratum` | none |
| Sampling seat policy | trajectory seed | `behavior` | seat |
| Sampling replacement probability | trajectory seed | `uniform-mix` | seat |
| Sampling emission | trajectory seed | `emission` | one-based eligible ordinal |
| Uniform action replacement | decision | `uniform-mix` | none |

No event uses a shared cross-decision RNG stream; disabled/unreached events consume
no randomness. For uint64 `x`, `u01(x) = ((x >> 12) + 0.5) * 2^-52` in binary64.
Weighted selection uses canonical order and the first inclusive prefix strictly
greater than `u01(event_seed) * total`. A draw selects `floor(c*u01(event_seed))`
from the ascending card-ID outcomes of its law ([chance and
knowledge](../../extern/splendor-game/docs/specs/staged-actions.md#chance-and-knowledge)); empty tiers, draw-free turns and
an ending turn's refill draw none. The environment draws with the episode's seed, never an agent's
decision seed, so no seat's decision seed can predict or influence a draw; search
chance, belief and model sampling are distinct from both.

Search draws inside one invocation derive no seed each: a draw at address `(a, b)` in a
domain is the word `w0·2^32 + w1` of Philox4x32-10 (Random123) at counter
`(a mod 2^32, a div 2^32, b mod 2^32, b div 2^32)` under key `(k mod 2^32, k div 2^32)`, `k`
that domain's search draw key, and serves as the draw's event seed
(`SearchTest.SearchDrawsAreRandom123Philox4x32` pins the known-answer vectors). Root
simulations address chance, belief and model-policy draws `(root simulation,
within-simulation draw ordinal)`, model simulations model-chance and public-belief draws
`(model simulation, within-simulation draw ordinal)`; a Gumbel draw is `(0, candidate)` and
the Dirichlet sampler's `n`-th uniform word `(0, n)`.

Native setup starts from ascending IDs, Fisher-Yates shuffles tiers 1..3 then nobles
with one counter and `derive64(setup_seed,"random",[counter]) mod (i+1)`; first four
cards/tier and first three nobles fill slots. Remaining membership is sorted, not
retained shuffle order; seat 0 starts at ply zero with empty holdings.
Derivation is stable, not a cross-runtime floating-point reproducibility promise;
persisted trajectories and targets are authoritative.

## Evaluation arenas and public operations

Diagnostic arenas freeze policies, root, start source, safety limit and positive pair
count. A native matchup seats one entrant per seat and plays each start in every seat
rotation, player `p` at seat `(p + rotation) mod N`, each rotation with its own seed; each
game's result is per player (sole winner wins, seats sharing the win draw, the rest
lose). Two-player evidence reads a start's rotations as a pair that swaps A/B seats:
orientation is the rotation, A's seat, and scores are A's. Retain pair outcomes, terminal
facts by physical seat, termination reasons, seeds/settings, each player's
[leaf batch](search.md#leaf-batches), per player completed turns, searched decisions,
chosen blind reservations and null moves, actual simulation work, belief-tracker work
(updates, evaluations, calls) and clock time.
`budget_matched` requires two searched actors under one configuration. Diagnostics are not
promotion records. Per-game records exist only in published evidence; aggregating callers
read the typed result columns.

Record every exposed decision's key in play order; forced choices are regenerated.
Initial-setup games replay from start coordinate, episode seed and these keys. Aligned
behavior log-probabilities are raw-policy log μ (zero for greedy), null for rule/search.
Sampled raw training rows additionally retain the exact policy inputs,
own-turn clock, terminal reward, the actor-view game facts learners read (leading
prestige, own bonuses, blind and finishing candidates) and each candidate's place in the
decision's [action tree](../../extern/splendor-game/docs/specs/staged-actions.md#action-tree) (family code, intent, null move);
[arena.hpp](../../cppsml/include/cppsml/arena/arena.hpp) defines them. Learners consume
these columns, never replay or decoded features. The native-to-NumPy boundary retains
the producer's scalar widths, as defined by
[`ArenaRowColumns`](../../cppsml/include/cppsml/bindings/arena.hpp); backend-required
index widening happens when assembling the learner minibatch, not in stored rollouts.
Floating-point probabilities retain the producer's precision.

Multiple matchups may share workers while retaining independent policies, roots and
evidence. Batch-composition sensitivity follows [search](search.md#parallel-roots).

`sml` and `python -m splendor_ai` are equivalent; CLI help owns syntax. Authored fields
reach resolvers unchanged and cannot be overridden by locator/runtime options. Success
writes requested durable evidence before emitting one operational JSON document to
stdout; diagnostics use stderr, failure is nonzero.

### Search-parameter tuning

[`tuning.py`](../../splendor_ai/arena/tuning.py) owns the tuning request.

- Each actor's candidate plays its own frozen baseline. `space` selects a nonempty
  subset of `c_puct`, `fpu_reduction`, and `prior_temperature`; omitted settings remain
  fixed at baseline. Exploration and prior temperature use strictly positive log-scaled
  ranges; FPU uses a linear stepped range. Initial points specify exactly the selected
  dimensions, and the baseline control must lie within every selected range/grid.
- Opening-prior schedules, move selection, noise, budgets, and leaf batch stay fixed.
  The search contract owns parameter validity.
- Trials and actors share tuning setups. Average actors within each setup before
  computing uncertainty; actors and seat orientations are not independent replicates.
- Freeze the highest-scoring non-baseline candidate, ties favoring the earliest trial,
  before confirmation on disjoint setups. Confirmation never feeds optimization and
  supports only same-actor baseline comparisons, not deployment promotion.
- One writer owns a study directory. Publish matchup evidence before its objective;
  resume requires the same request and numerical execution settings. Completed matchups
  survive interruption; an incompletely sampled trial may be discarded.

### Time-controlled arenas

`evaluate-timed-arena` plays an evaluation request plus a turn or bank `time_control`,
equal for both players, on the [match clock](../../extern/splendor-game/docs/specs/game-engine.md#match-clock-and-result): equal time, not equal
simulations, so evaluator speed, leaf batch and time allocation count toward strength.

- Searched players search [open-ended](search.md#open-ended-invocations) on their own
  reused trees until their [turn timer](versus.md#time-allocation) ends each decision;
  nobody ponders; forced decisions are free, whoever's they are. A believing player's
  exposed decision starts its clock before its tracker folds the opponents' queued
  choices: those updates and the belief they yield are that decision's time, which its
  turn timer counts before the search starts.
- Each player has its own time allocation, the default unless the request names one:
  two allocations of one bank are compared by playing them against each other.
- An exhausted bank loses (`timeout` termination); turn overtime costs nothing.
- **Host time.** Each worker plays one game at a time on the wall clock: results depend
  on the host and its other workers and are not reproducible. Discretionary rule decisions
  pay for their selection.
- **Simulated time.** The request may instead charge work: a fixed cost per completed
  simulation (positive, so an evaluation-free search still ends), per evaluator row and
  per evaluator call of a searched decision, describing one game searching alone on some
  host at the run's leaf batch; a tracker update before a believing player's search costs
  one call of its hypothesis rows; a raw-policy decision costs one call of one row, a rule
  turn nothing. A deferring evaluator's priors rows and calls are rows and calls too, so
  its row cost is the average over its utility and priors rows. Games then depend on the
  run's settings only, as an evaluation arena's do: workers advance concurrent games and
  batch their leaves, and a host's speed or load changes nothing. It measures time
  allocation, not a host: proof work and latency variance are outside it.
- No timed arena records decisions. Evidence adds the resolved time control with both
  allocations and any simulated costs, the execution settings, and per player the clock
  time, evaluator rows and calls, settled, resolved and visit-limit stops and extensions;
  it is never budget-matched or promotion evidence.

## Remote campaign execution

- A campaign binds one session, allocation ledger, endpoint and absolute deadline.
  Resume uses that binding; only authoritative listing absence proves loss.
  Host-wide serialized creation counts all assignments against the host limit.
  Persist the pre-creation assignment baseline until the named allocation is listed;
  attribute an unnamed creation only to the sole new unnamed assignment. Ambiguity
  requires operator resolution.
- An independent supervisor starts before allocation and enforces deadlines after
  controller exit. Release targets only the ledger's allocation and succeeds only on
  authoritative absence; inconclusive release preserves the ledger and blocks replacement.
- A unit starts only with its own full timeout remaining. Submission is
  idempotent and fenced by campaign/unit/execution identity. Durable output, not remote
  process status, proves completion; republish sealed output without recomputing the unit.
- A running campaign's plan may only grow. The controller rereads it before each unit, so
  appended units run on the held allocation; a plan that changes the campaign, session,
  deadline, inputs or an earlier unit is rejected and the running plan continues.
- Capabilities are bounded by object/method. Resume rechecks current-campaign outputs:
  optional-output 404 means unpublished; auth, expiry and transport failures are errors.
  Create-only publication never replaces completed bytes.
  Campaign directory inputs are staged at create-only keys.
- Snapshots contain added/content-changed durable outputs, not dirty worktrees or hidden
  interrupted publications. Failed progress is evidence, not restored work. A unit may
  explicitly publish atomically committed resumable progress at timeout; host loss still
  loses unpublished work. Restore is idempotent and rejects conflicting published bytes.
- Product tooling stages inputs, bootstraps hosts, runs commands and publishes snapshots;
  studies decide which units run. Host selection and operations belong to
  [remote compute](../remote-compute.md).

## Evolution and conformance

Reject unsupported explicit versions. Changes to choice identity, targets, value
perspective, WDL order, source meaning, or durable compatibility need a new contract.
