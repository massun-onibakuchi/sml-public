---
title: Chance-Aware Search
description: Native information-set PUCT/Gumbel on a public tree over chance and hidden cards, root and model simulations, seat-indexed utilities, targets, invocation modes, and reuse.
date: 2026-11-20
status: active
tags: [specs, search]
---

# Chance-Aware Search

## Contract

Search consumes actor [views](../../extern/splendor-game/docs/specs/observations.md) of [staged decisions](../../extern/splendor-game/docs/specs/staged-actions.md),
authoritative choices and native chance laws. It never calls Python per leaf or falls
back to a framework model. PUCT supports self-play, arenas and experiments; Gumbel
AlphaZero is optional.

Drivers (arenas, self-play, fixed-state targets, boards) own evaluators and scheduling and
reach search only through its public headers
([search.hpp](../../cppsml/include/cppsml/search/search.hpp),
[worker.hpp](../../cppsml/include/cppsml/search/worker.hpp)); dependency direction follows
the [module layering](experiment-system.md#architecture).

Each invocation resolves one closed `sml-puct-v12` or `sml-gumbel-alphazero-v8`
configuration. [search.py](../../splendor_ai/policies/search.py) owns its fields,
[search.hpp](../../cppsml/include/cppsml/search/search.hpp) its value ranges, including CLEANUP
budget overflow ([ownership split](experiment-system.md#architecture)). Gumbel fixes `c_visit=50`;
positive `improvement_scale` applies to halving, non-root selection and target improvement.

The batched evaluator receives each decision as its actor's view (`observe_actor`; a
[world-valued leaf](#world-valued-leaves) excepted) and
returns one finite logit per supplied choice, in supplied choice order (alignment is
positional; it echoes no keys), and a seat-indexed [utility](#utilities) vector. The
logits are the model's scores under its [policy law](model-training.md#policy-law), so
their softmax is the actor's policy. PUCT's search prior may temper that law as below.
Its adapter owns feature extraction, ONNX, the law, and WDL conversion; search is topology-independent.
Batching/padding may optimize work but MUST preserve supplied choices, legal widths, and
caller result order.

Each input names what the caller reads (`EvaluationNeed`): `Full`, `Utility` or
`Policy`. Search asks every entry for its utility alone. An evaluator that computes logits
apart from utilities (the [NNUE actor](nnue.md#actor)) leaves them empty there, and search
asks for them (`Policy`) only when a descent first selects among the entry's choices: most
expanded entries are leaves forever, so their priors are never computed. One that computes
both together (an EAT graph) returns both and is never asked again. Deferral changes no
number and no path: an entry's priors are a function of its view, and a descent waits for
them before it selects there. Priors requests are evaluator rows and calls like any other,
so a limit that counts work sees them. A state-only utility evaluator may receive no
choices on a utility request; policy requests always carry the authoritative legal list.
A raw-policy caller asks for `Policy`.
Inference provider selection and session safety follow
[model runtime ownership](model-training.md#u-verification-weights-and-graph-interface).

An invocation starts at a nonterminal MAIN/CLEANUP with multiple choices. Opening
selection receives episode-relative completed-turn ordinal (absolute ply minus
start ply); both phases share it and forced turns advance it. A detached caller
with no opening passes zero. Public results are detached aligned observations,
not trees, hidden state, state identities, or evaluator internals.

## Parallel roots

Independent roots may batch pending leaves, retaining separate trees, addressed
seeds, simulation order, and reuse state. Scheduling cannot perturb another root's
sequence; results return in consumer order. Batch membership is execution-only,
but batch-shape-sensitive evaluator floats may change argmax and trajectories.
Reproducibility therefore requires the same driver/evaluator/runtime, not merely
search configuration; stored PV targets remain authoritative. CPU thread counts
must not alter batch membership, row order, evaluations, or results.

## Utilities

Every value in search is a physical-seat-indexed utility vector in `[-1,1]`:

- **Shape.** `SearchEvaluation.utility` follows the engine's seat arrays: one entry per
  seated seat, zero beyond; a violating evaluation fails.
- **Backup.** An edge accumulates its actor's component; backup never flips a sign.
- **Evaluator mapping.** An actor-relative WDL head maps through `zero_sum_utility(actor, v)`,
  exact only for two seats; a wider game's evaluator writes every seat's utility itself.
- **Terminals.** The engine's outcome law over its winners
  ([staged actions](../../extern/splendor-game/docs/specs/staged-actions.md#game-rules)): a
  lone winner scores `1`, the loser `−1`, and a cap-only termination is a tie worth `0` to
  every seat.
- **Seat count.** Search, features and evaluators play cppsml's two-seat games and reject a
  root of another seat count. Records and results report the root actor's component as
  `root_value`.

## Public tree and information entries

One public tree holds decisions with every concealed identity removed:

- **Information entry:** statistics for an actor type (its concealed identities by slot)
  and simulation [population](#information-safety). Evaluate its actor view at most once
  for its utility and at most once for its logits, retaining aligned logits, utility and
  edge statistics. Single-choice decisions remain entries.
- **Chance:** no independent policy/value/visits. A public refill branches by card;
  a private reveal extends its owner's type without a public branch.
- **Terminal:** native terminal facts, no choices or evaluation.

Types share public choice consequences; buying a concealed card reveals a public branch.
Without concealment this reduces to ordinary chance-aware search. Draws sample uniformly
from the simulated world's remaining deck, not its public unknown set before hidden
identities are allocated. No hidden deck order or environment seed is available.

MAIN, draw, same-actor CLEANUP and automatic completion follow
[staged actions](../../extern/splendor-game/docs/specs/staged-actions.md#turn); no search edge precommits cleanup.

### Hidden worlds

Each simulation carries one complete world: its public decision plus an identity for every
concealed reserve, evolved with the simulation (a private reveal adds the drawn card, a
purchase makes its card public). Let `τ*` be the root seat's own concealed identities.

- A **root simulation** holds `τ*` and draws every other concealed card from the root
  seat's belief: jointly without replacement, from the tier's unknown cards the root seat
  cannot place, in seat then slot order, each card with the simulation's next `belief`
  draw. A reserve the worker's [belief](#belief-tracking) weighs draws in proportion to
  its weights over those cards (the inverse CDF of the weights in ascending card order);
  any other reserve, or one whose weights on those cards are all zero, draws uniformly.
- A **model simulation** draws every concealed card, the root seat's included, from the
  public belief: the root seat's joint identity is the one at quantile
  `frac(o + m·0.6180339887498949)` of its uniform enumeration (the mixed-radix index whose
  `j`-th digit picks the `j`-th concealed reserve's card among its tier's public unknown
  cards the earlier digits left), `o` derived once per invocation (`stratum-offset`) and
  `m` the model simulation's ordinal; every other card is drawn as a root simulation draws
  it (weighted where the belief weighs it), with the simulation's next `public-belief` draws.

Both beliefs conserve cards (each tier's unknown cards, joint without replacement). Without
a belief they are uniform priors; with one, the other seats' reserves follow a public
posterior over their play, never the root seat's own identities.

### Information safety

Root simulations and model simulations write disjoint entry layers:

- A root simulation writes the root seat's entries and every entry whose actor misses
  none of `τ*`'s still-concealed cards. An entry whose actor lacks one is
  *hidden-sensitive*: there the root simulation applies the entry's
  [resolution](#resolved-decisions), else samples the actor's choice from
  `(N(a) + P(a)) / (N + 1)` with its next `model-policy` draw, `N` the model layer's visits
  (none without a model entry) and `P` the actor's own prior, and writes nothing. It never
  creates or modifies a model entry; without one it expands the actor's view into a
  prior-only root entry.
- A model simulation reads and writes only model entries, for every seat, the root
  seat's hypothetical types included (`τ*` drawn there is a separate model entry).
- Model simulations run only while `τ*` is non-empty: before the `k`-th root simulation
  (counting from one) starts, `min(model_simulations, ceil(model_simulations·k/B))` have
  run, `B` the invocation's root budget. A fixed-budget invocation runs all
  `model_simulations`, any left after its root simulations end included; only a
  [selected-action](#selected-action-invocations) early stop runs fewer. An open-ended
  invocation paces them by `simulation_budget`, uncapped. The schedule reads only that
  ordinal, never `τ*` or the [credit](#shared-simulation) `τ*` shapes, so the model
  statistics a root simulation reads never depend on `τ*`. With `τ*` empty there is
  nothing to hide: every simulation is a root simulation, in-tree reveals are chance, and
  the partition is vacuous.

The model layer depends only on public history, seeds and evaluations, never the root's
actual concealed identities. Other seats' in-tree policies and inherited statistics
must satisfy [noninterference](../../extern/splendor-game/docs/specs/observations.md#noninterference).

This is not an imperfect-information equilibrium guarantee: a leaf utility vector
conditions on the leaf actor's view, including its components for other seats, unless the
leaf is [world-valued](#world-valued-leaves).

### Belief tracking

A worker's belief is a list of finite nonnegative weights `w(seat, slot, card)` over
concealed reserves of seats other than the root seat, ranging over each reserve's tier's
public unknown cards (the root seat's own concealed cards included: only a root
simulation's draw excludes them). It is public, so either simulation population may read
it without breaking [information safety](#information-safety). A search player computes it
with a `BeliefTracker`:

- **Self-model likelihood.** At every exposed decision, in play order, whose actor conceals
  between `1` and `max_concealed` reserves (default `1`, up to `3`), the tracker builds
  actor-view hypotheses from the decision's public projection:
  - With one concealed reserve: one view per candidate `c` (the tier's public unknown cards not
    yet ruled out); the chosen move adds `temperature · log π(a | view(c))` to `log w(c)`
    (ruling `c` out if illegal). Buying the sole concealed reserve ends its posterior.
  - With `2..max_concealed` concealed reserves: buying one concealed reserve publicly reveals
    `selected.target_card_id()`, fixes that bought card in the public projection, and updates the
    remaining `1..2` concealed slot(s). When multiple concealed slots remain, each slot's
    candidate `c` is evaluated against up to `R = 2` deterministic posterior-weighted,
    bonus-color-diverse partner representatives for the other concealed slot(s), aggregated via
    log-sum-exp `log Σ_r w̃(r) π(a | c, r)` and tempered by `temperature / remaining_slots` (ruling
    `c` out only if illegal under every partner representative).
  Choices while the actor conceals more than `max_concealed` reserves leave weights unchanged.
  A zero temperature only rules identities out.
- **Lifetime.** A reserve's weights start uniform when it becomes concealed (or changes
  tier) and end when it stops being concealed; a new game resets every reserve.
- **Posterior.** For the root seat's search, each tracked reserve of another seat gets
  `(1 − floor)·softmax(log w) + floor/U` over its `U` public candidates (`floor` in
  `[0, 1]`); the draw restricts it to the cards the root seat cannot place.
- **Accounting.** Tracker evaluations are separate from search work: arena players count
  them as `belief_updates`, `belief_evaluations` and `belief_calls`. A search waits for the
  tracker to fold every exposed choice before its root decision; on a clock that wait is
  the decision's time.
- **Self-play.** A self-play run with a `belief` gives every episode its own tracker under
  the generator's policy. It reuses exact likelihood rows in that episode's evaluator memo;
  misses share the scheduler's evaluator batches. Each seat's searches read its posterior.
- **Practical play.** An agent seat's [driver](versus.md#agent-search) folds the other seats'
  choices of the game's public history (every exposed decision with each concealed identity
  hidden, from the episode's record) before each search, yielding missing likelihood rows as
  pending rows ahead of its leaves and reusing exact rows in its memo. A history that does not
  extend the folded one (a reviewed position) starts the posterior again.

The tracker reads no concealed identity, so its posterior is a function of public history,
the self-model and its evaluations. Fixed-state comparisons accept per-root weights in the
same form.

### World-valued leaves

PUCT's `world_leaves` (absent by default) lets a root simulation value a leaf from its own
world instead of the leaf actor's view alone:

- `own`: when a root simulation first expands a [hidden-sensitive](#information-safety)
  entry, the evaluator values the actor's view with `τ*`'s still-concealed cards identified
  (the [privileged view](features.md#privileged-view) of the simulation's world: concealment
  flags kept, the cards out of the unknown pool), and the simulation backs that utility up.
  The entry's view, legal choices, resolution and prior stay the actor's: the evaluation's
  logits are discarded. A joint evaluator can score the actor's view in the same batch
  for its prior; its first use still respects the [deferred-prior ordering](#leaf-batches).
  A state-only value evaluator can defer scoring the prior until selection.
- `own_known`: the same leaves and card identification as `own`, except revealed reserves of
  non-acting seats clear their `concealed` flag (`concealed = false`, keeping the acting seat's
  own blind reserves concealed). This places revealed opponent cards in-distribution for
  actor-trained networks without requiring `world` auxiliary training; `world_leaf_calibration`
  still counts concealed reserves on the entry's actor view.
- `all`: also values the root seat's own leaves under the cards its world drew for the
  other seats.

With `world_leaves`, optional `world_leaf_calibration: {"scale": a, "bias": b[, "two_plus_bias": c,
"progress_bias": d]}` transforms only the backed-up world leaf actor's utility `u` to
`2 sigmoid(a logit(s) + b + c·1[concealed_others >= 2] + d·progress) − 1`, where
`s = clamp((1 + u)/2, 1e-6, 1 − 1e-6)`; absent or identity calibration leaves `u` unchanged,
including at ±1. A network's calibration is fitted by
[`window/calibration.py`](../../splendor_ai/training/window/calibration.py)
(`sml calibrate-world-leaves`, with `--known-world` for `own_known`) on hold-out decisions it
never fitted in which another seat conceals a reserve: the outcome log loss of its world view.

A memo entry is keyed by the view it scored, so world values and actor-view evaluations
never share one. Another seat's sampled choice still depends only on its own view and the
model layer; what changes is the utility the root seat's edges receive, which no longer
forgets what the root seat knows. With several other seats only `τ*` is identified under
`own` and `own_known`: no card the root seat does not hold enters the view. Under `own` and
`all`, the evaluator either trains a `world`/`world_td` head ([window fit](eat-generations.md#window-fit))
or relies on `world_leaf_calibration`; `own_known` with 4-parameter calibration avoids the
untrained concealed-flag shift directly.

A [reused](#seeds-and-reuse) subtree keeps the statistics its simulations gathered under the
belief of the earlier invocation. They were the simulations whose opponent made the observed
choice in its drawn world, so their worlds already follow the earlier belief times the
in-tree likelihood of that choice; new simulations draw from the updated belief.

## Shared simulation

Expand/evaluate root outside budget. Each simulation traverses to one unexpanded entry
of its population or a terminal, evaluates the former unless
[resolved](#resolved-decisions), and backs up its utility vector
into the entries it wrote. Terminal utilities follow [utilities](#utilities), never an
evaluation; target-score equal-turn termination takes precedence over the cap. Backup is
unweighted through chance. Each completed root simulation adds one root-edge visit; model
simulations never visit the root entry.

Ordinary `B` is `simulation_budget`, replaced only by root
[CLEANUP allocation](#cleanup-allocation). A fixed-budget invocation completes `B` root
simulations, except:

- *Credit:* a PUCT root [reused](#seeds-and-reuse) from an earlier invocation counts its
  inherited root visits toward `B` and completes `max(0, B - inherited)`, plus whatever
  CLEANUP minimum coverage still lacks. Gumbel takes no credit: sequential halving
  allocates the invocation's own simulations.
- [Selected-action](#selected-action-invocations) mode may stop earlier.

[Open-ended](#open-ended-invocations) mode has no `B`.

### Resolved decisions

An *exact* choice has a terminal turn outcome regardless of the draw: terminal CLEANUP;
MAIN with its only cleanup terminal; or MAIN with multiple cleanups where some wins
or all terminate, valued at the actor's best cleanup outcome. Draw-independent
native adjudication makes that value the same under every outcome.
An entry is *resolved* when some exact choice wins (*decisive*) or every choice is exact
(*final*). Only the round's closing seat, the one before the starting seat, can end the
game before the cap; cap-only draws are never decisive.

Let `v*` be the best exact outcome and `w` the lowest canonical choice attaining it:

- Every selection takes `w`, overriding noise, temperature, and normal allocation.
  Resolved Gumbel roots have sole active choice `w`.
- Expansion/traversal backs up `v*`, not evaluator value. Of resolved entries only the
  invocation's root, inherited or not, is evaluated, because results report its priors
  and evaluator value; selection, sampling and backup elsewhere read only the resolution.
- Root target is uniform over choices attaining `v*`, root value is `v*`, and visits
  are never noise-attributed. Do not teach canonical tie order via a one-hot target.
- Detection costs no simulation and changes no budget. Exactness is computed from the
  entry's own view; a reply resolved for one type, or under one draw, does not resolve its
  parent action over all outcomes.

Native transitions/adjudication are sole outcome authority. No handwritten move
preferences enter priors, selection, or unresolved values; strategic signals arrive
through the evaluator. Adding them changes the search contract. [Endgame
proofs](#endgame-proofs) add resolutions and exclusions only where native rules force
the outcome.

### Endgame proofs

A non-null `proof` (`horizon_turns`, `root_node_budget`, `entry_node_budget`) runs the
[sure-win solver](sure-win-proof.md) beside the statistics. Proofs read no evaluation or
visit and consume no simulation; only proven outcomes enter the tree.

| Where | Query and budget | Effect when proven |
| --- | --- | --- |
| Root in the seat's certificate | none | Resolved with the certified choice. |
| Root | Root seat's win, `root_node_budget` | Resolved; the certificate replaces the seat's previous one. |
| Each root choice, before simulations | Another seat's win after it, `entry_node_budget` | Choice *proven losing*. |
| Choice about to be selected, after simulations | Same, a second `root_node_budget` shared across reselections | Proven losing; the root selects again. |
| New non-root entry, not exactly resolved | Actor's win, `entry_node_budget` | Resolved. |

- Root rows apply in order, each only while the root is unresolved; an exactly resolved
  root runs none. Zero `entry_node_budget` disables entry and pre-simulation queries;
  `root_node_budget >= entry_node_budget`, so a root proves whatever its entry proved.
- A loss query proves the other seat's win from public knowledge, covering every draw
  and root-seat cleanup after the choice.
- **Proven resolution.** Selection takes the certified choice; a simulation reaching the
  entry backs up the actor's win there and descends no further. The root's target is the
  certified choice alone, its value the win. An entry's proof is the other seats' exact
  loss on that branch only.
- **Continuation.** A worker keeps one certificate per seat, from that seat's own root
  proofs. A detached root must be covered by its executable strategy, not merely admit
  a legal move named in a plan. Execution needs no fresh bounded proof.
- **Exclusion.** While some root choice is not proven losing, proven-losing choices are
  absent: no root selection or CLEANUP coverage picks them, and the target and every root
  estimate treat them as missing. With no visited choice left, the greatest logit is
  selected. If every choice ends up proven losing, the statistics' selection stands under
  the exclusion the simulations ran with.
- **Information safety.** Every query is a function of its actor's knowledge and the
  configuration. Exclusions and certificates belong to the root seat and never reach
  model entries or another seat's invocation.

### Simulation budget and turn work

Every discretionary phase gets its own invocation/budget; forced played decisions
use none. Do not split a turn allowance between phases before MAIN reveals whether
cleanup is discretionary. Turn work sums newly completed simulations; inherited
visits are evidence, not work. Equal resolved search configurations are budget-matched
in aggregate root visits, not necessarily equal realized work per turn.

## Gumbel AlphaZero

For masked logits `l`, base softmax priors `P`, evaluator value `V` (the entry actor's
utility component), visits `N`, and the entry actor's utility totals `W`:

```text
N_total = sum_a N[a]
Q[a] = W[a]/N[a]                                      # visited choices
Q_prior = sum_visited(P[a]*Q[a]) / sum_visited(P[a])
v_mix = (V + N_total*Q_prior)/(1+N_total)              # when N_total > 0
      = V                                             # otherwise
completed_Q[a] = Q[a] if visited else v_mix
sigma(x) = improvement_scale * (50 + max_a N[a]) * x
pi_improved = softmax(l + sigma(completed_Q))
```

Values use the bounded win-minus-loss scale, no per-node normalization. Unresolved
non-root selection maximizes `pi_improved[a] - N[a]/(1+N_total)` with canonical ties.

At an unresolved root set `m=min(K,max_considered_candidates,B)` and draw addressed
standard Gumbels `g[a]=-log(-log(U[a]))` once. Start with greatest `m` scores
`z=l+g`. With `R=ceil(log2(m))`, Sequential Halving:

1. Each phase's active choice gets `max(1,floor(B/(R*|S|)))` additional root-forced
   simulations, interleaved in canonical order.
2. After a complete phase retain greatest `ceil(|S|/2)` scores
   `z[a]+sigma(completed_Q[a])`, canonical ties.
3. If that phase cannot fit, spend the remainder among active choices with fewest
   invocation-local visits, taking greatest current halving score; this ends halving.
4. Select greatest score among active choices tied for most invocation-local visits.
   Once one remains (including `m=1`), all remaining simulations traverse it.

Always spend exactly `B`. Active sets and allocation visits are invocation-local;
aggregate tree statistics remain candidate-complete. Selection is not sampled from
`pi_improved`, which covers all choices including unvisited ones.

**Rounds.** A round gives each active choice one step-1 simulation. Its simulations
use distinct root edges, so they may await evaluation together, under these rules:

- Each keeps the simulation ordinal of its canonical position.
- Backups, allocation visits, and phase closure commit in canonical order after the
  round's last evaluation.
- Step-3 and single-active-choice simulations run one at a time.
- A round ends early before a root simulation that a model simulation must precede; the
  rest of the round follows that model simulation.

Results equal one-at-a-time execution except for [parallel-root](#parallel-roots)
float effects and memo hits.

## PUCT

`prior_temperature` is finite and strictly positive. An optional `prior_opening`
(`null` or absent disables it) supplies a positive `before_game_ply` and a finite,
positive `temperature`. The resolved configuration records `prior_opening` explicitly.
At every PUCT information entry, MAIN and CLEANUP, select opening temperature iff
that entry's own `decision.state.game_ply < before_game_ply`; otherwise select
`prior_temperature`. The search prior is `P_T = softmax(logits / T)`.
Both full and fast searches share the entire fixed schedule.

The cutoff counts absolute completed game turns, across all seats. Sixteen means
eight own turns each in two-player play, not sixteen rounds. CLEANUP shares its MAIN
turn's count; forced turns advance it. Unlike move-selection opening, late sampled
starts do not restart this window. Descendants at or beyond the cutoff already use
`prior_temperature`, even when their root uses the opening override. The schedule uses
only each entry's public state, so re-rooting preserves the temperature a fresh expansion
would use.
Subtract the maximum logit before dividing. `T=1` uses the unmodified evaluator
prior without extra normalization or allocation; `T>1` flattens and `T<1` sharpens.
This changes relative exploration weights, unlike `c_puct`'s common scale.

Raw logits, evaluator-policy priors (including reported `root_priors`), and evaluator
utility are unchanged. Hidden-sensitive model-policy sampling keeps the raw prior
pseudo-count `P`; its visit component `N` can change through tempered model-layer PUCT.
The evaluator memo stores raw evaluations; deriving a new entry from a memo hit never
tempers an already tempered prior. Reused entries retain their state-local temperature.
Gumbel is unchanged.

Mix root-only Dirichlet once when enabled:
`P_select=(1-epsilon)*P_T + epsilon*eta`, `eta~Dirichlet(alpha*1_K)`.
Elsewhere use `P_T`. Disabled noise consumes no draw. The uniform
[CLEANUP-root allocation](#cleanup-allocation) overrides this prior, not its descendants.
At unresolved entries choose maximum score with canonical ties:

```text
Q[a] = W[a]/N[a] if visited else V-fpu_reduction
U[a] = c_puct*P_select[a]*sqrt(1+sum_b N[b])/(1+N[a])
score[a] = Q[a] + U[a]
```

`fpu_reduction` is signed: positive discourages unvisited choices, negative encourages
them. Evaluator offsets affect first-play and backed-up subtree values differently.

For each root simulation, compare actual selection to selection using `P_T`
at identical pre-selection statistics. Count noise attribution exactly when they
flip. This is a direct counterfactual on already-noisy statistics, not a separate
noise-free trajectory. Non-root and re-root-inherited visits are clean.

```text
n_clean = n_raw - n_noise
minimum_clean = max(1,ceil(sum(n_raw)/8))
effective_counts = n_clean if sum(n_clean)>=minimum_clean else n_raw
q = n_raw/sum(n_raw)
```

The policy target uses all aggregate visits, independent of **move-selection**
temperature at a fixed searched tree. Prior temperature changes allocation and can
therefore change both policy and searched-value training labels.
Effective counts affect only selection and root value; a training preparation may train on
them instead ([noise-cleaned target](model-training.md#prepared-rows-and-objective)).
Move-selection opening temperature applies while the episode-relative ordinal is below
`move_selection.opening.turns`; otherwise use `move_selection.temperature`. Positive
temperature samples proportional to `effective_counts^(1/T)`; zero takes maximum with
canonical ties.

### CLEANUP allocation

Non-null `cleanup` forces coverage of return choices rather than trusting weak priors.
It changes only CLEANUP roots, not MAIN roots or interior CLEANUP nodes:

| Aspect | Rule |
| --- | --- |
| Budget | `minimum_visits*K + additional_simulations` aggregate root visits; reject uint32 overflow at `K=65535` |
| Prior | Uniform `1/K`; no Dirichlet/noise attribution; still evaluate original logits/value |
| Allocation | Force the lowest-index least-visited choice below `minimum_visits` aggregate visits (in-flight simulations included), even past the budget; then PUCT |
| Target | `softmax((50+N_max)*Q)` using aggregate means/visits, reuse included |
| Selection | Maximum `Q`, canonical ties, independent of temperature, no draw |
| Value | Target-weighted mean `Q` |

Resolved roots retain resolved semantics under this budget. `minimum_visits` is an
authored tradeoff, not a certified quality level.

### Leaf batches

A PUCT driver may descend up to `leaf_batch` simulations of one tree per evaluator call
(`SearchSession`, `ArenaMatchup::leaf_batch`, `TurnSearchDriver`), alone or beside other
roots' leaves; one is the sequential search above, whose every simulation reads its
predecessor's backup. Unlike [parallel roots](#parallel-roots), a leaf batch above one
changes the selection sequence by design, with identical evaluator floats: it is an
execution setting of the driver, never of the closed search configuration, so equal
configurations stay budget-matched, not identical search operators. Drivers record each
searched player's leaf batch with their evidence, and a comparison holds it fixed unless
it is the subject. A leaf batch is a *round*:

- **Virtual visits.** An edge counts its in-flight simulations `F[a]` (selected, not yet
  backed up), each as a visit at its current estimate: selection reads
  `N'[a]=N[a]+F[a]` in both `U` and `sum_b N'[b]` while `Q[a]` keeps `W[a]/N[a]` (or the
  first-play value while `N[a]=0`), the CLEANUP forcing rule reads `N'`, and noise
  attribution compares both selections at the same `N'`. In-flight simulations therefore
  only lower a choice's exploration term; they carry no loss. Real `N`, `W`, targets,
  values, visit counts, credit and retained statistics never hold virtual state; a round
  closes with none in flight, and an abandoned round releases it.
- **Settlement.** Within a round an earlier simulation is visible to a later one only as
  a virtual visit: every simulation's backup lands when the round settles, in simulation
  order, whether its leaf was evaluated, served from the memo, resolved or terminal. An
  entry the memo or the evaluator completes below the root is installed at settlement
  too, so a memo hit is indistinguishable from an evaluation within the round and no path
  depends on what earlier invocations evaluated ([memo](#seeds-and-reuse)). A simulation
  reaching an entry an earlier simulation of the round is expanding waits there, so no
  view is evaluated twice and no stale value is backed up; it resumes below the installed
  entry at settlement and *carries over*: it joins the next round, which starts beside it
  and sees it as a virtual visit, and settles with that round.
- **Deferred priors.** A simulation that must select in an entry whose priors were
  deferred requests them and suspends there; a later simulation reaching that public node,
  through any type's entry, waits for it, since everything below the node is reached
  through it. The next call installs the priors and every suspended simulation descends
  on within the round, in simulation order, so each sees exactly the virtual visits it
  would have seen had the priors been there. A round therefore costs one evaluator call,
  plus one per depth at which a simulation first selects in such an entry; an evaluator
  that defers nothing pays no second call, not even for the simulations that waited.
- **Rounds.** Root simulations keep ordinals in start order, consecutive per population;
  a simulation in flight is spent: it counts toward the budget, the visit limit and
  readiness as its edges' selection visits, and never starts again. A round starts at
  most `leaf_batch` simulations less those carried over, so at most `leaf_batch` are in
  flight and no batch holds more leaves, and at most the root work still owed: a fixed
  budget's uncredited remainder or the CLEANUP coverage still lacking; an open-ended
  invocation's distance to its visit limit, or only what its readiness needs once a stop
  is requested or its limit is due. Model simulations run in rounds of their own, never
  starting with root simulations: before the first root simulation of a *window* of
  `leaf_batch` consecutive root ordinals, the model simulations due before the window's
  last ordinal
  have started; the last window ends at the invocation's bound on root simulations, `B`
  for a fixed budget and the visit limit for an open-ended one. The window is a function
  of ordinals, `leaf_batch` and that invocation parameter alone, never of credit,
  coverage or readiness, so the model layer a root simulation reads stays independent of
  `τ*`; a fixed budget still runs every model simulation left after its root work.
- **Stops.** [Selected-action](#selected-action-invocations) and
  [open-ended](#open-ended-invocations) checks run between rounds: an early stop may
  spend up to `leaf_batch-1` simulations past its decided point, and a decided selection
  abandons the simulations still in flight, backing up nothing; a visit limit, a stop
  requested during a round or a limit due after it is honored after the round, carried
  simulations settling first, and batching adds no root visit beyond what readiness
  still requires, which keeps its precedence over all three.

With `leaf_batch=1` every rule reduces to the sequential one. Gumbel ignores the setting:
its [rounds](#gumbel-alphazero) already batch distinct root edges.

### Selected-action invocations

Selection-only consumers (arenas, not self-play/fixed-state comparison) may stop
without a retained tree. The visit lock applies to PUCT with no root noise, zero
effective move temperature, no reuse or CLEANUP allocation, and no entry proofs.
A resolved root needs no visits. Otherwise, after `n` completed simulations,
with `R=B-n`, leader `L` is unchangeable when every other choice satisfies:

```text
N[a] + R + [a < L] <= N[L]
```

The canonical tie term preserves full-budget selection. With root proofs, verify the
locked leader with the usual loss query. If it loses, finish allocating **without**
changing the search mask, then reselect and verify using the remaining proof allowance.
Other configurations spend the full budget. A [leaf batch](#leaf-batches) checks between rounds. Changed
subsequent evaluator batching remains subject to [parallel-root](#parallel-roots) float
qualifications.

### Open-ended invocations

Wall-clock play/pondering and [time-controlled arenas](experiment-system.md#time-controlled-arenas)
require PUCT, no root noise, reuse, and at most one model simulation per root simulation
(`model_simulations <= simulation_budget`); reject other settings before evaluation.
`simulation_budget` does not bound it.
Retain the entire tree and accept a thread-safe stop, an optional limit and a positive
aggregate-root-visit limit. Terminate only when stop is requested, the limit is due or
the visit limit is reached, and the root is ready: resolved, every CLEANUP-allocation
choice visited, or otherwise one root-edge visit. Readiness is a prerequisite, not an
independent stop condition. Check between completed [rounds](#leaf-batches), after
evaluating/backing up pending leaves.

A limit ends the invocation from its own progress. The worker asks it before every round,
including rounds that needed no evaluation, with the invocation's completed root and model
simulations, evaluator rows and calls, the root simulations still in flight, visit
headroom, whether the root is resolved and selects by visits, and on demand the root's
standing on backed-up statistics among choices in play: leader and runner-up visits, and
whether a choice holding a given share of the leader's visits (at least four) has a
greater mean value than the leader. Once due it is
asked no more; it is told the final progress exactly once when the invocation ends, so a
limit serving several invocations over one decision accounts for each. The clocked
surfaces' limit is the [turn timer](versus.md#time-allocation).

CLEANUP roots use the [allocation](#cleanup-allocation)'s forcing rule. Completed counts
measure this invocation only. The protocol is never budget-matched; self-play never uses
it.

### Playout-capped self-play

A [playout-capped](self-play-loop.md#playout-cap) episode runs two PUCT classes on one
worker. Each turn is full when `u01(derive64(turn seed, "playout-cap")) <
full_search_probability`, so its MAIN and CLEANUP share the class; the class is the turn's
schedule, not a count of completed simulations. A full turn runs the episode's
configuration. A fast turn runs it without root noise, with a smaller positive
`simulation_budget`, no more `model_simulations` (they run even when credit leaves no
root work), and a CLEANUP allocation no larger than the full one, present exactly when it
is: forced coverage defines the CLEANUP target. Fast turns keep move selection, opening
temperature included. Classes share tree, credit and memo ([reuse](#seeds-and-reuse)),
unlike KataGo, which clears full searches' trees.

## Results

Return algorithm, authoritative keys, target, selected choice, raw/noise visits,
nullable unvisited mean action values, the evaluator's root priors before noise,
evaluator/root values, completed root simulations, model simulations, the reuse and
root-resolution flags, and [proven-losing](#endgame-proofs) flags, all candidate-aligned.
Aggregate statistics may include prior visits; completed and model simulation counts
never do. Model simulations are zero whenever the root seat conceals no card. Gumbel
noise counts are zero. Root priors are diagnostics, never a target.

Unresolved root value is effective-count-weighted `Q` for ordinary PUCT or
`pi_improved`-weighted completed Q for Gumbel; resolved/CLEANUP roots use their rules.
Targets are float64 at the search boundary, including detached fixed-state exports; PV
persistence precision is owned by [source data](pv-source-data.md#decision-tables).
Invalid/nonfinite settings, evaluations, chance sets, or results fail before consumption.

## Seeds and reuse

[Addressed seeds](experiment-system.md#execution-seeds) separate environment, root and
model randomness. Each simulation population has its own ordinal; within a simulation,
one shared draw ordinal advances across its domains. Forced simulations use the same
addressing. Scheduling, threads and batches do not select random streams.

Reuse matches the public decision and the root seat's type (together, the exact view)
and phase under identical evaluator, algorithm, settings, and choice semantics; otherwise
start fresh. The two [playout-cap](#playout-capped-self-play) classes count as identical
settings. A private reveal does not branch the public tree, so reuse across another
seat's blind reservation is ordinary. Root statistics depend on the concealed cards of
the seat that wrote them, so a tree passes to another seat only when its root seat
concealed nothing; the same seat always may inherit it. Ordinary reuse searches
materialized descendants under the previously selected action, including past the
opponent's turn. Open-ended reuse can match anywhere in its whole tree, including
its root. Retain logits/value and aggregate statistics of both populations, not old root
exploration: Gumbel redraws/reset allocations, PUCT redraws noise/reset attribution, and
mixed priors never become base priors. Chance branches/outcomes persist, not draw cursors;
new fixed invocations address fresh IID draws. Open-ended chance and model addressing
instead continues across invocations on one retained tree: a resumed root keeps its
decision seed, so restarting would repeat its draws. A fresh tree restarts addressing, so
its draws never depend on the worker's earlier invocations. Inherited PUCT root visits
count toward a fixed budget ([credit](#shared-simulation)).

Evaluator memoization is disposable and distinct from tree reuse: a hit supplies an
evaluation, never visits. An evaluation may serve a request only under the same evaluator
identity (weights, feature and choice semantics, catalog, utility mapping, output-affecting
runtime settings) and an identical evaluator input, ordered choices included. The exact
actor view and phase determine that input, so they are a sufficient key: hypothetical
worlds sharing a view evaluate once. A coarser key requires the evaluator to guarantee
identical inputs and to map utilities to the requesting view's seats. Memos never cross
evaluator identities, so different models never share one. A memo holds utility-only
evaluations as returned, logits included only where the evaluator volunteered them, so a
hit leaves an entry exactly as an evaluation would; deferred priors an entry later
requests are not memoized. Scope, lifetime, capacity and eviction are execution choices;
a memo has no portable identity or reproducibility authority beyond the
[parallel-root](#parallel-roots) float qualification.

## Fixed-state operator comparison

Detached batches search identified supplied MAIN states (complete worlds, viewed as the
actor) with fresh trees, authoritative order, and coordinate-addressed seeds
independent of batch order. No opening schedule
is inferred without an episode origin. Targets/statistics are detached observations,
not new episodes or contemporaneous self-play.
