---
title: PPO Training
description: Search-free rollouts, PPO labels and updates, atomic commits, and probes.
date: 2026-11-14
status: active
tags: [specs, ppo, self-play, training]
---

# PPO Training

## Scope and ownership

PPO owns search-free rollouts, labels, updates, commits and probes.
[Model and training](model-training.md) owns the shared network/checkpoints/ONNX actors;
[experiment system](experiment-system.md) owns arenas, behavior laws and seeds.

```mermaid
flowchart LR
  C[Commit k] --> R[Raw-policy arenas:<br/>self-play + snapshot pool]
  R --> P[Recorded per-seat rows]
  P --> L[Pre-update labels]
  L --> U[Update]
  U --> N[Commit k+1]
  N --> C
```

## Run definition

`sml-ppo-run-v8` binds initialization, game/safety limit, seed, rollout/snapshot mixture,
advantage and critic λ schedules, the learner's policy law, policy regularization, update
controls with the parameter average, behavior-parity bound and optional probes. Closed
fields/ranges are owned by
[ppo/contracts.py](../../splendor_ai/ppo/contracts.py).

- `checkpoint` (a learner checkpoint or an `sml-eat-checkpoint-v5` weights file) contributes
  parameters only; AdamW moments start fresh. `fresh` builds `model` from its seed (a new
  architecture or seat count). Dropout MUST be 0: the update's π_θ is the function that
  acted, and a resumed run reproduces an uninterrupted one.
- `policy.law` (`leaf` or `staged`) is the learner's [policy law](model-training.md#policy-law)
  whatever the initialization's: its commits, actors, snapshots and reference read their
  scores under it.
- Identity is the SHA-256 of the RFC 8785 resolved definition without `iteration_bound` (a
  completion target; raising it extends the run) and `probe` (evidence, never a training
  input). Locators, devices, workers and the stop point are execution settings.

## Rollout

Each iteration plays the current actor on fresh seat-swapped initial-setup pairs
([seeds](experiment-system.md#execution-seeds)):

- self-play pairs train both seats;
- once the snapshot pool is non-empty, `round(pairs · history.share)` pairs face snapshots
  drawn uniformly without replacement, and only the learner's seat trains. Every
  `snapshot_every` iterations the actor joins the pool, which keeps the newest `size`.

All of an iteration's matchups, each under its own seed root, play in one arena run.
Every seat samples the plain `sml-pv-raw-policy-v7` law of the EAT actor, without `exploration`
([evaluation policies](experiment-system.md#game-and-policy-contracts)). The run records every
exposed decision of every training seat as a row
([arena training rows](experiment-system.md#evaluation-arenas-and-public-operations)); rows
reach the learner as native columns, without per-row objects or replay. Chance, forced
choices and the other seats' moves are environment transitions.

Reward is the seat's [terminal utility](search.md#utilities). A rollout whose capped
share exceeds `cap_halt_share` halts the run.

## Labels

A seat's trajectory is its exposed decisions in play order; `Δ` counts its own turns
completed between consecutive decisions (0 from MAIN to its CLEANUP; forced turns count).
γ = 1; both λ schedule endpoints lie in `[0,1]`. With pre-update estimates `e` and terminal outcome `z`:

```text
G_last = z
G_i    = (1 − λ_{i+1}^Δ) e_{i+1} + λ_{i+1}^Δ G_{i+1}        λ^0 = 1
λ(s)   = opening + (end − opening) · min(1, leading prestige / 15)
```

- λ depends on public state at the bootstrap point, not realized future. Equal endpoints
  give TD(λ); both 1 give the terminal outcome.
- Advantages: `A = G − e` with scalar `e = p(win) − p(loss)`; `normalize` standardizes them
  once per rollout over learner rows.
- Critic labels: the same recurrence over `[loss, draw, win]` distributions, keeping draw mass.
- Labels come from the network before the iteration's update, never from a critic refit on
  the same rollout.

Advantages and critic labels share one columnar trajectory plan, checked for grouping
and own-turn clocks, and the recurrence in
[value_targets.py](../../splendor_ai/ppo/value_targets.py).

## Update

Learner rows in fixed minibatches, `epochs` passes in random order. Labels, the update and
its statistics read the network through the supervised fit's packed training entry and
share its AdamW construction and gradient clipping
([model and training](model-training.md#u-training)):

```text
loss = −mean(min(c A, clip(c, 1 − clip, 1 + clip) A))        c = π_θ(a|o) / π_old(a|o)
     + loss_weight · CE(critic label, WDL_θ)                  through the shared trunk
     + mean_o R(π_θ(·|o))                                      policy regularizer, nats
     + α · mean_o KL(π_θ(·|o) ‖ π_ref(·|o))                   reference KL
```

- Every π (π_θ, π_old, π_ref) is the network's scores under the run's
  [policy law](model-training.md#policy-law). Under the staged law the label credit `C` is a
  constant of the backward pass: `∂ log π(k)/∂s(j) = δ_kj − π(j)`, the leaf softmax's
  Jacobian evaluated on the staged law, so a group's best leaf is not charged its siblings'
  deficit; the forward values (ratio, parity, guard, KLs, regularizer) are the exact law.
- Rows are π_old's own samples, so the surrogate is plain PPO. The run halts when π_old
  misses a recorded behavior log-probability by more than `parity_max_abs_gap`, or on a
  non-finite loss; a halted iteration is never committed.
- Policy terms are training tools outside the objective (expected terminal utility against
  the self-play and snapshot mixture); null drops a term.
  - Regularizer `R`, every exposed row, no per-observation target and no reference policy:
    - `{kind: entropy, coefficient: c_H}`: the flat bonus `R = −c_H H(π)`.
    - `{kind: stage, coefficients: {family, intent, parameter}, reference: {null_share,
      family}}`: per-stage KL over the decision's [action tree](../../extern/splendor-game/docs/specs/staged-actions.md#action-tree)
      to its declared [stage reference](experiment-system.md#stage-reference) `m`, stage laws
      summed from π, `sg` a stop-gradient:

      ```text
      R = c_F KL(P_F ‖ m_F) + c_G Σ_f sg[P_F(f)] KL(P(·|f) ‖ m(·|f))
                            + c_P Σ_g sg[π(g)]  KL(r(·|g) ‖ m(·|g))
      ```

      Its value splits `KL(π ‖ m)` by the chain rule. With equal coefficients and no null
      share, its gradient is the flat bonus's less the credit a family earns for its
      intents' entropy and an intent for its parameters'
      (`test_the_stage_regularizer_drops_only_the_credit_for_children_entropy`). On
      CLEANUP rows only `c_G` acts.

      `family: uniform` keeps `m_F` uniform over the legal families. `family: marginal`
      sets each MAIN row's `m_F` to the family prior ρ restricted to its legal families,
      ρ fitted once per iteration to π_old on the rollout's learner MAIN rows:

      ```text
      ρ = argmin_ρ mean_s KL(P_F^old(·|s) ‖ ρ|L_s)    ρ(f) ∝ mean P_F^old(f|s) / mean(1{f ∈ L_s} / Σ_{L_s} ρ)
      ```

      (`test_the_family_prior_minimizes_the_family_kl_on_legal_sets`). The minimum is
      the position–family mutual information on legal sets, so `c_F` charges a family law
      only for its dependence on the position, never for an average that differs from
      uniform; ρ is a pure function of the rollout and π_old, so a resume refits it.
  - Reference KL (`α` = `alpha`, `R` = `refresh_every`): `π_ref` is the actor of commit
    `R ⌊k / R⌋` for iteration `k`, so the term is zero at each reset and resists drift in
    every direction within a period. It stays on the joint law: zero at its reference, it
    pays no label credit.
    The frozen reference supplies only its legal-action log-distribution to the update
    and post-update KL diagnostic; learner diagnostics and critic labels come from the
    learner, not the reference.
- The first `value_warmup_iterations` train only the WDL readout, for `value_warmup_epochs`.
- The KL guard is categorical: `D = mean_o Σ_{a legal} π_old(a|o) [log π_old(a|o) − log π_θ(a|o)]`
  over the minibatch's observations, with π_old the iteration's starting policy over every
  legal candidate, recorded before the first step. Each minibatch's forward reaches the host
  before its step; a minibatch with `D > target_kl` takes no step and ends the iteration's
  update. The previous step can still overshoot and unvisited states can drift, so it is not
  a hard trust region. Gradients clip at `gradient_clip` (global L2 norm).
- `average` (null or `{decay}`, decay in `(0, 1)`) keeps an exponential moving average of
  the parameters, `θ̄ ← decay · θ̄ + (1 − decay) · θ` after every optimizer step, from the
  initial parameters. It is a published actor only: rollouts, the snapshot pool and the
  reference read θ, never θ̄.
- The sampled k3 statistic and the clip fraction (`|c − 1| > clip`) are diagnostics only.
- Transfer minibatches once per iteration and synchronize guards/statistics once before
  each step.

## Commits, resume and halts

A run lives in `run_root/<identity>/`. Commit `k` is published atomically after iteration
`k − 1`: the learner state (network, optimizer, snapshot pool, sampling
RNG, the parameter average), that iteration's immutable `sml-ppo-iteration-v7` record, and
actor `k` as `sml-eat-checkpoint-v5` weights and `sml-eat-onnx-v5` export, with the
averaged actor `k` (`average.pt`, `average-onnx`) beside it in a run that averages. Commit 0
holds the initial state and actor. Each record names its contract, so a run resumed under
a later record schema keeps its earlier records as written.

- Resume continues from the newest commit: an interruption loses at most the iteration in
  flight, and a partial commit never appears. Recovery state need not outlive newer commits;
  records, pool actors, probed actors (with their averages) and the current reference
  actor stay, so a resume rebuilds `π_ref` from its commit.
- A halt (cap rate, behavior parity, non-finite loss) is recorded with its evidence; a
  halted run never resumes.
- Records are the durable evidence of iterations;
  [ppo/run.py](../../splendor_ai/ppo/run.py) and
  [ppo/objective.py](../../splendor_ai/ppo/objective.py) own their fields.
  Constraints:
  - `rows` counts every seat's exposed decisions, `learner_rows` the training seats' rows;
    update statistics cover training seats' rows only.
  - `reference_iteration` names the reference commit, null without a reference KL;
    reference statistics are KL(π_θ ‖ π_ref).
  - Policy-shape, update-movement and advantage statistics are also given per
    [game stage](#game-stages). Every stage is always present; its values are null when it
    has no rows, and its explained variance when its return is constant.
  - Normalized entropy is the per-row mean of `H / ln(max(K, 2))`, not a ratio of aggregate
    means.
  - Blind mass is the policy's mass on blind reservations over a stage's rows where one is
    legal; finish mass its mass on finishing candidates over the `finish` stage.
  - Action-tree statistics (`tree_main` over MAIN rows, `tree` per game stage) are taken
    against the run's declared stage reference (uniform without a stage regularizer; with
    a marginal family reference, the iteration's fitted ρ at the family stage): stage
    entropies (summing to `H(π)`), stage KLs, the heaviest family, intent and parameter
    masses, take/reserve/buy masses, and null mass where the null is legal. Records also
    count chosen null moves, and `update.family_prior` is the fitted ρ (null otherwise).
    `next_average` names the averaged actor (null without `average`).

### Game stages

[game_stages.py](../../splendor_ai/ppo/game_stages.py) owns the ordered diagnostic
partition: CLEANUP separately; MAIN by opening, finishing opportunity, lost final round,
high-confidence value, race, engine building, then midgame.
Stage thresholds do not affect training or λ. All tests read the rows' recorded actor-view
columns, including their [game facts](experiment-system.md#evaluation-arenas-and-public-operations);
confidence uses frozen pre-update value. Fixed-bank comparisons use one anchor's values
to avoid changing membership with each evaluated critic. A finishing opportunity is
not a certified win.

## Probes

At iterations divisible by `every` and at the run's end, the actor plays the probe opponent,
both greedy (`greedy_pairs`) and, with `searched`, both under that search (`pairs`). Each
result carries its settings; an end-of-run probe is keyed by iteration and settings, so an
extended run or new settings probe again. Probes never steer training, halt it or select a
checkpoint.
