---
title: Model and Training
description: Policy/value semantics, objective, initialization, recovery, export, and evaluation.
date: 2026-09-16
status: active
tags: [specs, ml, training]
---

# Model and Training

## Scope and ownership

This contract owns fixed-source fitting and checkpoints for both policy-value families,
the EAT network, and its qualified ONNX inference. [NNUE](nnue.md) owns the sparse
networks and integer inference. [EAT features](features.md), [PV sources](pv-source-data.md)
and the [experiment system](experiment-system.md) own inputs, targets and artifact composition;
[PPO](ppo-training.md) and the [self-play loop](self-play-loop.md) own their controllers.

Prepared caches and [evidence windows](eat-generations.md#window-fit) feed one
[supervised update engine](../../splendor_ai/training/engine.py). Row sources own batch order
and packing; model adapters own scoring, loss and parameter constraints. Recipes choose targets
and outputs, not update loops. PPO shares [optimizer operations](../../splendor_ai/training/optimization.py)
but defines its [own update](ppo-training.md#update).

## Policy-value model

### U policy-value evaluator

`sml-eat-policy-value-v6` consumes `sml-eat-semantic-v5` through one shared
MAIN/CLEANUP route. Its output is choice-aligned policy scores, which its
[policy law](#policy-law) turns into the policy, and actor-relative WDL logits in
`[loss, draw, win]` order. Search derives
`softmax(WDL)[win] - softmax(WDL)[loss]` once and vectorizes it per seat
([utilities](search.md#utilities)); there is no scalar or per-seat value head.
The ordered model interface is:

| Input | Tensor type/shape |
| --- | --- |
| `entity_tokens` | float32 `[B,27,45]` |
| `entity_masks` | bool `[B,27]` |
| `candidate_action_tokens` | float32 `[B,K,9]` |
| `entity_reference_indices` | int64 `[B,K,2]` |
| `action_masks` | bool `[B,K]` |
| `decision_context` | float32 `[B,2]` |
| `eligible_nobles` | bool `[B,K,3]` |
| `unknown_cards` | bool `[B,90]` |
| `pool_card_tokens` | float32 `[90,45]`, one table per call |

Outputs are `policy_logits:float32[B,K]` and `wdl_logits:float32[B,3]`.
Masks use true for present/legal/eligible. [Features](features.md) owns field meaning.
[config.py](../../splendor_ai/eat/config.py) owns model configuration: width, layer/head counts,
feed-forward width, dropout, optional [structural variants](#structural-variants), the
optional [policy law](#policy-law), the optional [value readout](#value-readout) and the
optional action context, in which each candidate also reads its decision's legal candidates.
The reference omits the architecture object; an explicit variant must differ from it.

```mermaid
flowchart LR
  E[Semantic entities + phase] --> S[Relational state encoder]
  D[Unknown-pool composition, per tier] --> T[Tier summary rows]
  T --> S
  R[Target and noble references] --> G[Reference gather]
  S --> G
  C[Semantic legal choices] --> P[Independent candidate cross-attention]
  G --> P
  S --> P
  P --> L[Choice-aligned logits]
  S --> V[State-only WDL readout]
```

Durable architectural constraints:

- No position embeddings. Seat swaps preserving actor-relative meaning preserve
  tensors/outputs. Entity permutations with remapped references preserve logits;
  choice permutations only permute policy outputs. Padding/enumeration never affects WDL.
- Attention-pool unknown cards per tier into its summary entity; empty tiers add nothing.
  Embed and score the shared pool table once per call, then apply each decision's
  membership. This must equal embedding the same cards per decision.
- Contextualize state entities before reference gathering. Each candidate gathers
  its target and noble representations, substitutes role-specific null vectors, and
  independently cross-attends to state; candidates never attend to one another.
  The value route is a learned state query, not another state Transformer.
- Add phase to the actor row through a bias-free projection. MAIN gathers the projected
  sum of eligible nobles or null; CLEANUP gathers its selected noble.
- One two-layer MLP embeds whole entity rows, including pool cards. Seeded initialization
  and parameter order must support exact same-stack restoration.
- The concealed-flag input starts at zero weight; pool-size and deck-count weights start
  at their mean. These trainable initializations consume no randomness.

Model width must be divisible by the attention-head count. Configuration is explicit and not
restricted to the default dimensions. Padded policy logits are `-1e9`; never truncate choices.

### Value readout

Absent, the WDL is the state-only readout above. `value_readout: {kind: "candidate_pool",
heads: H}` (H divides the width) reads the decision's legal candidates beside it:

```text
c_i = [candidate_i, attended_state_i]         the policy scorer's input, 2w
h_i = GELU(Linear(LN(c_i)))                   the policy scorer's hidden layer, w
α_hi = softmax_i(Linear(w, H)(stopgrad h_i))  one softmax per head over legal candidates
pooled = concat_h Σ_i α_hi · MLP(c_i)[h]      MLP = LN(2w) → Linear(2w, w) → GELU → Linear(w, w)
WDL = Head([readout, pooled])                 Head = LN(2w) → Linear(2w, 2w) → GELU → Linear(2w, 3)
```

The scoring weights are the value's own and the hidden layer is read without gradient, so the
value loss trains the pooled features and the trunk but never the policy scorer. Padding,
illegal slots and candidate order do not change the WDL (up to float summation order); a
candidate's own inputs do. Scores, weights and the pooled sum run in float32 under autocast.
The state-only head is not built; `value_packed` (a WDL without candidates) exists only for
the state and `state_seat` readouts.

`value_readout: {kind: "state_seat", queries: Q}` replaces the single value query with `Q`
learned state queries plus the actor seat row and an attention-pooled opponent seat summary
(2–4 player symmetric), projected through `LN((Q+2)w) → Linear → GELU → Linear(w, 3)`. It
reads no candidate features and supports `value_packed`.

### Structural variants

Each option biases the state encoder (or, for `policy_gate`, the policy cross-attention);
inputs, outputs and the interface are unchanged.

- `relation_bias`: a per-layer, per-head attention bias indexed by the (query, key) row
  relation: the two row types (entity kind, reserved apart from market cards) and whether
  both rows belong to one seat. It reads row content and actor-relative seats, never
  position, so the evaluator's invariances hold.
- `unknown_pool: player_conditioned`: each seat row also attends the actor's unknown pool
  through tier queries conditioned on that row.
- `unknown_pool: seat_multihead`: multi-head tier summaries before block 0 plus per-seat
  tier-specific multi-head unknown-pool queries read after block 0 (once player rows have
  attended to nobles, market cards, bank and opponents), added back to each seat row through
  a zero-initialized residual projection.
- `feed_forward: swiglu`: `W2(silu(Wg x) ⊙ Wv x)` with `feed_forward_width` gate units.
- `attention_gate`: a query-dependent elementwise sigmoid gate on each head's attended values
  before the output projection (Qiu et al., 2025).
- `value_residual`: mixes layer-0 attention values into each later block's attention values
  through a learned per-channel sigmoid gate (ResFormer, Zhou et al., 2025).
- `depth_readout`: content-adaptive depth-attention mixing (AttnRes) over `[h_0, ..., h_L]`
  producing separate policy and value state grids.
- `depth_attention`: full content-adaptive depth-attention mixing over `[h_0, ..., h_ℓ]` before
  each state block `ℓ >= 1` (AttnRes, Kimi / Moonshot, 2026), initialized near standard
  residual flow.
- `policy_gate`: a query-dependent elementwise sigmoid gate on policy cross-attention outputs
  before the output projection, independent of `action_context`.

Relation bias and player-conditioned pooling start inert and preserve the reference's seeded
predictions; SwiGLU, attention gating, `seat_multihead`, `value_residual`, `depth_readout`,
`depth_attention` and `policy_gate` do not. Warm starts require identical configuration.

### Policy law

The configuration's `policy_law` names how a decision's leaf scores `s` become its joint
law π over the engine's [action tree](../../extern/splendor-game/docs/specs/staged-actions.md#action-tree):

- absent: the leaf law, `π = softmax_k s(k)`. A group's odds grow with its number of
  near-equal leaves.
- `staged`: each group is scored by its best member:

  ```text
  u(g) = max_{p∈g} s(g,p)       u(f) = max_{g∈f} u(g)
  π(f,g,p) = softmax_f u(f) · softmax_{g∈f} u(g) · softmax_{p∈g} s(g,p)
           = softmax_k( s(k) − C(k) )
  C(k) = (LSE_{p∈g} s − u(g)) + (LSE_{g∈f} u − u(f))      the leaf's label credit
  ```

  Splitting a member into copies, or adding one no better than its group's best, changes
  neither the group's mass nor any probability outside the group. The heaviest family, its
  heaviest intent and that intent's heaviest leaf hold the first maximum score. A CLEANUP
  decision (one family of single-leaf intents) has the same law under both.

[`write_law_logits`](../../cppsml/include/cppsml/policy/action_law.hpp) writes `s − C`, the
law's logits, so every consumer that takes a softmax of logits reads the law.

One spelling per law: the leaf law omits the member, so every leaf-law artifact keeps its
configuration and identity. The network, the graph and its interface are the same under
either law; checkpoints and ONNX manifests carry the law in their configuration, and every
consumer of an actor (native evaluation, raw policies, search priors, the browser, PPO)
reads the actor's scores under it. The fixed-source fit, softened targets and search
self-play label the leaf law and refuse a staged-law model.

### U verification weights and graph interface

`sml-eat-checkpoint-v5` is strict-load weights/configuration/interface verification
state, not a resumable learner. Same-stack reload preserves predictions exactly.
Loading verification weights or reconstructing for export leaves caller CPU RNG
unchanged; training initialization/resume manages its RNG separately.

`sml-eat-onnx-interface-v4` uses the nine inputs in the model interface table above
and policy/WDL outputs. Action keys stay outside the graph. Only `B>=1` and `K>=1`
are dynamic (`pool_card_tokens` has no batch axis); [features](features.md) owns input
meaning.
Native loading rejects incompatible ordered names, types, shapes, symbolic dimensions,
metadata, configuration, or WDL order. Export fixes `sml.row_layout` (`packed` or
`dense`) without changing the tensor interface. `sml export-onnx --row-layout`
defaults to `packed`. Dense export ([dense_graph.py](../../splendor_ai/eat/dense_graph.py))
supports state, `state_seat` and `candidate_pool` readouts (including `seat_multihead`,
`value_residual`, `depth_readout`, `depth_attention` and `policy_gate`, excluding legacy
`StructuralVariants` and `action_context`) and must not derive row counts from mask values.

Native inference owns one ONNX Runtime image/environment per process. Sessions may
release resources, but loading a different runtime image is rejected.
`SML_ONNX_PROVIDER=auto|cpu|cuda|cuda-fp16|tensorrt` resolves once: auto prefers advertised
CUDA, otherwise CPU; explicit unavailability or initialization failure is an error.

CUDA defaults to FP32 with TF32 disabled. `cuda-fp16` opts export into mixed precision
for either layout supported by [dense_graph.py](../../splendor_ai/eat/dense_graph.py).
Mixed graphs target native ORT, not the browser or TensorRT. Residual sums, legal-mask
reductions and the final WDL readout stay FP32; internal projections and attention
may run in FP16. The strict graph must pass its usual gates first. The derived
graph keeps FP32 I/O and must match its native/Python CUDA heads. On each export probe
it must stay below policy KL `1e-4` and scalar value RMS `1e-3` against FP32.
Its bytes distinguish the actor;
only `cuda-fp16` accepts `sml.cuda_precision=mixed-fp16`. That mode can also run an
unchanged FP32 opponent. Selecting the provider does not convert an already exported actor.

GPU sessions serialize their own calls; separate sessions may run concurrently.
Batch/chunk scheduling must preserve rows, legal widths, result order and search budget,
bound host feature memory, and count actual inference calls.

TensorRT uses strict FP32, with TF32 disabled before process initialization, whole-graph
execution, and no CUDA/CPU fallback. Shape profiles are execution settings, not limits
on legal choice count. Provider initialization is process-serialized.

Engine caches are derived execution state outside actor artifacts. Compatibility binds
graph bytes, runtime/backend binaries, driver, GPU and complete provider/profile settings,
never paths alone. Fence creation and first execution per key; publish only complete,
integrity-checked engines. Completed corruption fails before inference; incomplete entries
are not reusable. Timing records may select tactics, never substitute an engine. Prune
only unused entries.
The native [provider adapter](../../cppsml/src/inference/onnx_provider_internal.cpp) owns cache
mechanics and `SML_ONNX_CACHE_DIR`. Lock order is session ownership, per-key cache fence,
then initialization fence; release the initialization fence before allocation/inference.

### U training

CPU float32 and CUDA float32/float16-mixed/bfloat16-mixed fitting use resolved
accumulation, clipping and schedule. Fitting and checkpoint scoring use the
[packed row layout](#training-row-layout); dense input is for inference. Scoring preserves
CPU/accelerator RNG without initializing a trainer.

## Prepared rows and objective

A row has supported features, legal mask, aligned soft policy target, acting-seat
terminal WDL, and optionally a self-play root value. Preparation derives WDL from
terminal winner, never score margin, heuristic, or search value. The preparation's
`policy_target_contract` chooses the policy target:

- `sml-candidate-policy-target-v1`: the row's stored target.
- `sml-noise-cleaned-policy-target-v1`: a row with noise-attributed root visits trains on
  its [effective counts](search.md#puct) normalized (`n_raw - n_noise`, or `n_raw` under the
  clean-support fallback); every other row (no noise, resolved, CLEANUP) on its stored
  target. Only self-play rows carry these statistics, so every source must be self-play.
- `{contract:"sml-reference-softened-policy-target-v1", reference:artifact_ref, entropy_ratio}`:
  an unresolved full-search MAIN row with at least two candidates trains on its effective
  counts normalized, `C`, computed in float64 from the integer counts (with the same
  fallback, and also on a row without noise visits), mixed with the uniform law over its `K`
  candidates: `T = (1 − η) C + η / K`, `η` the smallest value in `[0, 1]` with
  `H(T) = max(H(C), entropy_ratio · H(π_ref(·|o)))` (bisection, at most 50 steps, within
  1e-6 nats), cast to float32 last. `π_ref` is the named frozen checkpoint (learner or
  weights file) evaluated on the row's own actor-view features, legal mask and candidate
  order. Resolved, CLEANUP and single-candidate rows keep their stored target. The mixture
  never reorders candidates (ties stay tied); its uniform mass is regularization, not
  search evidence. Every source must be `sml-self-play-pv-data-v9`, whose rows carry the
  resolved and full-search flags. The object, including the reference, is part of the
  cache key and the training identity; a run or cache is reopened only with the same
  located reference.
  Executable owner: [policy_targets.cpp](../../cppsml/src/training/policy_targets.cpp).

None applies move temperature, flattens to one-hot, or rewrites a source. Beyond
them, only an explicitly bound [transient target view](experiment-system.md#transient-target-views)
replaces policy targets. Eligibility and paired-cap exclusions belong to
[composition](experiment-system.md#composition-split-and-sampling).

For valid choices `M_i`, logits `z_i`, policy target `q_i`, WDL logits `w_i`,
terminal one-hot `y_i`, and optional root value `r_i`:

```text
search_wdl(r_i) = [(1-r_i)/2, 0, (1+r_i)/2]
y_i* = y_i                                      (outcome-only row)
y_i* = (1-weight)*y_i + weight*search_wdl(r_i)     (mixed self-play row)
policy_loss[i] = -sum(j in M_i, q_ij * log_softmax(z_i restricted to M_i)[j])
value_loss[i] = -sum(c, y_i*[c] * log_softmax(w_i)[c])
loss[i] = policy_loss[i] + value_loss_weight * value_loss[i]
```

`value_loss_weight` is finite and positive. `search_value_mix` is null or
`{weight: finite float in (0,1)}` and requires self-play training rows. It changes
neither policy targets nor WDL shape; terminal outcomes remain anchored. Scalar root
value cannot recover draw mass: its projection deliberately assigns zero to draws
and is a biased estimate tied to collector/search settings. Supervised rows stay
outcome-only. A window's supplied WDL distribution is the final target: do not mix in the
root value again.

Aggregate over rows, not batch means. Normalize weighted policy loss by its own weight sum;
zero policy mass contributes no policy loss and does not mask value supervision.

### Training row layout

Packed training performs entity/candidate work only on present/legal rows while
preserving authoritative order and reference routing. Packing changes no identity,
target, or update semantics. The dense-input training entry packs its rows and agrees
with the packed training entry on logits, WDL and gradients. The inference-only dense
export may reorganize FP32 products; its outputs must pass the publication gates below.
Translation must not depend on reduction order. Exact packing/index layouts are owned by
[rows.py](../../splendor_ai/eat/rows.py).

## Resolved training run

`sml-training-run-v5` binds ordered unique sources, preparation, model/configuration,
fresh or warm-start initialization, objective, and optimization. Exact closed fields
and ranges are owned by [contracts.py](../../splendor_ai/training/contracts.py).
Preparation binds feature/policy/value targets plus
[split/sampling](experiment-system.md#composition-split-and-sampling); its features are
those of the model's family. The model is an EAT configuration, whose objective is the
one above, or an [NNUE](nnue.md#fitting) configuration, which shares every part of this
lifecycle (schedule, checkpoints, resume, selection, test evaluation) and owns its
value objective; [network.py](../../splendor_ai/training/network.py) adapts each family to
the learner.
Model-config and training identities hash RFC 8785 bytes. Locators, device model,
worker counts, library/OS versions, checkpoint interval, expenditure, and selection
mode are execution evidence, not training identity.

AdamW has no AMSGrad. Window fits may alternatively select Head/Block-Split Muon (and
row-normalized NorMuon, `normuon: true`) for 2D hidden matrices alongside AdamW for 1D,
input, and output parameters, and optional continual warm-start shrink-and-perturb
(`warm_shrink` in `[0, 1)`, interpolating loaded weights toward freshly seeded initialization).
Accumulate consecutive batches, step at a final short accumulation,
and clip global L2 norm immediately before each step. Stop at the first epoch or optimizer
step bound, including a partial epoch. Microbatching stays fixed within a campaign;
equivalent full batches agree up to floating reduction order.

`sml-cosine-decay-v1` uses linear warmup followed by cosine decay to the configured minimum
ratio over the resolved optimizer-step horizon; warmup must be shorter than that horizon.
Optimizer settings/state and clipping agree across CPU/CUDA, not necessarily bitwise.
The executable schedule is owned by [optimization.py](../../splendor_ai/training/optimization.py).

Every full epoch visits retained rows once in a seeded Fisher-Yates permutation of
source/decision order; step-bound stops consume its deterministic prefix. Independent
fits need distinct sample-order seeds.

## Bootstrap

A new feature/model/configuration starts with a fresh supervised or [PPO](ppo-training.md)
run. Its checkpoint and qualified export can initialize a self-play loop. Data selection
and fit length are recipe choices; no cross-contract weight conversion is required.

## Training lifecycle and checkpoints

Prepared-cache fitting uses strict deterministic framework algorithms. Unsupported
nondeterministic operations fail; cross-hardware/library bit identity is not guaranteed.

| Operation | State semantics |
| --- | --- |
| Fresh | Framework initialization from `parameter_seed`, including the model's inert input initialization |
| Warm start | Identical feature/model/configuration; restore PV parameters/buffers; from a learner checkpoint also the trained parent's complete AdamW moments and per-parameter step counters, rejecting differing betas; a weights file (no optimizer state) starts fresh moments; seed model-computation RNG from `sample_order_seed` |
| Interrupted resume | Exact training identity; restore parameters/buffers, optimizer, enabled schedule/precision/controls, progress, next batch, and model-computation RNG |

Warm starts keep parent moment counters but begin local progress/schedule at zero.
Learning rate, decay, epsilon, other settings, sample order, RNG, selection, and progress
belong to the new run. Model-computation RNG uses fresh parameter seed or warm-start
sample-order seed; loader seeding/recreation MUST NOT advance it. Resume continues the
next logical batch without a new lineage.

### Learner checkpoint artifact

`sml-pv-learner-checkpoint-v5` contains a manifest and opaque `checkpoint.ckpt`.
[checkpoint.py](../../splendor_ai/training/checkpoint.py) owns its schema: exact training
identity/resolved run, committed progress, payload integrity and runtime evidence.
Runtime evidence is audit context, not compatibility authority; checkpoints are not
native inference inputs.

Publish only at committed optimizer boundaries with no pending accumulated gradient,
at a positive execution-supplied interval and terminal step. Failed publication leaves
the previous checkpoint usable. Retain latest for recovery and selected while it is
incumbent/parent; these are distinct run-relative roles, not manifest fields.

`checkpoint_selection=validation_loss` owns selection; without validation return terminal
latest. `external` performs no learner validation, publishes no selected role, and returns
terminal latest for caller selection. Resume preserves mode when validation is enabled;
with validation disabled modes may interchange. Selected state/loss and all enabled
resume state survive interruption. Early stopping is unsupported.

## ONNX inference model

Only manifest-backed `sml-eat-onnx-v5` actors enter operational inference. The manifest
binds feature/model/configuration, `sml-eat-onnx-interface-v4`, source checkpoint and
`model.onnx` integrity. [eat/actor.py](../../splendor_ai/eat/actor.py) owns the
reader and envelope validation; [eat/config.py](../../splendor_ai/eat/config.py)
owns canonical configuration and interface declarations without importing PyTorch.
Export ([eat/onnx_export.py](../../splendor_ai/eat/onnx_export.py)) remains separate from
these deployment contracts.

Export uses selected checkpoint state from a PV learner checkpoint or an
`sml-eat-checkpoint-v5` weights file. Reference weights by their file SHA-256; the producing
run owns training provenance.
Framework objects, alternate weights/engines, standalone graphs, and export work files
are not actors. Keep active actors available; controller records may retain superseded
identities/outcomes without retaining every payload.

Graph bytes must not depend on checkout paths. Export optimizations must reproduce
fresh-trace bytes; an unproven graph-rebinding optimization falls back to tracing with
a warning. Qualification sessions are export-local and cannot reuse a path as model
identity. Optimizations never remove dynamic-shape probes or numerical/provider gates.
CPU/CUDA use matched Python/native provider chains; native TensorRT is compared with
PyTorch rather than a second TensorRT cache.

Before publication, qualify the same saved graph against PyTorch, Python ORT, and native
execution over multiple batch/choice sizes, both phases, mixed padding/null references,
concealed reserve rows, blind reservations targeting tier summaries, and empty unknown
tiers.
Include `K=1` and `K=557` without imposing a runtime upper bound on `K`.
Require finite correctly shaped outputs and exact
padded logits. Acceptance budgets are absolute:

| Comparison | Bound |
| --- | --- |
| Valid policy logits | maximum error `1e-4` |
| Legal policy probabilities, float64 softmax and native float32 subtraction/double exp | per-element `1e-5`, row total variation `1e-4` |
| Argmax disagreement | reject if reference top-two margin exceeds `2e-4` |
| WDL probabilities | per-class `1e-5` |
| Scalar derived from backend heads vs reference | `2e-5` |
| Native scalar vs its own heads; total reference error | `1e-6`; `2.1e-5` |
| Matched Python/native heads (CPU, CUDA) | `rtol=1e-5, atol=1e-5` |

Relative logit error near zero is diagnostic, not acceptance. Parity does not promise
identical search trajectories. A provider or reduced-precision adoption decision
also requires fixed-state root-policy/visit comparisons and paired arena-strength
evidence; small logit differences alone do not establish equivalent PUCT behavior.
Evaluate speed and resources end-to-end, including engine initialization/cache costs,
without changing the model, search budget, or training objective to obtain the gain.
Probe literals are evidence, not artifact payloads.

## Evaluation evidence

Only training rows update parameters. Selection validation runs after completed epochs
and a terminal partial epoch, using row-weighted policy CE plus weighted terminal-WDL CE;
search root values never enter validation/test. Strictly lower finite loss selects;
ties keep the earlier step. Enabled validation with no finite result fails without selection.
Selection is loss-only, changes no optimizer/order/stopping state, and computes no per-source
fit diagnostics. Test runs only on explicit post-fit checkpoint/cache requests, never
in the automated loop, and affects no selection, export, or promotion decision.

Diagnostics are disposable. Offline metrics distinguish source and phase, skip absent
phase rows instead of adding zeros, and use canonical ties for top-1. Report entropy,
CE/KL, uniform `log K` reference, WDL Brier/value error, outcome prevalence, accuracy,
and agreement with the selected behavior key. TensorBoard cadence, paths, and event
plumbing are implementation-owned; events never control identity, recovery, or promotion.
Offline metrics are not playing-strength or artifact-validity proofs.
