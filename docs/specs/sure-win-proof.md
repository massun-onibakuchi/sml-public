---
title: Sure-Win Proof
description: Bounded sure-win proofs from one seat's view — question, statuses, information model, soundness rules and certificates.
date: 2026-11-05
status: active
tags: [specs, search, game]
---

# Sure-win proof

## Question

Can the prover **force a win** within `H` completed turns: does some strategy that reads
only the prover's observations make the prover the sole winner against every legal choice
of every other seat, every hidden identity its view allows, and every draw?

- Probabilities, policy and value estimates never establish an answer. The
  [staged](../../extern/splendor-game/docs/specs/staged-actions.md) native transitions, `max_game_plies` included, are the only
  rule and outcome authority. Draws, cap-only endings and an exhausted horizon are not
  wins.
- `H` in `[1, 64]` counts completed turns across seats from the root's ply. A turn is
  MAIN, owed draw and same-actor CLEANUP; terminal facts of the `H`-th turn count.
  `kMaxSureWinHorizonTurns` in proof.hpp owns the limit; configuration parsers read it
  from the native module instead of restating it.
- The root is any MAIN or CLEANUP decision, the prover's or another seat's.
- [proof.hpp](../../cppsml/include/cppsml/dfpn/proof.hpp) owns the entry points: the
  prover's own win (`prove_sure_win`) and, for one of the actor's choices, whether another
  seat forces its win after it from public knowledge (`prove_losing_choice`: a proven
  loss for the actor; an exhausted budget proves nothing). The [search](search.md#endgame-proofs)
  and the [raw arena policy](experiment-system.md#game-and-policy-contracts) consume both
  with the same configuration and the same root rows.

| Status | Meaning |
| --- | --- |
| `WinProven` | A strategy wins every covered play within `H`. Reports its first choice when the prover acts. No longest-play computation is required for a root choice. |
| `NoForcedWin` | Complete bounded refutation in the view model. Not a loss and not another seat's forced win. |
| `Unknown` | Neither zero proof number was established (normally the node budget ran out). A large or saturated work estimate is not a verdict. |

## Information model

- **Support.** A node admits every tier-consistent allocation of its unknown cards to
  concealed reserves and decks, without replacement. This is a view game: after a forced
  pass it does not retain the inference that the passing seat's reserves were unaffordable.
  Every physical play from a compatible history is covered; not every path in the view
  game has to be a play from that history. `NoForcedWin` refutes only the view question.
- **Prover.** Its strategy is a function of its views. A draw it observes (public refill,
  own blind draw) branches over every unknown card of the tier; another seat's blind draw
  is one merged successor.
- **Other seats.** Their choices cover every choice legal in some compatible world: each
  concealed purchase under each possible identity with every payment, and a forced pass
  whenever some world leaves no other primary. A missing reply is unsound; an extra one
  only weakens proofs.
- **Restricted prover.** A prover lacking its own concealed identities (*public*
  knowledge, used to prove another seat's win) plays a subset of its strategies: only
  choices legal in every world it cannot tell apart. Its proofs are wins; its failures are
  `Unknown`, never refutations.

## Soundness

The search is AND/OR proof-number search: prover decisions are OR nodes, other seats'
decisions and observed draws AND nodes.

- A status is a function of the knowledge, prover, horizon, budget and restrictions: no
  state survives between queries.
- Node identity is the complete state, phase and owed draw; a hash collision never
  transfers a result. Any memo inside a query is keyed by everything its value reads
  (the transposition table by node identity, purchase releases by a holding's tokens and
  bonuses), so reuse never changes a status, node count or choice. The one exception is
  the skip memo of failed secured-plan searches, tagged by hash: a collision can only
  leave a node open, never transfer a proof or refutation.
- The transposition table doubles in capacity when inserting a new node would exceed 50%
  occupancy. It retains all stored search progress and certificate witnesses until the horizon level ends.
- A single checked counterexample refutes an AND node. Partial coverage cannot prove an
  AND node or refute an OR node. All generated nodes count against the query budget.
- A proof supplies one observation-based winning strategy. A refutation must defeat **each**
  prover strategy on **some** covered play; the counterexample may depend on the strategy.
  A bound exhibiting one counterstrategy against all prover strategies is sufficient.

Mathematical bounds and their proofs are maintained in the `splendor-domain-knowledge`
skill. Applying them must preserve this spec's view support, prover restrictions,
within-turn phase and native cap/terminal semantics; a result in a relaxed information
model must not be promoted to a stronger conclusion.

### Purchase releases

The solver uses the combined purchase bound, with resource supply from the player count
and the bound's own-turn clock. Native state validity is governed by
[staged actions](../../extern/splendor-game/docs/specs/staged-actions.md).
[proof_test.cpp](../../cppsml/tests/proof_test.cpp) checks the release against native
turns and an exact relaxed game for each gem supply.

### Secured plans

A node where the prover is not mid-turn -- its own MAIN, or any phase of another seat --
is proven without expansion when the skill's secure-plan theorem holds for some plan of
the prover's own turns, and refuted when its denial corollary holds for another seat not
mid-turn. The search over plans is a bounded depth-first enumeration; a missed plan only
leaves the node open.

- A root decided this way chooses the plan's first step. The certificate stores its exact
  origin and plan, without enumerating its future observations.
- `BoundTerms::secure_plan` exists for ablation; the `h_res` audit settings exclude it,
  so audits stay comparable across solver versions.

### Blocking reservations

A node the prestige envelope leaves open is refuted when the skill's denial-by-reservation
theorem holds. Like the envelope it refutes against one strategy of the other seats and the
draws, so it applies at every phase and to a restricted prover. `BoundTerms::blocking`
exists for ablation; the `h_res` audit settings exclude it.

### Horizon deepening

A query first solves, in increasing order, the least horizon of each shorter ending window,
and stops at the first proof or when the shared node budget runs out; its own horizon
answers last. A proof is reported with the certificate of the level that found it, a
refutation only from the query's own horizon; node counts sum over levels. A post-choice
query counts any turn the choice already completed against **every** level. If the last
budgeted node refutes only a shorter level, the query returns `Unknown`.
`ProofQuery::deepening` exists for ablation.

### Last round

- Either seat's choices may share a representative when the take-safe last-round
  relevance theorem establishes their equivalence.
- If only the closing primary remains, the closer may choose a different action for each
  observed refill. A winning witness must attain its terminal score (prestige, then fewer
  purchases) through a legal action and compatible noble choice, not merely an upper bound.

## Certificates

Within its proven horizon, a `WinProven` certificate may answer a detached decision with:

- an explicit action for the exact observation;
- a secured-plan action if following the plan from its origin can reach that observation; or
- a round-closing action independently verified to force an immediate sole win from the
  current observation, including any required cleanup.

Otherwise, start a fresh root search.

Two oracles share no outcome bounds or transposition table with the solver: exhaustive
AND/OR evaluation for decided statuses, and complete-world execution of the strategy
for a win. The latter covers every compatible world, legal engine reply and actual deck
outcome, checks legality and sole victory by the certificate horizon, and reports the
exact longest duration **only on a complete valid check**.

## Seat counts

Prover, actor and observer stay distinct seat arguments; bounds compare the prover with
every other seat, and purchase releases take $S$ from the seat count. Proofs run on
cppsml's two-seat games; a win is the prover's sole win (`sole_winner`) of the engine's
seat-set result.
