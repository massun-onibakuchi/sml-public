---
title: Specs
description: Canonical index for durable Splendor ML contracts.
date: 2026-10-23
status: active
tags:
  - specs
---

# Specs

`MUST` and `MUST NOT` state requirements. `SHOULD` states a recommendation whose
tradeoff must be understood before deviation.

## Contract map

The game engine and the practical-play host are the `splendor-game` repository
(`extern/splendor-game`); its specs own the rows marked *engine*.

| Area | Owner |
| --- | --- |
| *Engine:* library boundary, game execution, choice surfaces, clocks and match adjudication | [Game engine](../../extern/splendor-game/docs/specs/game-engine.md) |
| *Engine:* rules, turn phases, primary effects, chance, staged keys/order and action tree | [Staged actions](../../extern/splendor-game/docs/specs/staged-actions.md) |
| *Engine:* seat knowledge and noninterference | [Observations](../../extern/splendor-game/docs/specs/observations.md) |
| *Engine:* seat-agnostic native match host, agent schedule, log, archive and server | [Practical play](../../extern/splendor-game/docs/specs/play.md) |
| Native/Python boundaries, artifacts, starts, splits, seeds, stage reference | [Experiment system](experiment-system.md) |
| Episode storage, target provenance and publication | [PV source data](pv-source-data.md) |
| Rule policies: contracts, consumers, decision boundary and selection | [Rule policies](rule-policy.md) |
| Semantic model inputs and invariances | [Features](features.md) |
| Network, policy law, fitting objective, checkpoints and qualified inference | [Model and training](model-training.md) |
| NNUE-form actor: sparse state and choice rows, integer value and policy, actor evaluator, actor artifact and fits | [NNUE-form actor](nnue.md) |
| Information-set search, allocation, targets and reuse | [Search](search.md) |
| Bounded sure-win proofs: question, statuses, information model, soundness, certificates | [Sure-win proof](sure-win-proof.md) |
| Replay, challenger lineage, promotion and recovery | [Self-play loop](self-play-loop.md) |
| EAT generations: chunked self-play, evidence stores, fit-time targets, window fits, metrics, strength cells | [EAT generations](eat-generations.md) |
| Search-free rollouts, PPO labels, updates and commits | [PPO training](ppo-training.md) |
| LAPIS board: actors in any seats, agent search, time allocation and evaluation display | [Board play](versus.md) |
| On-device browser execution | [Browser play](web.md) |

## Maintenance

Read the owner for the subsystem being changed and follow its boundary links.
Specs define the intended system end-state, not an implementation inventory or task history.
Each concept has one owner; other specs link to it.

Keep behavior, invariants, boundary semantics and decision-relevant rationale. Exact
schemas, layouts and configuration fields may be referenced at their executable owner;
do not copy them across documents. Implementation recipes, tuning results and migration
narration do not belong here. A refactor alone does not change a contract.
