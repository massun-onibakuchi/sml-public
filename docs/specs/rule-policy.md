---
title: Rule Policies
description: Native model-free rule policies — closed contract union, consumers, resolution, decision boundary and selection.
date: 2026-11-14
status: active
tags: [specs, rules, teacher]
---

# Rule Policies

## Contracts

A rule policy is a native, model-free law over one decision's legal choices. The union is
closed; [rule_policy.hpp](../../cppsml/include/cppsml/rule/rule_policy.hpp) defines it.

| Contract | Strategy |
| --- | --- |
| `sml-uniform-random-policy-v2` | Uniform over the legal choices |
| `teacher-engine-builder-topk-minimax-v2` | Engine-builder prior refined by a top-k minimax |
| `sml-point-rush-policy-v2` | Efficient scoring purchases |
| `sml-reserve-anchor-policy-v2` | Reserved cards as committed purchases |
| `sml-opponent-denial-policy-v2` | Own progression plus denying a declared opponent profile |

- An identifier fixes strategic semantics, not strength; a change to the distribution or
  the configuration schema requires a new identifier.
- Temperature MUST NOT restore excluded choices or multiply mass merely because one action
  has more payment variants.
- Only the uniform policy gives a blind reservation mass.

## Consumers

Rule policies follow the [module layering](experiment-system.md#architecture). Only these
seat them:

- [Arenas](experiment-system.md#arena-execution), as one player kind.
- [Sampled start states](experiment-system.md#sampled-start-states), as seat policies.
- [Supervised sources](pv-source-data.md#supervised-source): teachers only supply targets.

## Resolution

A resolved policy is closed JSON: a supported `contract` and exactly its fields, every
behavior-affecting value explicit. It is durable provenance.
[rule.py](../../splendor_ai/policies/rule.py) owns the shapes and
[rule_policy.hpp](../../cppsml/include/cppsml/rule/rule_policy.hpp) the value ranges
([ownership split](experiment-system.md#architecture)).

## Decision boundary

- **Input:** a resolved policy, game and catalog context, the actor's
  [view](../../extern/splendor-game/docs/specs/observations.md) of a MAIN or CLEANUP decision,
  and its ordered legal choices. Nothing else is read.
- **Output:** one `float32` probability per choice, in choice order: finite, non-negative,
  summing to one within `1e-6` accumulated as `float64`. The same configuration and
  context yield the same distribution within one execution environment; persisted targets
  stay authoritative across runtimes.
- **Rejection:** another seat's view, or a seat count the policy does not play. Every
  current policy plays two seats; another seat count is a new contract.

## Selection

Every rule-policy choice samples its law with the decision's `teacher-selection`
[event seed](experiment-system.md#execution-seeds); the uniform policy samples equal weights
with the same event. [PV source data](pv-source-data.md#decision-tables) owns recording
eligibility.
