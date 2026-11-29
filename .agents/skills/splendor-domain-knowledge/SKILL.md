---
name: splendor-domain-knowledge
description: Use for Splendor rules, card data, position analysis, draw uncertainty, and provable bounds.
---

# Splendor domain knowledge

Read only the reference a question needs, and its proof to audit or adapt a result.
Each result states its rules and information assumptions. Cite Markdown within this
skill or published sources so the game knowledge travels without the implementation.

| Topic | Results | Proofs |
| --- | --- | --- |
| Rules: setup, actions, hidden information, ending, ties | [official rules](references/splendor-official-rules.md) | |
| Card and noble data | [standard catalog](references/standard-catalog.md), [catalog metrics](references/splendor-catalog-metrics.md) | |
| Reachability bounds, rule-preserving relabelings | [state properties](references/state-properties.md) | [proofs](references/state-property-proofs.md) |
| Refill and blind-draw variance, move comparisons, hidden-reserve posterior bounds | [tier draws](references/tier-draws.md) | [proofs](references/tier-draw-proofs.md) |
| Earliest purchase turns (`h_res`, `h_cap`, `h_n`, holding caps), joint purchase budgets | [purchase-turn bounds](references/purchase-turn-bounds.md) | [proofs](references/purchase-turn-proofs.md) |
| Sure wins: objective, ending windows and deadlines, score envelopes, worst-case draws, opponent races, final-turn scores | [sure-win theorems](references/sure-win-theorems.md) | [proofs](references/sure-win-proofs.md) |
| Multi-turn sure wins and refutations from undisturbable own-turn plans; draw outcomes interchangeable within a horizon | [secure plans](references/secure-plans.md) | [proofs](references/secure-plan-proofs.md) |
| Refutations by blocking reservations; choices a last round cannot tell apart | [denial and relevance](references/denial-and-relevance.md) | [proofs](references/denial-and-relevance-proofs.md) |
| Maximum legal choices at MAIN and CLEANUP, by player count | [staged action counts](references/candidate-count-bounds.md) | [proofs and witnesses](references/candidate-count-proofs.md) |
| Strategic tendencies, not bounds | [gameplay heuristics](references/gameplay-heuristics.md) | |
