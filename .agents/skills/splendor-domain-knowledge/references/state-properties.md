# Splendor game-state properties

These properties assume the [base-game rules](splendor-official-rules.md)
and [catalog](standard-catalog.md). The turn bound refers to completed
turns for one player from the standard empty setup.

## Necessary turn bound

Let T be completed turns, counting the current turn once its primary action is done,
P purchased cards, R currently reserved cards, G currently held gold, and C currently
held colored tokens. Every reachable state must satisfy

$$
T\ge P+\max(R,G)+\lceil C/3\rceil.
$$

This is a necessary condition only; satisfying it does not establish that a
legal history reaches the state.
[Proof](state-property-proofs.md#necessary-turn-bound).

## Rule-preserving relabelings

Reordering face-up cards within a tier, reserved cards within an owner, or
visible nobles has no rule effect when card identities, ownership and visibility
are unchanged. Consistently renaming players is also rule-preserving when
starting role, turn order and ownership move with the player identity.

Color relabeling is not generally a whole-game equivalence: it is valid only
when the fixed catalog is preserved by that relabeling. See
[Color Symmetries](splendor-catalog-metrics.md#color-symmetries).
[Proof](state-property-proofs.md#rule-preserving-relabelings).
