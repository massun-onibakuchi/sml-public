# Proofs of game-state properties

Proofs for the [game-state properties](state-properties.md).

## Necessary turn bound

Each turn counted in $T$ has exactly one primary action, and every primary already taken
belongs to a counted turn. Purchased cards increase only by a
purchase, one per turn, so purchases number at least $P$. Reserved cards increase only
by a reservation, one card per turn, and gold is gained only by a reservation, at most
one per turn; reservations therefore number at least $\max(R,G)$. Colored tokens are
gained only by taking tokens, at most three per turn, while purchases and returns only
remove them, so takes number at least $\lceil C/3\rceil$. The three action kinds are
disjoint, which gives the bound. It says nothing about whether the cards, bank and
opponent can supply such a history. $\square$

## Rule-preserving relabelings

No rule reads the position of a face-up card within its tier, of a reserved card within
its owner's reserve, or of a visible noble, so permuting them maps legal actions and
outcomes one-to-one. Renaming players together with starting role, turn order and
ownership does the same. Renaming colors permutes costs, bonuses, noble requirements and
token counts consistently, but the catalog is fixed: the image of a legal game is a game
over the relabeled catalog, which is the same game only when the relabeling preserves the
catalog. $\square$
