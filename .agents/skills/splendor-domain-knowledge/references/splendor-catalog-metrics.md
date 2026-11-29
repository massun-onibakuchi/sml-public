# Splendor Catalog Static Metrics

This reference records compact static metrics derived from the
[standard Splendor catalog](standard-catalog.md):
90 development cards and 10 nobles, using that catalog's IDs. Recompute affected metrics
for a different catalog. Strategic interpretation stays in
[gameplay heuristics](gameplay-heuristics.md).

## Global Balance

| Metric | Value |
| --- | ---: |
| Development cards | 90 |
| Cards per bonus color | 18 |
| Total required cost per cost color | 117 |
| Total required cost per bonus-color family | 117 |
| Total catalog cost | 585 |
| Noble tiles | 10 |
| Noble prestige per tile | 3 |
| Noble-required bonuses per color | 17 |
| Noble tiles using each color | 5 |

## Cards

| Tier | Cards | Per bonus color | Cost per color | Total cost |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 40 | 8 | 33 | 165 |
| 2 | 30 | 6 | 41 | 205 |
| 3 | 20 | 4 | 43 | 215 |
| Total | 90 | 18 | 117 | 585 |

| Prestige | Tier 1 | Tier 2 | Tier 3 | Total |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 35 | 0 | 0 | 35 |
| 1 | 5 | 10 | 0 | 15 |
| 2 | 0 | 15 | 0 | 15 |
| 3 | 0 | 5 | 5 | 10 |
| 4 | 0 | 0 | 10 | 10 |
| 5 | 0 | 0 | 5 | 5 |

Each normalized development-card cost shape appears exactly five times.

| Tier | Shapes |
| ---: | --- |
| 1 | `3`, `2+1`, `4`, `2+2`, `1+1+1+1`, `2+2+1`, `3+1+1`, `2+1+1+1` |
| 2 | `5`, `6`, `3+2+2`, `4+2+1`, `5+3`, `3+3+2` |
| 3 | `7`, `7+3`, `6+3+3`, `5+3+3+3` |

Tier averages:

| Tier | Avg total cost | Avg max single | Avg required colors | Avg dominance | Avg prestige/total |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.125 | 2.375 | 2.500 | 0.602 | 0.031 |
| 2 | 6.833 | 4.333 | 2.167 | 0.667 | 0.284 |
| 3 | 10.750 | 6.250 | 2.500 | 0.639 | 0.405 |

## Bonus-To-Cost Matrix

Rows are card bonus colors. Columns are required cost colors.

| Bonus color | Red | Green | Blue | White | Black | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Black | 35 | 32 | 15 | 20 | 15 | 117 |
| Blue | 17 | 17 | 25 | 34 | 24 | 117 |
| Green | 15 | 23 | 42 | 22 | 15 | 117 |
| Red | 19 | 29 | 19 | 24 | 26 | 117 |
| White | 31 | 16 | 16 | 17 | 37 | 117 |

Positive same-bonus requirement rates:

| Tier | Cards | Positive same-bonus cards | Rate |
| ---: | ---: | ---: | ---: |
| 1 | 40 | 6 | 15.0% |
| 2 | 30 | 16 | 53.3% |
| 3 | 20 | 10 | 50.0% |

## Nobles

There are `C(10, 3) = 120` possible visible 2-player noble boards.

| Shape | Count | Total required | Required colors | Prestige/total |
| --- | ---: | ---: | ---: | ---: |
| `3+3+3` | 5 | 9 | 3 | 0.333 |
| `4+4` | 5 | 8 | 2 | 0.375 |

Noble pair graph:

| Pair | Cooccurring nobles | Pair requirement sum | Noble ids |
| --- | ---: | ---: | --- |
| `black+red` | 3 | 20 | `2,5,8` |
| `black+white` | 3 | 20 | `0,2,6` |
| `blue+green` | 3 | 20 | `1,4,7` |
| `blue+white` | 3 | 20 | `0,7,9` |
| `green+red` | 3 | 20 | `1,3,8` |
| `black+blue` | 1 | 6 | `0` |
| `black+green` | 1 | 6 | `8` |
| `blue+red` | 1 | 6 | `1` |
| `green+white` | 1 | 6 | `7` |
| `red+white` | 1 | 6 | `2` |

## Tier 1 / Tier 2 bonus clusters

The initial low-tier market contains 4 tier 1 cards and 4 tier 2 cards.

Let:

```text
L_c = number of visible tier 1 / tier 2 cards whose bonus color is c
```

The maximum visible low-tier bonus cluster follows this distribution:

| max L_c | Probability |
|---:|---:|
| 2 cards | 18.9% |
| 3 cards | 58.0% |
| 4 cards | 19.8% |
| 5+ cards | 3.38% |
| 6+ cards | 0.283% |

## Color Symmetries

In this section, `W,B,G,R,K` means white, blue, green, red, black. A numerical
family is `(tier, prestige, sorted five-color cost)`. The shapes listed under
[Cards](#cards) form **18 families**, each containing one card of every bonus
color. Distinguishing the cost in the card's own bonus color from the sorted
other four costs gives **23 rooted single-card shapes**.

A color permutation moves both bonus and cost colors, leaving tier, prestige
and gold fixed. A family's symmetry group preserves its complete set of cards.
`C_n` is a cyclic group of order n, `S_5` all 120 color permutations, and `1` the
identity group. The standard cycle is `r = (W B G R K)`.

Exactly **12 families / 60 cards** are closed under r: five tier-I families,
three tier-II families and all four tier-III families. Their full groups are
C_5, except tier-I `1+1+1+1` and tier-II `6`, whose groups are S_5.
The six families not closed under r are:

| Tier | Shape | Self costs W,B,G,R,K | Full family group | Five-cycle |
| --- | --- | --- | --- | --- |
| I | 2+2 | 0,0,0,2,0 | 1 | none |
| I | 3 | 0,0,0,0,0 | C_5 | (W B K G R) |
| I | 3+1+1 | 3,1,1,1,1 | C_2 | none |
| II | 3+2+2 | 0,2,0,2,0 | 1 | none |
| II | 5 | 0,5,5,0,0 | C_6 | none |
| II | 5+3 | 0,3,3,0,0 | 1 | none |

Self cost means the requirement in the card's own bonus color. Among the
r-closed families it is constant across bonus colors: 2 for tier-II `3+3+2`,
6 for tier-II `6`, 3 for tier-III `6+3+3` and `7+3`, and 0 otherwise.
The tier-I `3+1+1` group's nonidentity element is `(B K)(G R)`.
The tier-II `5` group is generated by `(W R K)` and `(B G)`;
it is `C_3 x C_2`, isomorphic to C_6.

The complete card set has **no nonidentity color symmetry**. The groups of
tiers I, II and III separately are `1`, `1` and the standard C_5.

A partial image match means a transformed card exists in the same catalog;
it does not require closure under repeated transformation. Market probabilities
below assume independent uniform initial shuffles within each tier, without
replacement, and concern only the twelve face-up cards.

| Rotation | Tier I matches | Tier II matches | Tier III matches | Total | Probability all initial market cards have images |
| --- | ---: | ---: | ---: | ---: | ---: |
| r or r^4 | 25 | 19 | 20 | 64 | 1.9577% |
| r^2 or r^3 | 31 | 15 | 20 | 66 | 1.7149% |

Across all 119 nonidentity color permutations, the maximum overlap is **66/90**,
achieved only by r^2 and r^3. The table's probabilities are not probabilities
of a valid whole-game color transformation.

## Noble Symmetry Classes

Relative to r, the `4+4` nobles occupy the five adjacent color pairs and the
`3+3+3` nobles the five consecutive three-color sets. The full noble-set group
is **D_5 of order 10**, comprising rotations and reflections of this cycle.
The unordered two-player noble boards form the following orbits:

| Noble symmetry group | Board orbits | Orbit-size distribution |
| --- | ---: | --- |
| C_5 | 24 | 24 of size 5 |
| D_5 | 16 | 8 of size 5; 8 of size 10 |

These are noble-only equivalences, not full-game equivalences.

## Componentwise Card-Cost Relations

There are seven distinct ordered card pairs with the same bonus, no fewer
prestige points in the first card, and no greater printed cost in any color:
the five tier-I `1+1+1+1 -> 2+1+1+1` pairs, and the white- and red-bonus tier-II
`5 -> 5+3` pairs. Both members of each pair have equal prestige. This is a
printed-card relation, not an ordering of game outcomes.
