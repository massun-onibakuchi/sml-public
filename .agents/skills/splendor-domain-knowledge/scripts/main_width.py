# /// script
# dependencies = ["numpy>=2"]
# ///
"""Evaluate the finite MAIN certificate using only the skill's standard catalog."""

from collections import Counter
from functools import cache
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path

import numpy as np


def box(limits):
    return product(*(range(x + 1) for x in limits))


@cache
def take_bounds(supply, hand):
    bank = [supply - x for x in hand[:5]]
    available = tuple(i for i, n in enumerate(bank) if n)

    @cache
    def afterstates(take):
        holding = list(hand)
        for i in take:
            holding[i] += 1
        states = set()
        for give in combinations_with_replacement(range(6), max(0, sum(holding) - 10)):
            after = holding.copy()
            for i in give:
                after[i] -= 1
            if min(after) >= 0:
                states.add(tuple(after))
        return states

    bounds = (0, 0, 0)
    for support in [available, *combinations(available, 2), *combinations(available, 1)]:
        if not support:
            continue
        takes = [*combinations(support, min(3, len(support))), *((i, i) for i in support if bank[i] >= 4)]
        states = set().union(*(afterstates(t) for t in takes))
        gains = Counter(tuple(max(a - h, 0) for a, h in zip(after, hand)) for after in states)
        bounds = tuple(map(max, bounds, (len(states), len(gains), max(gains.values()))))
    return bounds


def card_totals(weights, tiers):
    """Both reserve regimes, for one or many weight vectors at once."""
    rows = [np.sort(weights[..., tier], axis=-1) for tier in tiers]
    market = sum(row[..., -4:].sum(axis=-1) for row in rows)
    extras = np.sort(np.concatenate([row[..., -7:-4] for row in rows], axis=-1), axis=-1)
    return (market + extras[..., -2:].sum(axis=-1) + 15, market + extras[..., -3:].sum(axis=-1))


def census():
    path = Path(__file__).resolve().parents[1] / "references/standard-catalog.md"
    rows = [line.strip("| ").split(" | ") for line in path.read_text().splitlines()]
    cards = [(int(row[1]), tuple(map(int, row[4].strip("`").split(","))))
             for row in rows if len(row) == 5 and row[0].isdecimal()]
    tiers = [[i for i, (t, _) in enumerate(cards) if t == k] for k in (1, 2, 3)]
    assert list(map(len, tiers)) == [40, 30, 20]
    costs = [c for _, c in cards]
    cost_box = np.array(sorted({d for c in costs for d in box(c)}))
    index = {tuple(d): i for i, d in enumerate(cost_box)}
    subcosts = [[index[d] for d in box(c)] for c in costs]
    size = cost_box.sum(axis=1)
    bonuses = np.indices((8,) * 5, dtype=np.int8).reshape(5, -1).T
    purchases = bonuses.sum(axis=1)
    # Map (common bonus vector, card) to the index of its discounted cost.
    grid = np.zeros((8,) * 5, dtype=np.int16)
    grid[tuple(cost_box.T)] = np.arange(len(cost_box))
    discounted = np.maximum(0, np.array(costs, dtype=np.int8) - bonuses[:, None, :])
    cost_indices = grid[tuple(discounted.transpose(2, 0, 1))]

    @cache
    def payments(h, g):
        counts = np.zeros(len(cost_box), dtype=np.int16)
        for x in box(h):
            counts += (cost_box >= x).all(axis=1) & (size - sum(x) <= g)
        return counts

    print("seats  hands  retained  max(r=2, r=3)  take(leaves, gains, returns)")
    for seats, supply, cutoff in [(2, 4, 290), (3, 5, 329), (4, 7, 353)]:
        hands = retained = 0
        maxima = [0, 0]
        tree = (0, 0, 0)
        for h in box([supply] * 5):
            for g in range(min(5, 10 - sum(h)) + 1):
                hands += 1
                # Only take counting, not the fixed catalog, admits arbitrary color permutations.
                branch = take_bounds(supply, (*sorted(h), g))
                tree = tuple(map(max, tree, branch))
                p = payments(h, g)
                loose = np.array([p[indices].max() for indices in subcosts])
                if branch[0] + max(card_totals(loose, tiers)) < cutoff:
                    continue
                retained += 1
                for j, total in enumerate(card_totals(p[cost_indices], tiers)):
                    r = 2 + j
                    maxima[j] = max(maxima[j], int(total[purchases + r >= g].max()) + branch[0])
        print(seats, hands, retained, maxima, tree, flush=True)


if __name__ == "__main__":
    census()
