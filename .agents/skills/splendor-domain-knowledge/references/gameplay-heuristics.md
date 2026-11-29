# Gameplay heuristics

This reference distills play experience into practical Splendor knowledge for
reading positions, choosing plans, and designing search. Apply each heuristic in
the context of the current position; numerical estimates are rough guides.

- A typical decision offers around 40 candidate actions as a rule of thumb.
- White-red-black and blue-green are useful bonus synergies suggested by card costs
  and noble requirements. Their playing-strength value depends on the position.

## Search-relevant heuristics

- With two eligible nobles, the one left by the one-per-turn limit needs no further
  bonus investment. If another actor turn remains, the opponent's intervening turn is
  the interception window. Immediate opponent purchases, including reserved cards, may
  therefore distinguish collection order better than total bonus distance.
- Exchanging a colored token for gold preserves the actor's immediate affordability
  at fixed bonuses, but is not whole-game dominance: the returned color can move the
  bank from `0 -> 1` (opponent access) or `3 -> 4` (double take). Returning gold instead
  can enable gold-on-reserve. Token valuation may need these supply thresholds, not
  just the flexibility of the retained hand.

## Blind-reserve strategy

- **Seek a comeback (primary use).** Blind reserve is mainly used to seek a comeback
  from a losing position. When far behind with no realistic comeback through
  foreseeable play, it can be a gamble on a Tier 3 or Tier 2 card. The desired draw
  is a high-prestige card heavily discounted by the player's existing bonuses, making
  it affordable quickly and cheaply.
- **Gain gold without a market refill.** Blind reserve can improve the player's
  resources without introducing new face-up options for the opponent. This can also
  protect a lead: a player with an already secured winning route may need only gold,
  while a market refill could give the opponent a comeback opportunity.
  Tier choice is secondary to gold acquisition, but absent a position-specific
  reason to choose another tier, Tier 1 tends to be preferable. Its generally low
  purchase costs make it easier to buy the reserved card later, gaining a permanent
  bonus that can help qualify for a noble while freeing a reserve slot.
- **Reservation does not imply purchase intent.** A blind-reserved card need not be
  part of the player's purchase plan. If the draw has no practical value, it is
  likely to leave the player's plan unchanged from before the draw.

These are strategic tendencies, not action filters. The gold-acquisition use requires
gold in the supply; any blind reserve requires room in the three-card reserve hand
and a nonempty chosen deck.

## Typical play patterns

- Human data are scarce.
- A typical 2-player human game lasts about 24-30 rounds. One round means all N
  players each complete one turn (48-60 individual player turns in a 2-player game).
- Reading ahead becomes increasingly crucial in the endgame.
- Blind reserve is uncommon in typical play but is a legal base-game action.
- Taking three different-color tokens is the most frequent action in typical human play.
- Reserving a face-up or blind card is the least frequent action in typical human play.
- In human play, players may be incentivized to reserve a card near the endgame to prevent an opponent from interfering.
- In human play, players keep track of what your opponent has reserved to predict their next move.
- A normal 2P winner usually needs 12-14 bought cards to reach 15 prestige.

```text
Tier 1: 5–8 cards
Tier 2: 4–6 cards
Tier 3: 1 card usually, at most 2.
Nobles: 0–1 normally, 2 only when highly aligned
Total: 12–14 cards
```

Estimation method:

Catalog averages:
```text
E[p1] = (5*1) / 40 = 0.125
E[p2] = (10*1 + 15*2 + 5*3) / 30 = 1.83
E[p3] = (5*3 + 10*4 + 5*5) / 20 = 4.00
```

Prestige budget:

```text
15 ~= 0.125*n1 + 1.83*n2 + p3*n3 + 3*nN
n2 ~= (15 - 0.125*n1 - p3*n3 - 3*nN) / 1.83
```

Heuristically assuming Tier 3 purchases are capped at 2 and usually 1,
with `n1=6-8`, `n3=1`, `p3=4-5`, `nN=0`, we get `n2 ~= 5`.
