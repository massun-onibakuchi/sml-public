# Proofs of the staged action-count bounds

The [theorems and choice identities](candidate-count-bounds.md) use the
[standard catalog](standard-catalog.md). Vectors below are in white, blue, green, red,
black order (`WBGRK`), with gold last when present. Write $|x|$ for a vector's token sum.

## MAIN: finite upper certificate

Fix an actor's colored hand $h$, gold $g$, and supply $s=4,5,7$ per color for two,
three and four players respectively. Let $T$ bound the distinct take deltas for this hand.
To compute it, let $A=\{i:h_i<s\}$. Check the bank supports $S=A$ and every one- or
two-color subset of $A$, putting $s-h_i$ gems in each supported pile. This covers
every bank: with at least three available colors every legal triple remains legal in
$A$; with fewer colors the take must use *all* available colors, so check that support
itself. Maximizing the pile sizes on a fixed support can only add same-color doubles.

For each support separately, form every legal raw take $t$. From the resulting hand
enumerate every submultiset $u$ of exactly $\max(0,|h|+g+|t|-10)$ tokens, gold included.
Insert $t-u$ in a set. $T$ is the largest set size across supports, **not** the size of
their union. Grouping each set by the positive part of $t-u$ also gives the two gain
and return bounds in the theorem table.

For a card with cost $c$ and the actor's bonus vector $b$, let $d=(c-b)_+$ be its
remaining cost. Its number of payments is

$$
P(d)=\#\{x\in\mathbb Z^5:0\le x\le\min(h,d),\quad |d|-|x|\le g\}.
$$

Indeed $x$ specifies the colored payment; the gold payment is uniquely $|d|-|x|$.
For any list of 90 card weights $w$, let $F_r(w)$ sum the four largest per tier and
the $r$ largest of the **remaining** cards across tiers. This maximizes the purchase
count over markets and $r$ reserves: exchanging a better card into its tier's market
either improves the sum or frees the swapped card for a reserve. Missing market slots
or previously bought cards cannot increase it.

It suffices to check $r=2$ (allow all 15 reservation targets) and $r=3$ (no reservation
targets). Fewer than two reserved cards only reduce the first bound. A useful
reachability constraint is $g\le r+|b|$: each held gold required a reservation; its
card is either still reserved or has been purchased. Clip bonuses at seven per color:
no cost is higher, and clipping cannot invalidate this inequality since $g\le5$.

Enumerate $h\in\{0,\ldots,s\}^5$, $0\le g\le5$, $|h|+g\le10$. First give each card
its own favorable discount: $v_c=\max_{0\le d\le c} P(d)$. Discard the hand only if
$T+\max(15+F_2(v),F_3(v))$ is below the witness width $L$. For every retained hand
try each **common** $b\in\{0,\ldots,7\}^5$, with weights $w_c=P((c-b)_+)$ per card ID.
Record $T+15+F_2(w)$ and $T+F_3(w)$ when their respective gold constraints hold.
This overestimates reachable counts; the witness closes the gap. A forced pass has
width one and does not add to the sum.

Finite certificate (reproduce from the skill directory with `uv run --script scripts/main_width.py`):

| Players | Hands | Cutoff $L$ | Hands retained | Largest recorded, $r=2$ | Largest recorded, $r=3$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 5,498 | 290 | 448 | 287 | 290 |
| 3 | 6,748 | 329 | 262 | 326 | 329 |
| 4 | 7,658 | 353 | 228 | 350 | 353 |

## MAIN: matching six-round deal

Seat 0 starts. Its final hand is `(2,2,1,1,1,3)`, with no bonuses and reserve cards
`16,24,32`. End with market rows `1,33,0,8 / 40,59,60,44 / 70,71,72,73`. To deal the
initial market, replace the first slot of tier 1 by `17`, the second by `26` if seat 2
plays, and the third by `34` if seat 3 plays. Stack tier 1 with `16,24,32` followed by
the displaced cards in slot order. Other draws and nobles are immaterial.

Each row lists a seat's successive turns; play only the seated rows in round-robin order.
Letters are raw takes (`/` gives tokens returned); purchases here spend no gold.

| Seat | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | blind tier 1 | blind tier 1 | blind tier 1 | WBG | WBR | GRK/GR |
| 1 | WBG | GRK | buy 17 | blind tier 3 | blind tier 3 | blind tier 3 |
| 2 | BRK | BRK | buy 26 | blind tier 3 | blind tier 3 | blind tier 3 |
| 3 | WGK | WGK | buy 34 | blind tier 3 | blind tier 3 | blind tier 3 |

At seat 0's next MAIN the payment counts in market order are `19,19,15,15 / 4,4,4,1 /
0,0,0,0`; the reserves add `15,15,15`. That is **126** purchases, no reservations.
The actual banks admit respectively **164, 203, 227** distinct take deltas. Adding
these to 126 meets all three upper bounds.

## CLEANUP: why the number of visible nobles is not the multiplier

Only a reservation can still owe a return. It owes at most one token, hence at most
six returns, and cannot make a new noble eligible. Let $k$ be the number of eligible
nobles carried into MAIN. The reserve then has at most $6\max(1,k)$ cleanups; any
non-reservation has at most the initial number of nobles (3, 4 or 5).

If $k>0$, at least one noble has already been claimed: the actor had these bonuses
at the end of their previous turn. If all but one of the initial nobles are carried,
therefore, the actor must have made **all** of them eligible at the first claim.
In the catalog, raising one color from two bonuses to three can newly qualify at most
three nobles; raising it from three to four can newly qualify at most two. No other
increment qualifies any. Thus three initial nobles can leave two pending, but four
cannot leave three, nor five leave four. The respective upper bounds on $k$ are
**2, 2, 3**, giving **12, 12, 18**.

### Matching deal for all seat counts

Use nobles `1,7,8` for two players; add `3` for three players; use `0,1,2,7,8` for
four. Start tier 1 with `8,12,4,39`; its first blind draw is `0`. Refill seat 0's
purchases from the slot initially holding `8` with the next card in its purchase
sequence below. All unspecified draws can use unused cards of their tier.

| Round | Seat 0 | Each other seat |
| ---: | --- | --- |
| 1 | blind tier 1 (card 0) | WBG |
| 2 | blind tier 3 | WRK |
| 3 | WBG | BRK |
| 4 | buy reserved 0 with WBG and one gold | GRK/RK |
| 5 | WGR | null take, except the last seat: blind tier 3 and return R |

Continue with seat 0's moves below (`b` = buy, paying no gold). The other seats make
null takes, except that starting on the round of `b34` the **last seat** plays, in
order, `buy 12`, `buy 4` (both without gold), `blind tier 3`, `blind tier 3`, then any
legal take. A null take means taking and returning the same tokens at a full hand.

```text
b8  WGR  b16  BGR  b24  b32  b1  BRK  b9  b17  b25  b33  b2  b10  b34  WGR  GRK  b18  b26
```

Seat 0 now holds `(2,1,2,2,2,1)` with three bonuses of each color. At two or three
seats `b26` qualified three nobles; claim one. At four seats `b18` qualified `0,2`;
claim `0`. Then `b26` qualified `1,7,8` alongside `2`; claim one. No one has reached
15 prestige. On the next turn, blind-reserve tier 3: bank gold is available, all six
token types can be returned, and the two (or three) remaining eligible nobles can be
chosen independently of the return. This attains the stated CLEANUP widths.
