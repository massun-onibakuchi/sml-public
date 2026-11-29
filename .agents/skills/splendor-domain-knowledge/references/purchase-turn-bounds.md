# Purchase-turn lower bounds

Use these formulas to rule out buying a card too soon, not to predict a purchase or
prove a winning strategy. They assume the [base-game rules](splendor-official-rules.md),
including legal starting resources. Derivations are in
[purchase-turn proofs](purchase-turn-proofs.md); score and sure-win applications are in
[sure-win theorems](sure-win-theorems.md).

## Notation and turn clock

Fix one player and a target card. For each of the five gem colors, let $c_i$ be its
printed cost, $b_i$ the player's permanent bonuses, $t_i$ their colored tokens, and $g$
their gold. Write $(x)_+=\max(x,0)$ and

$$
n_i=(c_i-b_i)_+,\quad r_i=(n_i-t_i)_+,\quad R=\sum_i r_i,\quad
Q=\sum_i n_i,\quad p_0=(Q-10)_+.
$$

Sort the deficits as $r_{(1)}\ge r_{(2)}\ge\cdots$ and define

$$
\Phi_1=R-g,\qquad \Phi_2=r_{(1)}+r_{(2)}-g,\qquad
\Phi_3=R+r_{(1)}-2g.
$$

Resource affordability is exactly $R\le g$. Availability is a separate condition:
the card must also be face-up or in the player's own reserve to be purchased.

A **preparation turn** is one of this player's turns completed before the target's
purchase turn. Count the current turn first only if this player is the actor and its
primary action is still available; otherwise count from its next turn. A **mid-turn**
state here is after the primary action's resource effects have occurred. Remaining
draws, returns, and noble selection provide no new resources or purchase opportunity.
Only the acting player may temporarily hold more than ten tokens; all players finish
with at most ten, including gold. The bounds remain valid mid-turn, but the affordability
equivalence below is a turn-start statement.

## The three preparation bounds

### Relaxed resources: h_res

$$
h_{\rm res}=\max\left\{0,
\left\lceil\frac{\Phi_1}{3}\right\rceil,
\left\lceil\frac{\Phi_2}{2}\right\rceil,
\left\lceil\frac{\Phi_3}{4}\right\rceil\right\}.
$$

Every purchase follows at least $h_{\rm res}$ preparation turns, even if those turns
buy other cards or gain gold by reservation. This ignores bank shortages and the
holding limit. [Proof](purchase-turn-proofs.md#relaxed-resource-potentials).

### Ten-token holding limit: h_cap

$$
h_{\rm cap}=\max\left\{p_0,
\left\lceil\frac{\Phi_1+2p_0}{3}\right\rceil,
\left\lceil\frac{\Phi_2+p_0}{2}\right\rceil,
\left\lceil\frac{\Phi_3+2p_0}{4}\right\rceil\right\}.
$$

At least $p_0$ preparation turns must themselves be purchases: only their bonuses can
reduce the target's payment to ten tokens. Purchases improve the resource potentials
less than token takes, yielding $h_{\rm cap}\ge h_{\rm res}$.
[Proof](purchase-turn-proofs.md#holding-limit).

### Finite gem supply: h_n

For $n=2,3,4$ players the per-color supply is respectively $S=4,5,7$. Define the
optimistic consecutive-pair credit

$$
d_S(t)=\begin{cases}
\left\lfloor\dfrac{S-4-t}{2}\right\rfloor+1,&t\le S-4,\\
0,&t>S-4.
\end{cases}
\qquad
h_n=\max_i\bigl(r_i-g-d_S(t_i)\bigr)_+.
$$

The credit counts how many consecutive same-color pairs could be taken from a hand
holding $t$ tokens of that color if no other player held any. Each pair requires at
least four tokens in the bank. This is not a lifetime limit on pairs: payments and
returns can replenish the bank. The potential proof covers such replenishment.

| Held tokens $t$ | 0 | 1 | 2 | 3 | $\ge4$ |
| --- | --- | --- | --- | --- | --- |
| $d_4(t)$: two players | 1 | 0 | 0 | 0 | 0 |
| $d_5(t)$: three players | 1 | 1 | 0 | 0 | 0 |
| $d_7(t)$: four players | 2 | 2 | 1 | 1 | 0 |

Thus $h_2=\max_i(r_i-g-\mathbf1[t_i=0])_+$ and
$h_3=\max_i(r_i-g-\mathbf1[t_i\le1])_+$; $h_4$ uses the last row.
Every purchase follows at least $h_n$ preparation turns.
[Proof](purchase-turn-proofs.md#gem-supply).

## Combined purchase theorem

In every legal continuation the target cannot be bought before own turn

$$
L_{\rm buy}=1+\max(h_{\rm cap},h_n).
$$

At the start of a primary action, $L_{\rm buy}=1$ **if and only if** the card is
resource-affordable. No theorem here guarantees that the card will be available or
that a legal plan attains the bound. Other players' resource competition, the need to
reserve, and competition among several target cards can only delay real purchases.
[Proof and mid-turn qualification](purchase-turn-proofs.md#combination-and-mid-turn-states).

Without the holding-limit premise, $1+\max(h_{\rm res},h_n)$ still lower-bounds the
purchase turn under the other stated resource rules; the $h_{\rm cap}$ strengthening
requires the ten-token limit at every primary action.

Own turns to buy from no bonuses or tokens, including the purchase itself:

| Cost | $h_{\rm res}$ | $h_{\rm cap}$ | $h_2$ | $h_3$ | $h_4$ | $L_{\rm buy}$: 2p / 3p / 4p |
| --- | --- | --- | --- | --- | --- | --- |
| $(3,3,0,0,0)$ | 3 | 3 | 2 | 2 | 1 | 4 / 4 / 4 |
| $(4,2,2,1,0)$ | 4 | 4 | 3 | 3 | 2 | 5 / 5 / 5 |
| $(7,0,0,0,0)$ | 4 | 4 | 6 | 6 | 5 | 7 / 7 / 6 |
| $(7,3,0,0,0)$ | 5 | 5 | 6 | 6 | 5 | 7 / 7 / 6 |
| $(3,3,5,3,0)$ | 5 | 8 | 4 | 4 | 3 | 9 / 9 / 9 |
| $(6,3,3,0,0)$ | 5 | 6 | 5 | 5 | 4 | 7 / 7 / 7 |

The last two costs require at least four and two prior purchases respectively. The
supply bound alone is not exact: with four players and cost $(3,0,0,0,0)$ from nothing,
$h_4=1$, but one preparation turn adds at most two units of that color;
$h_{\rm res}=2$ supplies the missing constraint.

Re-derive the formulas for variants that change token-take sizes, pair availability,
holding limits, bonus increments, or primary actions per turn.

## Holding caps from other players' tokens

Suppose the other players together hold at least $h_i$ tokens of color $i$ throughout the
interval before the purchase, for instance tokens a fixed plan of theirs never spends. Then

$$
h_{\rm hold}=\Bigl(\sum_i\bigl((c_i-b_i)_+-(S-h_i)\bigr)_+-g\Bigr)_+
$$

also lower-bounds the preparation turns, so $L_{\rm buy}$ may use
$\max(h_{\rm cap},h_n,h_{\rm hold})$. [Proof](purchase-turn-proofs.md#holding-caps).

## Exactness in a one-color relaxation

For a target needing only color $i$, keep supply $S$ but allow unlimited one-unit
improvements by a token, gold, or bonus without availability or payment restrictions.
Allow pairs when $t_i\le S-4$ and omit the holding cap. With $x=(r_i-g)_+$, the exact
preparation distance in this relaxation is

$$
\max\left(\left\lceil\frac{x}{2}\right\rceil,\ x-d_S(t_i)\right)
=\max(h_{\rm res},h_n).
$$

This is not an exactness claim for real purchases or arbitrary multicolor targets.
[Constructive proof](purchase-turn-proofs.md#exactness-boundary).

## Joint purchase budget

Start at a turn boundary or with a non-acting player, so no return is pending. Several
purchases on consecutive own turns, with no token action between them, then spend only
the tokens held now: purchases gain no tokens, and the bonuses they add only lower
later costs. With current bonuses $b$, colored tokens $t$ and gold $g$:

**Ordered sequence.** Cards $c_1,\ldots,c_k$, bought in this order, are payable on
consecutive purchase turns, availability aside, exactly when

$$
\sum_i\bigl(A_i-t_i\bigr)_+\le g,\qquad
A_i=\sum_{j=1}^k\Bigl(c_{j,i}-b_i-\bigl|\{r<j:\mathrm{bonus}(c_r)=i\}\bigr|\Bigr)_+ .
$$

**Any $K$ cards of a pool.** For a finite pool $\mathcal Q$, put $a_i(c)=(c_i-b_i)_+$ and

$$
G_K=\max_{U\subseteq\{\text{gem colors}\}}\Bigl(\operatorname{TopK}_{c\in\mathcal Q}
\sum_{i\in U}a_i(c)-\sum_{i\in U}t_i\Bigr),
$$

with $\operatorname{TopK}$ the sum of the $K$ largest values over distinct cards and the
empty $U$ contributing zero. If $G_K\le g$, every $K$ distinct cards of $\mathcal Q$ are
payable in every order, colored tokens before gold. The maximum runs over the 32 color
subsets, not over card subsets. Individual affordability of every card does not imply
joint affordability. [Proof](purchase-turn-proofs.md#joint-purchase-budget).
