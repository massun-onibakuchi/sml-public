# Proofs of purchase-turn lower bounds

Notation and theorem statements are in [purchase-turn bounds](purchase-turn-bounds.md).
These arguments use only the [base-game rules](splendor-official-rules.md).

## Rule facts

1. Only a player's own primary actions change its bonuses or add tokens. Opponents'
   turns, card draws and refills do not change these resources; nobles add prestige only.
2. A turn has one primary action. A take adds at most one token in each of three colors,
   or two of one color when at least four of that color remain in the bank. A reservation
   adds at most one gold. A purchase pays first, then adds exactly one bonus; its own
   bonus cannot discount its payment. Returns only remove tokens.
3. Bank and players together hold $S$ tokens of each gem color. A legal pair therefore
   requires the taking player to hold at most $S-4$ of that color before taking it.
4. Every primary action starts with at most ten held tokens, gold included. A target
   purchase must be affordable then, not after gaining its own bonus.

## Relaxed resource potentials

**Lemma.** Affordability implies $\Phi_1,\Phi_2,\Phi_3\le0$. One own turn lowers these
potentials by at most $(3,2,4)$; a reservation or purchase lowers them by at most $(1,1,2)$.

*Proof.* If $R\le g$, then $r_{(1)}+r_{(2)}\le R$ and $R+r_{(1)}\le2R$, proving the
first claim. Each deficit $r_i$ decreases by at most one per added matching token or
bonus, while removing tokens never decreases a deficit.

For the sum $s_k$ of the $k$ largest entries and a nonnegative vector $\delta$,

$$
s_k(r-\delta)\ge s_k(r)-\max_{|K|=k}\sum_{i\in K}\delta_i.
$$

Indeed, evaluate $r-\delta$ on indices maximizing the original $s_k(r)$; the new
maximum is at least that value. Thus the argument remains valid when the largest
deficits change color.

- Three distinct tokens lower $R$ by at most 3, $s_2$ by at most 2, and $s_1$ by at most
  1, hence lower $\Phi_3$ by at most 4.
- Two tokens of one color lower each of $R,s_2,s_1$ by at most 2, hence $\Phi_3$ by at
  most 4.
- A reservation adds at most one gold, lowering the potentials by at most $(1,1,2)$.
- A purchase's single bonus lowers $R,s_2,s_1$ by at most one each. Its token and gold
  payment only raises the potentials, so the net decreases are at most $(1,1,2)$.

Returns only raise the potentials. Summing the per-turn decreases until affordability
and taking integer ceilings gives $h\ge h_{\rm res}$ for the number $h$ of preparation
turns. $\square$

## Holding limit

**Lemma.** Buying the target requires at least $p_0=(Q-10)_+$ preceding purchases.

*Proof.* Only purchases change $Q$, and one new bonus lowers it by at most one. At the
start of the target purchase, use primes for the resources then held. Affordability
implies

$$
Q'=\sum_i\min(n'_i,t'_i)+\sum_i(n'_i-t'_i)_+
\le\sum_i\min(n'_i,t'_i)+g'\le\sum_i t'_i+g'\le10.
$$

Consequently at least $Q-10$ purchases must precede the target. This uses the holding
limit at the **target's primary action**, even if the initial observation is mid-turn.
$\square$

Of $h$ preparation turns, let $k$ be purchases. Then $h\ge k\ge p_0$. The potential
lemma limits total decreases to

$$
3(h-k)+k=3h-2k,\qquad 2(h-k)+k=2h-k,\qquad
4(h-k)+2k=4h-2k.
$$

Each potential must reach a nonpositive value. Substituting $k\ge p_0$ gives
$\Phi_1\le3h-2p_0$, $\Phi_2\le2h-p_0$, and $\Phi_3\le4h-2p_0$.
Together with $h\ge p_0$, integer ceilings yield $h\ge h_{\rm cap}$.
Since $p_0\ge0$, every relaxed term is dominated. $\square$

## Gem supply

Put $k_S=S-4$ and $f(t)=t+d_S(t)$.

**Pair-credit lemma.** For integers $t\ge0$,

$$
d_S(t)-d_S(t+1)\in\{0,1\},\qquad 0\le f(t+1)-f(t)\le1.
$$

If $t\le k_S$, then $d_S(t+2)=d_S(t)-1$ and $f(t+2)-f(t)=1$.

*Proof.* For $t<k_S$, the difference of the floors of $(k_S-t)/2$ and
$(k_S-t-1)/2$ is zero or one. At the boundary, $d_S(k_S)=1$ and
$d_S(k_S+1)=0$; above it both credits are zero. Increasing $t$ by two removes exactly
one credit when $t+2\le k_S$. For $t=k_S-1$ or $k_S$, the credit changes from one to
zero. These cover all legal pair starts. $\square$

For each color define the supply potential

$$
\psi_i=b_i+g+f(t_i).
$$

It rises by at most one per own turn:

- A single token of color $i$ raises $f$ by at most one.
- A pair is legal only when $t_i\le k_S$, so it raises $f$ by exactly one.
- A take not involving $i$ leaves this potential unchanged.
- A reservation raises $g$ by at most one.
- A purchase raises $b_i$ by at most one. Paying tokens and gold cannot raise $\psi_i$
  because $f$ is nondecreasing.
- Returns never raise $\psi_i$; other players' turns do not change it.

At affordability, $r_i\le R\le g$, so $b_i+t_i+g\ge c_i$ and $\psi_i\ge c_i$.
It therefore takes at least

$$
(c_i-\psi_i)_+=(c_i-b_i-t_i-g-d_S(t_i))_+
=(r_i-g-d_S(t_i))_+
$$

preparation turns. For the last equality, if $c_i-b_i-t_i>0$, that expression equals
$r_i$; otherwise $r_i=0$ and both positive parts vanish. Maximizing over colors proves
$h\ge h_n$. Payments or returns can restore pair credit but cannot increase $f$,
which is why repeated bank replenishment does not invalidate the bound. $\square$

## Combination and mid-turn states

Both preparation bounds hold along every legal continuation, so buying needs at least
$1+\max(h_{\rm cap},h_n)$ own turns including the purchase itself.

At a turn start, affordability implies all three resource potentials are nonpositive,
$Q\le10$ by the holding-limit argument, and $r_i\le g$ for every color. Every term of
the combined preparation bound is then zero. Conversely, a zero preparation bound
implies $\Phi_1\le0$, which is exactly $R\le g$. This proves the turn-start equivalence.

After the primary action's resource effects, any pending draw leaves resources alone;
returns can only raise the $\Phi$ potentials, and they cannot raise $\psi_i$. Bonuses
are fixed. Thus the initial lower bounds remain valid at the next purchase opportunity.
The already-used primary action is not counted as preparation. Temporary excess tokens
may make a mid-turn estimate optimistic, never too late. If a nonacting player were
allowed excess tokens, however, the ten-token payment premise could fail on its next
primary action; that is not a legal starting state. $\square$

## Holding caps

Tokens move only between a player and the bank, so a player holds at most $S-h_i$ of
color $i$ while the others hold $h_i$. A payment covers $(c_i-b_i)_+$ units of color $i$
with tokens of that color or gold, so at least $((c_i-b_i)_+-(S-h_i))_+$ of them are gold.
Write $\Psi$ for the sum of those terms minus the gold held. A take changes neither bonuses
nor gold; a reservation adds at most one gold; a purchase adds one bonus, lowering one term
by at most one, and may spend gold; returns and spent gold only raise $\Psi$; other players
change neither, and the $h_i$ hold by premise. So $\Psi$ falls by at most one per own turn and must be
at most zero when the purchase starts. $\square$

## Exactness boundary

In the [one-color relaxation](purchase-turn-bounds.md#exactness-in-a-one-color-relaxation),
put $x=(r_i-g)_+$. For a single nonzero deficit, the second relaxed-potential term
dominates the first and third, so $h_{\rm res}=\lceil x/2\rceil$; the supply bound is
$(x-d_S(t_i))_+$.

The lower bound follows from the proven potentials. For attainability, take
$\min(d_S(t_i),\lfloor x/2\rfloor)$ pairs first, then one-unit improvements until
covered. If pair credit covers half the deficit, this takes $\lceil x/2\rceil$ turns;
otherwise it takes $x-d_S(t_i)$. The construction is about this relaxation only, not
the availability of real bonus cards, gold, reserve slots, or a ten-token payment.
$\square$

## Joint purchase budget

Between the purchases no token is gained, so color $i$ supplies at most $t_i$ tokens in
total. A purchase of $c_j$ needs $(c_{j,i}-b'_i)_+$ units of color $i$, paid by that
color or by gold, where $b'_i$ adds the bonuses of the earlier cards of the sequence;
that is the $j$-th term of $A_i$. Hence color $i$ needs at least $(A_i-t_i)_+$ gold over
the sequence, and the sequence needs at least $\sum_i(A_i-t_i)_+$ gold. Paying colored
tokens before gold, the gold spent through card $j$ is $\sum_i(A^{(j)}_i-t_i)_+$ for the
prefix sums $A^{(j)}_i$, which never decreases in $j$ and ends at the total. So the
condition is also sufficient, every prefix included.

For a pool, ignore the bonuses gained inside the sequence: each term only grows, so a
set $T$ of $K$ cards bought in any order needs at most $\sum_i(\sum_{c\in T}a_i(c)-t_i)_+$
gold. Since $\sum_i(z_i)_+=\max_U\sum_{i\in U}z_i$ over color subsets $U$, maximizing over
$T$ and $U$ in either order gives

$$
\max_{|T|=K}\sum_i\Bigl(\sum_{c\in T}a_i(c)-t_i\Bigr)_+
=\max_U\Bigl(\max_{|T|=K}\sum_{c\in T}\sum_{i\in U}a_i(c)-\sum_{i\in U}t_i\Bigr)=G_K,
$$

and the inner maximum is the sum of the $K$ largest per-card values. $\square$
