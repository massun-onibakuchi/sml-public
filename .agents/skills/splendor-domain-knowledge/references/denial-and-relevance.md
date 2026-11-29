# Denial by reservation and last-round relevance

A refutation in which other players reserve the prover's cards away, and the choices that
cannot change the outcome once every player has at most one turn left. Rules:
[base game](splendor-official-rules.md). Notation from
[sure-win theorems](sure-win-theorems.md): ending window $W$ with turn offsets
$u=0,\ldots,W-1$, $\operatorname{Sched}$, the prestige envelope and its dead-first draws;
$L_i$ is player $i$'s [purchase release](purchase-turn-bounds.md#combined-purchase-theorem).
Proofs: [denial and relevance proofs](denial-and-relevance-proofs.md). Any seat count.

## Denial by reservation

Freeze the envelope's data at node $v$: prover $p$ with own purchase offsets
$t_1<\cdots<t_F$ in the window, its releases $L_p$, the dead-first live/dead partition, the
reserve items $R$, the live-draw copies $D$, the noble items $N$ with first noble slot
$s$ (0 when a slot-0 claim remains, else 1) and the target $M=\max(15,\max_{o\ne p}P_o)$. The **live face-up cards** are the cards face-up now with
positive prestige and $L_p\le F$; sort their prestige as $v_{(1)}\ge v_{(2)}\ge\cdots$ (zero
past the last) and let $\ell$ be their least release; with none, the theorem below has no
copies. Another player $o$ has
$\varphi_o=3-|\text{reserves of }o|$ free slots, and $m_o(t)$ counts its offsets before $t$
that still have a primary. Put

$$
r_k=\sum_{o\ne p}\min\bigl(\varphi_o,\ m_o(t_k)\bigr),\qquad w_k=v_{(k+r_k)} .
$$

**Blocking strategy.** Each other player, at each of its first $\varphi_o$ primaries in the
window, reserves the live face-up card of greatest prestige still face-up, if any; its
other choices are arbitrary, and draws follow the dead-first strategy.

**Greedy-alternation lemma.** Against the blocking strategy, whatever $p$ does, the $k$-th
most valuable live face-up card $p$ takes (buys, or reserves to buy later) has prestige at
most $w_k$.

**Theorem.** If

$$
P_p+\operatorname{Sched}\bigl(R\cup D\cup\{(w_k,\ell)\}_{k\le F},1,F\bigr)+\operatorname{Sched}(N,s,F)<M,
$$

$p$ cannot force a win within the horizon, in any information model admitting the
dead-first draws.

All copies carry the release $\ell$: the $k$-th largest take can precede $p$'s $k$-th own
turn, so releases $\max(k,\ell)$ are not covered by the proof.

## Last-round relevance

Nodes are the prover's knowledge states of the
[sure-win information model](sure-win-theorems.md#information-sets-and-proof-number-algebra).
At node $v$ a player's **remaining primaries** are its offsets in $[0,W)$ that still have a
primary; $v$ is in its **last round** when every player has at most one. Its **relevant
state** $\kappa(v)$ is $v$ with the bank and the tokens of players with no primary left
removed; everything else, the support of concealed allocations and deck contents included,
is kept.

$v$ is **take-safe** when every remaining primary, the current one included, has a legal take
in every continuation, for instance when the bank holds at least $3j+1$ gem tokens, $j$ the
primaries before it. Without it the bank can force a purchase, which can lose a tie on
purchased cards.

**Theorem.** For last-round, take-safe nodes $v,v'$ with $\kappa(v)=\kappa(v')$, the prover
forces a win within the horizon from $v$ exactly when it does from $v'$.

**Corollary (choice classes).** At a last-round decision whose successors are take-safe,
each of these sets of choices is interchangeable for every player:

- purchases of one card, whatever the payment;
- takes, whatever they gain and return;
- cleanups with the same noble, whatever the return, when their actor has no remaining
  primary.

A blind reservation is not in the class of takes: its private draw can tell the prover which
cards an opponent's concealed reserves hold before its own noble choice.
