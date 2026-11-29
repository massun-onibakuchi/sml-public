# Secure plans and interchangeable draws

Multi-turn sure wins proved without enumerating replies, their mirror as refutations, and
draw outcomes that need only one representative. Rules: [base game](splendor-official-rules.md).
Notation from [sure-win theorems](sure-win-theorems.md): ending window $W$ with turn offsets
$u=0,\ldots,W-1$, closings, $\operatorname{Sched}$, noble releases; $L_i$ is player $i$'s
[purchase release](purchase-turn-bounds.md#combined-purchase-theorem). Proofs:
[secure-plan proofs](secure-plan-proofs.md). Any seat count.

## Setting

Prover $p$ is not mid-turn: $p$ is at a turn start, or another player is acting. Let
$t_1<\cdots<t_k$ be $p$'s offsets with a primary action ($t_1=0$ when $p$ acts now). For
another player $o$, $m_o(t)$ counts $o$'s offsets before $t$ that still have a primary.

A **plan** assigns each $t_j$ one step: buy a reserve whose identity $p$'s knowledge holds,
or a face-up card, paying colored tokens before gold; or take three colors or a pair
without return (hand plus gain at most ten). $p$'s holdings then follow from the plan
alone, since no one else changes them.

## Premises that keep every step legal

- **Market safety.** Buying face-up card $x$ at $t_j>0$ requires, for every $o$ with
  $m=m_o(t_j)\ge1$: $L_o(x)>m$, $o$ holds three reserves, and $m=1$ or $L_o(r)>m-1$ for
  each reserve $r$ of $o$ (a concealed reserve ranges over its tier's unknown cards). A
  full hand frees a slot only by buying a reserve one turn earlier.
- **Bank floors.** Each gem color's floor starts at its bank count. Every primary of
  another player maps a floor $\beta$ to
  $$\delta(\beta)=\begin{cases}\beta-2,&\beta\ge4,\\\max(\beta-1,0),&\beta<4;\end{cases}$$
  each plan step adds its colored payment and subtracts its gain. A triple is legal with
  floor $\ge1$ in its colors, a pair with floor $\ge4$.
- **Noble safety.** Noble $n$ is safe at $t_j$ if every $o$ with any turn before $t_j$
  (a mid-turn included) has bonus deficit $D_o(n)>m_o(t_j)$.

## Guaranteed score and rival envelope

**Claim rule.** At each plan turn $p$ claims, among safe nobles its bonuses make eligible
and not yet claimed, one of greatest prestige (earliest loss of safety first); otherwise any
eligible noble. $S_{\rm lo}(j)$ is $P_p$ plus the prestige of steps $1..j$ and their safe
claims; $S_{\rm hi}(j)$ adds, at each plan turn without a safe claim, the largest prestige of
an eligible visible noble the plan has not claimed. $F_p(u)$ counts plan turns $\le u$.

**Rival envelope with revealed cards.** For $o$ and closing $u$, with $F_o(u)$ its primaries
at offsets $\le u$ and $s_o=0$ if $o$ is mid-turn, else $1$:

$$
U_o(u)=P_o+\operatorname{Sched}\bigl(C_o(u),1,F_o(u)\bigr)+\operatorname{Sched}\bigl(N_o,s_o,F_o(u)\bigr).
$$

$C_o(u)$: face-up cards and $o$'s known reserves at releases $L_o$; per concealed reserve of
tier $T$, one copy with the largest prestige and least release over tier-$T$ unknown cards;
per **reveal turn** $d<u$, one copy with the largest prestige and least release over all
unknown cards, released no earlier than $1+|\{o\text{'s primaries}\le d\}|$. Reveal turns are
every other player's primary, a pending draw at offset 0, and each plan turn buying a
face-up card. $N_o$: visible nobles at releases $D_o$ ($s_o$ when $D_o=0$).

## Secure plan theorem

Let $j^*$ be the first step with $S_{\rm lo}(j^*)\ge15$ ($j^*=0$ if the endgame is already
triggered) and $u^*$ the first closing at or after $t_{j^*}$. If $u^*<W$, every primary
offset of $p$ up to $u^*$ is a plan turn, and at every closing $u\le u^*$ where the game can
end (triggered, $S_{\rm hi}(F_p(u))\ge15$, or some $U_o(u)\ge15$)

$$
S_{\rm lo}\bigl(F_p(u)\bigr)>\max_{o\ne p}U_o(u),
$$

then $p$ following the plan and the claim rule is the sole winner of every play within the
horizon. The strategy reads only $p$'s observations and buys only identities it knows, so
the win holds for a public-knowledge prover too.

- Sufficient only. Equality is excluded because ties can be lost on purchased cards.
- In a bounded AND/OR proof the node is won without expanding any reply or draw below it.

**Corollary (denial).** If another player $o$, not mid-turn, has a plan meeting the same
premises with every primary offset of $o$ in the window planned, and at every closing
$u<W$ where the game can end $S^o_{\rm lo}(F_o(u))>U_p(u)$ (or $o$'s plan forces an ending it
wins), then $p$ cannot force a win within the horizon. This extends the
[opponent purchase race](sure-win-theorems.md#opponent-purchase-race) to several turns.

## Horizon-inert cards are interchangeable

At node $v$ with window $W$, let $F_i$ count player $i$'s primary offsets in the window.
An unknown card $c$ is **inert** if $L_i(c)>F_i$ for every player $i$.

**Theorem.** For inert $c\ne c'$ of one tier, exchanging their identities everywhere maps
the draw outcome $v_c$ onto $v_{c'}$, and the prover forces a win within the horizon from
one exactly when it does from the other. The inert outcomes of a tier form one class; a
proof needs one representative, and a strategy transfers by the exchange.

- A draw's branching falls from $n_T$ to $n_T-\iota_T+[\iota_T>0]$. Inertness grows as
  the window shrinks, so the gain is largest near the horizon.
- The classes depend on the window; they are not a whole-game symmetry.
