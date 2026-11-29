# Proofs for denial by reservation and last-round relevance

Statements and notation: [denial and relevance](denial-and-relevance.md).

## Greedy-alternation lemma

Let $H_k$ be the live face-up cards with prestige greater than $w_k=v_{(k+r_k)}$; by the
definition of order statistics $|H_k|\le k+r_k-1$. Suppose $p$ takes at least $k$ cards of
$H_k$ and consider the moment it takes the $k$-th of them. Cards of the frozen live set
never return to the market (refills are other cards, and blocks target only the frozen
set), so an $H_k$ card face-up then was face-up at every earlier moment. $p$ takes at most
one card per own turn, so this take falls at its $k$-th own turn or later, after at least
$r_k$ blocks. At each of those blocks some $H_k$ card was face-up, and the blocker reserves
the most valuable live card still face-up, which therefore lies in $H_k$. Before the moment
$k-1$ cards of $H_k$ went to $p$ and at least $r_k$ to blockers; with the one $p$ now takes,
$|H_k|\ge k+r_k$, a contradiction. So $p$ takes at most $k-1$ cards worth more than $w_k$.
Further removals by other players only strengthen this. $\square$

## Denial by reservation

**Legality.** Player $o$ starts with $\varphi_o$ free slots and blocks at its first
$\varphi_o$ primaries; before its $i$-th block it holds $3-\varphi_o+i-1<3$ reserves, and a
reservation needs no resources. A block's refill is one of the draws the dead-first count
admits, since each turn still removes at most one unknown card. Blocks, arbitrary other
choices and dead-first draws form one strategy.

**Score embedding.** Take any play against this strategy that ends inside the window. Each
card $p$ buys by its last own purchase turn was in its hand with a known identity at $v$,
or unknown at $v$, or face-up at $v$. The first two kinds embed in $R$ and $D$ as in the
[dead-first proof](sure-win-proofs.md#dead-first-draws). A face-up card with zero prestige
or $L_p>F$ adds nothing. The rest are live face-up cards, each first taken by $p$ (bought
directly or reserved earlier). Sort those $p$ buys by prestige: by the lemma the $k$-th is
worth at most $w_k$, and it is bought no earlier than its release, at least $\ell$. Mapping
it to the copy $(w_k,\ell)$ is injective and dominates prestige and release. Purchases
occupy distinct own turns, so their prestige is at most the schedule of
$R\cup D\cup\{(w_k,\ell)\}$ by the
[release-slot scheduling](sure-win-proofs.md#release-slot-scheduling) optimum. Nobles are
bounded as in the envelope; blockers' own claims only remove nobles.

**Conclusion.** $p$'s prestige at any ending in the window is below $M$. A sole winner needs
at least 15 and at least every other player's prestige, which never decreases, so $p$ wins
no play ending in the window, and later endings fall outside the horizon. One strategy of
the other players and the draws defeats every strategy of $p$.

**Releases of the copies.** With $v_{(1)}>v_{(2)}>v_{(3)}$, $r_1=0$ and $r_2=1$, let $p$ buy
$v_{(3)}$ at its first own turn, a blocker then reserve $v_{(1)}$, and $p$ buy $v_{(2)}$ at its
second. The second most valuable take, $v_{(3)}$, maps to the copy $w_2=v_{(3)}$ but was
bought at turn 1, so no injection respects releases $\max(k,\ell)$. $\square$

## Last-round relevance

Backward induction on the finite continuation tree shows that whether $p$ forces a win from
a last-round, take-safe node is a function of $\kappa$.

**Terminal and boundary.** Terminal facts read only prestige, purchased cards and ply; a
node with no closing left in the window loses for $p$. Both are in $\kappa$.

**Choices.** At a decision of player $i$ (its last remaining primary, or its pending
cleanup), compare what each choice does to $\kappa$.

- A purchase of card $x$ changes $i$'s prestige, purchased cards, bonuses and reserves or the
  face-up cards, and may owe a refill; its payment changes only $i$'s tokens and the bank,
  both outside $\kappa$ once $i$ has no primary left. A purchase
  never needs a return. Its legality reads $i$'s tokens, bonuses and reserves and the
  face-up cards, all in $\kappa$.
- A take changes only $i$'s tokens and the bank, and its cleanup's returns; its legality
  depends on the bank, which take safety removes from the question.
- A reservation removes a face-up card (with its refill) or a deck card into $i$'s hand; it
  is public except for a blind draw's identity, which only its owner observes. Whether it
  gains gold depends on the bank, and so does whether a return follows, but both change only
  tokens and the bank: after the turn, every such outcome of one reservation has the same
  $\kappa$. Reservations of different cards are compared with nothing else.
- A cleanup's return changes tokens and the bank; its noble changes $i$'s prestige and the
  visible nobles, read from $i$'s bonuses.

The choices and observations available therefore depend on $\kappa$ alone, apart from the
bank, which affects which takes exist and a reservation's gold and returns, none of which
changes $\kappa$ after the turn; take safety makes some take legal at every
remaining primary, so the forced pass, legal only without any other primary, never arises,
and a purchase is never forced. The support of every draw and every concealed allocation is
part of $\kappa$, and no choice above changes it differently for $v$ and $v'$. Nodes are the prover's knowledge states, so the AND/OR recursion over them already
merges what the prover cannot tell apart; by the induction hypothesis on the successors, the
value is the same function of $\kappa$ at $v$ and $v'$.

**Classes.** Two choices of a corollary class lead to successors with equal $\kappa$: a
purchase or take uses its actor's last remaining primary, and a cleanup class requires its
actor to have none, so the tokens that differ leave $\kappa$; these
stay in the last round and are take-safe by premise, so the theorem gives them equal
values.

**Blind reservations.** Let the prover act first in a two-player last round, eligible for
two nobles while the closer needs one more bonus for either, and let the tier's last deck
card and the closer's concealed reserve be the two cards supplying those bonuses, in unknown
order. After a take, every noble choice leaves one world in which the closer buys its
reserve and claims the other noble; after a blind reservation of that tier the prover sees
the drawn card, infers the reserve and claims the noble it would unlock. $\square$
