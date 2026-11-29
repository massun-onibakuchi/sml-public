# Proofs for sure-win reasoning

The definitions, formulas and use conditions are in
[sure-win theorems](sure-win-theorems.md). Purchase-resource derivations are in
[purchase-turn proofs](purchase-turn-proofs.md). All statements assume the
[base-game rules](splendor-official-rules.md) unless a different information or
termination model is explicitly declared.

## Sure-winning and finite horizons

Fix an observation-based strategy that wins on every supported play. Its tree of
unfinished histories is finitely branching: the card catalog, token supplies, legal
choices, and draw identities are finite. If unfinished histories had unbounded length,
König's lemma would supply an infinite unfinished branch, contradicting sure winning.
Thus there is a uniform finite bound. There are finitely many within-turn choices, so
bounding completed turns also bounds the number of decisions.

Randomization cannot rescue a sure-winning policy: every action in its supported
choices must preserve a win on every supported continuation. Fixing one such action
at each observation history gives a pure policy. This reasoning uses universal path
success; it is not an argument about almost-sure success.

A bounded negative result says only that no observation-based strategy wins every
continuation by the given horizon. Some plays may still win, a longer strategy may
win, or the opponent may be unable to force its own win. A finite computation that has
not covered all necessary branches establishes neither the positive nor the negative
proposition. $\square$

## Information and AND/OR algebra

At a prover information set, the action is a function of its observed history. All
complete worlds yielding that history must therefore share the action. The successor
support is the union of every legal successor yielding the next observed trace; a
world-specific choice before that union would replace $\exists\pi\,\forall s$ with
the weaker $\forall s\,\exists\pi_s$.

An OR node is winning if at least one child wins; to refute it, every child must be
refuted. An AND node is winning only if every child wins; one refuted child suffices
to refute it. On a tree, separate child obligations add and an alternative obligation
takes the minimum. This gives the stated proof/disproof recurrences and the zero/
infinity conventions. On a graph, shared descendants may duplicate obligations;
these recurrences alone do not justify transposition or cycle handling.

Universal success on a support superset includes success on its subset. Its failure
may depend on an extra world or extra opponent possibility, so the negative conclusion
does not transfer. Dually, a strategy found among restricted prover choices remains
valid among all choices, but failure to find one there does not exclude other choices.
A restricted information model must also preserve observation-consistent actions.

A strategy winning by $H$ wins by every larger horizon. If none wins by $H$, none can
win by a smaller horizon, since that would also win by $H$. These implications require
the same initial information and rules. Following only the first certified action is
insufficient: the guarantee quantifies over the complete contingent policy. $\square$

## Ending window

The equal-turn rule ends an ordinarily triggered game only after the round's closing
player acts. From the current actor, those turns have zero-based offsets
$f,f+n,f+2n,\ldots$. There is none among offsets $0,\ldots,K-1$ when $f\ge K$.
If already triggered, the first closes the game. Otherwise the greatest offset still
inside the horizon is $f+n\lfloor(K-1-f)/n\rfloor$. Adding one converts its offset to
a count of completed turns. Earlier endings can only reduce the opportunities used by
a prestige upper envelope. Nothing in this argument forces a trigger. $\square$

## Universal noble deadline

Suppose no trigger occurs through offset $t_*$. A player claims at most one noble per
turn, only at the end of its own turn, and must claim one whenever any is eligible.
Player $j\ne i$ has $h_j$ turns before $t_*$ and gains at most one bonus per turn, so it
can take a noble $n\in E_i$ only if $D_j(n)\le h_j$, at most $h_j$ of them, and at most
$q_j$ nobles in all, since $q_j+1$ nobles alone give $P_j+3(q_j+1)\ge15$. It therefore
removes at most $C_j$ nobles of $E_i$. Player $i$ claims at most one per turn, so before its
$(q_i+1)$-th turn ends it removes at most $q_i$ of them. By the premise some noble of $E_i$
remains at that turn. Bonuses never decrease, so $i$ is still eligible and claims a noble,
possibly outside $E_i$, on each of its turns $1,\ldots,q_i+1$: that is $q_i+1$ nobles and
at least $15$ prestige, a trigger by $t_*$, contradicting the assumption. Card prestige
only adds. The ordinary ending then follows at the first closing at or after the
trigger.

**Two players.** Bonuses change only on their owner's turns and an eligible noble must be
claimed, so an eligible noble at the start of a decision was eligible at the end of
$i$'s previous turn together with the one $i$ claimed then. Such a turn exists: bonuses
start at zero and every noble requires some. So a noble is gone; with at most two left,
$q_i<|E_i|\le2$. Then $i$'s $(q_i+1)$-th turn is at offset at most 3, and the next
closing at offset at most 3 when the actor starts the round, at most 4 otherwise: 4 or 5
completed turns. $\square$

## Noble releases

Only purchases add bonuses, and one purchase decreases
$D_q=\sum_i(q_i-b_i)_+$ by at most one. Thus a noble with deficit $D_q>0$ requires at
least $D_q$ further own purchases. A noble can be claimed at the end of the last such
purchase, so its release is $D_q$, not $D_q+1$.

A zero-deficit noble needs no purchase but still needs an own end-of-turn claim
opportunity: slot 1 when counting future full own turns, or slot 0 if the current
primary action is already spent and its noble claim remains. At most one noble is
claimed per turn, even if several are already eligible. Ignoring competition for
bonuses, affordability and opponent interception only advances the release. $\square$

## Release-slot scheduling

Connect each item $j$ to every slot at or after its release. A subset is feasible
exactly when its items can be matched to distinct allowed slots. These matchable
subsets form a transversal matroid: subsets of a matching remain matchable, and the
alternating-path argument between matchings for smaller and larger feasible sets
allows some item of the larger set to augment the smaller. Hence the weighted matroid
greedy rule, processing nonnegative weights in descending order and accepting an item
exactly when feasibility remains possible, maximizes total weight.

For these suffix-shaped allowed-slot sets, earliest-free placement is an exact
feasibility check, not a heuristic. Take any matching of a proposed set, in the order
items are processed. Suppose the next item occupies slot $y$ there, but its earliest
free allowed slot is $x\le y$. Move it to $x$. If another item occupies $x$, move that
item to $y$: its release was at most $x$, so $y$ is allowed too. Previously fixed items
are untouched. Inductively, any feasible matching can be transformed to earliest-free
placements. If that placement has no allowed slot, no matching exists for the proposed
set. Therefore the stated descending-weight, earliest-free algorithm realizes the
maximum, including equal-weight ties. $\square$

## Prestige envelope

Take any actual play finishing inside the ending window. Each future prestige card
bought by the prover occupies a distinct own-turn slot and cannot precede its proven
purchase release. Each noble likewise occupies a distinct noble slot and cannot
precede its noble release. No physical card or noble is collected twice. Thus the
play's prestige gains embed in the two release schedules, unless the card set has
been narrowed under an explicitly stated adversarial strategy (handled below).

Maximizing each schedule independently can only overestimate their simultaneous
feasibility. Token competition, bonus prerequisites, reservations, and zero-point
purchases consume actual resources or turns that this relaxation does not charge.
Their omission cannot remove an actual scoring schedule: the release proofs already
allow preparatory purchases and gold gains. A current mid-turn noble claim is an
extra noble-only slot, not a second primary action.

An ordinary terminal result has some player at or above 15; the winner must match or
exceed every other player's score, which never decreases. Therefore a sole winner's
score is at least $M$. If the upper envelope falls below $M$, no actual play covered
by it wins within the window. Reaching $M$ in the relaxation proves nothing about
real attainability or tie breaking. Likewise, a maximization incumbent is only a
feasible lower estimate of the optimum, not an upper certificate. $\square$

## Dead-first draws

Assume the draw strategy in the theorem is legal in the declared information model.
Freeze dead/live classifications at the current node; their release bounds already
cover all future resource improvements. A dead card may help as a bonus, but cannot
itself contribute prestige by the deadline. The score relaxation already allows its
indirect help without charging its purchase.

For each tier, let the draw strategy reveal a dead unknown card whenever one remains.
An initially unknown card that the prover buys must first become known through a
public refill or its own private blind draw. That cannot happen during the purchase
itself: a purchase requires a card already in the market or its own reserve. Hence
its revelation lies in one of the $L$ game turns preceding the last purchase turn.

Each such turn removes at most one card from the observer's unknown set: a public
refill, the prover's blind draw, or an opponent's concealed-reserve purchase. The
latter draws no replacement. An opponent's unobserved blind draw transfers a card
from the deck to a concealed reserve but keeps it in the observer's unknown set.

Before a live tier-$T$ card can be revealed under this strategy, all $d_T$ dead cards
must have left that tier's unknown set. Even if all $L$ removal opportunities favor
this tier, there are at most $(L-d_T)_+$ live revelations, also bounded by $v_T$.
Replacing each with a card having no less prestige and no later release can only
raise its contribution to the envelope. Independent per-tier allowances may count
incompatible uses of the same removal turn; this too only raises the bound.

If that optimistic envelope misses the target, one legal draw strategy has defeated
every prover policy. This suffices for a bounded refutation. Ignoring exact revelation
times of the optimistic live copies only advances their possible purchases.

**Physical witness under full view support.** Let $\kappa_T$ be the number of opposing
concealed reserves of tier $T$. Choose a compatible world putting
$\min(\kappa_T,v_T)$ live cards into those reserves, and order the remaining deck
dead-first. Reserved cards can be bought only by their owner, so these live cards can
never reach the prover. If $v_T\ge\kappa_T$, every dead card is in the deck initially.
Before any live card is drawn, all $d_T$ dead cards must have been drawn, publicly or
privately; each draw spends a distinct game turn. Hence at most $(L-d_T)_+$ live cards
can arrive in time. If $v_T<\kappa_T$, every live card is locked in an opposing reserve,
so no live card can arrive. Both cases satisfy the stated bound, simultaneously across
tiers, in one fixed physical world.

This witness is admissible only if those reserve assignments and deck orders belong
to the support. A permanent reserve identity cannot be reassigned merely because it
is unknown. For tighter history-conditioned support, construct a compatible witness
or use a weaker envelope including all possibly usable unknown cards. $\square$

## Opponent purchase race

**Counterstrategy.** At each $u_j$ with $j\le K$, $B$ buys a surviving card of $Q$ with
the largest $v_j$, paying colored tokens before gold; if none survives it takes any legal
primary. At the end of each turn it claims the most valuable eligible noble. Every other
choice of every other player is arbitrary, and draws follow the envelope's fixed
dead-first strategy. A purchase refill is one of those draws, so the parts form one
strategy.

**Legality.** $B$ is not mid-turn and no other player can change its tokens or bonuses,
so every card of $Q$ stays affordable at $u_1$. Its later purchases are cards of $Q$
bought on consecutive own turns without a token action; the joint budget $G_K\le g_B$
pays any $K$ of them in any order, and bonuses gained meanwhile only lower costs
([proof](purchase-turn-proofs.md#joint-purchase-budget)). A purchase never needs a return.

**Order statistic.** Let $T=\mathrm{Top}_r(S)$ and $X\subseteq S$ with $|X|\le r$. For every
threshold $\theta$, $X$ holds at most $\min(r,|\{s\in S:v(s)\ge\theta\}|)$ cards of value
at least $\theta$, which is exactly how many $T$ holds. So $Q\setminus X$ has at least as many
cards of value at least $\theta$ as $Q\setminus T$, and its $j$-th largest value is at least
that of $Q\setminus T$.

**Guaranteed values.** Face-up cards leave only through purchases or reservations, one
per primary, and $B$'s observed reserves leave only through $B$'s purchases. Before
$u_j$ the other players removed a set $X\subseteq S$ with $|X|\le r_j$, and $B$ itself took
$j-1$ cards; refills only add alternatives. The best survivor is at least the $j$-th
largest value of $Q\setminus X$, hence at least $\pi_j$ by the order statistic.

A safe noble is still on the board at the end of $u_1$: another player claims only at the
end of its own turn, needs zero deficit then, and lowers its deficit by at most one per
primary. $B$'s bonuses before $u_1$ are its current ones. Claims are mandatory, so a
purchase completing a safe noble, or an already eligible safe noble, gives at least the
value counted; a better choice only adds. Later purchases count printed prestige only.
Prestige never decreases, hence $P_B\ge\Pi_B(u)$ at every closing offset $u$.

**Deadline.** If $\Pi_B(u^*)\ge15$, the endgame is triggered by offset $u^*$, so the game
ends at a closing no later than $u^*$; later closings are unreachable. Outside the
window no ordinary ending fits the horizon or cap, and a cap-only ending is no win.

**Prover ceiling.** The dead-first counting depends only on the frozen classification
and on the number of removal turns before the prover's last purchase. An ending at
$u$ has no more such turns than the window. Every unknown card dead for the window is
dead for the shorter deadline, and live copies of the window carry at least the
prestige and at most the release of those for the shorter one. Thus against this one
draw strategy the prover's prestige at closing $u$ is at most $U(F_p(u))$.

**Conclusion.** A sole winner at closing $u$ has at least $15$, at least every current
score and at least $P_B$; equality with $P_B$ is not excluded, which is why the test
is strict. The premise puts $U(F_p(u))$ below $\max(M,\Pi_B(u))$ at every reachable
closing, so this counterstrategy defeats every prover strategy. The quantifiers match
the dead-first bound: the refutation holds in a model admitting those draws, for an
unrestricted prover.

**Forced removal.** Fix a prover strategy whose current primary leaves a card $c^*$ of
value $a$ in $Q$. No other primary precedes $u_1$, so $c^*$ survives to $u_1$ and $B$'s
first purchase is worth at least $a$; safety was judged with the prover's turn counted.
The race argument above, with that value, applies to every continuation of this
strategy, so it does not force a win. If two cards of $S$ or one card of $R$ have value
$a$, every primary leaves one, and $\pi_1=\max(N_B(b_B),a)$ already holds with $r_1=1$.
$\square$

## Coupled terminal-score envelope

**Embedding into the relaxation.** Partition legal completions by the primary's
purchased card, with a separate class for no purchase. For each class, maximize only
the noble gain compatible with its resulting bonuses; retain that class's purchased
count. The corresponding member of $E_a$ dominates every terminal pair in the class.
This projection discards payment, return and draw distinctions without identifying
their observations or requiring a common legal action across hidden worlds.

Taking the union of the classes over all supported worlds covers $\mathcal R_a$.
An extra card identity or an infeasible no-purchase class only adds candidates to the
maximum. Thus every $r\in\mathcal R_a$ satisfies $r\preceq U_a$. A zero-prestige card
cannot be removed on that ground alone: its class may have a larger compatible noble
gain. When the primary is spent, no purchase class remains to be projected; the current
score, bonuses and purchased count already include its effects.

**Comparison with independent maxima.** Every card prestige in $E_a$ is at most $A$.
Every noble eligible after that card's bonus had total deficit at most one before it,
so its prestige is at most $B$; the already-eligible maximum is also at most $B$.
Every pair therefore has prestige at most $P_a+A+B$ and purchased count at least $m_a$.
This proves $U_a\preceq(P_a+A+B,m_a)$. If no coupled candidate attains the independent
prestige maximum, the inequality is strict on prestige. If that prestige is attained
only by purchase candidates, it is strict on purchased count.

**Quantified conclusions.** Transitivity gives the nonacting prover's universal win
when its fixed pair exceeds $U_a$ and every other fixed seat. If a fixed opponent is
at least as good as $U_a$, it is at least as good as every attainable actor result,
excluding the actor's sole win. Neither argument chooses a hidden-world-specific
prover action. By contrast, a winning member of the relaxed set may be infeasible,
and maximizing separately over hidden worlds supplies no observation-consistent
strategy. Hence the upper bound cannot prove an acting prover's existential win.
$\square$
