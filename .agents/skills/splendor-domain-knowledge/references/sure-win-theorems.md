# Sure-win theorems and score bounds

Use these results for guaranteed-win reasoning, not expected win rate. The assumptions
are the [base-game rules](splendor-official-rules.md) and the information model stated
below. [Proofs](sure-win-proofs.md) are separate; card releases use
[purchase-turn bounds](purchase-turn-bounds.md).

## Sure-winning objective

Fix prover $p$, its observation history $I$, and the nonempty set $\Omega(I)$ of
compatible complete worlds. Its policy must use only its own observations and memory.
Let $\tau_{\rm win}$ count additional **completed turns across all players** to a sole
terminal win, and be $\infty$ on a loss, shared victory, or infinite play. Then

$$
D_{\rm sure}(I,p)=
\inf_{\pi_p\ \text{observation-based}}
\sup_{s\in\Omega(I),\,\pi_{-p},\,\omega}
\tau_{\rm win}(\pi_p,s,\pi_{-p},\omega).
$$

Opponent policies $\pi_{-p}$ and draw continuations $\omega$ range over every legal,
supported possibility. The bounded proposition is $D_{\rm sure}(I,p)\le H$.

- A sure win must survive even probability-zero infinite paths. Almost-sure victory
  and high empirical win rate are different claims.
- A common observation-based strategy is required: $\exists\pi\,\forall s$, not
  $\forall s\,\exists\pi_s$. Pure strategies suffice for this objective.
- In this finitely branching game, a strategy winning on every play has a uniform
  finite turn bound. A bounded refutation does not establish an unbounded loss or
  an opponent's forced win.
- A computation limit means unknown, not refuted. Shared victory is excluded here;
  use a different success predicate if shared victory should count.
- The horizon counts a primary action, its draw, returns, and noble selection as one
  completed turn. A terminal win at the end of turn $H$ qualifies. A nonterminal
  position at that boundary does not. An artificial turn cap is not an official rule;
  any capped variant needs an explicit terminal convention.

[Proofs and quantifier qualifications](sure-win-proofs.md#sure-winning-and-finite-horizons).

## Information sets and proof-number algebra

After each observed trace $o$, update the current support $B$ by

$$
B'_o=\{s':\exists s\in B,\ s\leadsto s'\text{ legally with observed trace }o\}.
$$

Merge all indistinguishable branches **before** another prover choice, including
returns and noble selection. Public refills and the prover's own blind draws reveal
identities; another player's unobserved blind draw does not. Concealed cards are
allocated without replacement and remain physically assigned in an exact world.
An unknown pool containing opponents' reserves is not the physical drawable deck.

On a correctly constructed AND/OR tree, prover decisions are OR nodes, and opponents'
choices and supported chance outcomes are AND nodes. The proof/disproof numbers obey

$$
\begin{aligned}
\mathrm{OR}:&\quad pn=\min_j pn_j,\qquad dn=\sum_j dn_j,\\
\mathrm{AND}:&\quad pn=\sum_j pn_j,\qquad dn=\min_j dn_j.
\end{aligned}
$$

Winning leaves have $(pn,dn)=(0,\infty)$; nonwinning leaves have $(\infty,0)$.
Unresolved leaves have positive estimates. These are tree recurrences for scheduling
proof work, not a solution to hidden information, cycles, or shared-subtree counting.
A repeated position alone proves neither a win nor a loss.

A win proved on a sound support superset transfers to exact support; failure on that
superset does not. Likewise, restricting the prover's choices preserves positive
certificates but not negative conclusions. Removing opponent replies or possible
draws is unsafe without a proved equivalence. A win by $H$ transfers to larger
horizons, and a bounded refutation to smaller ones, for the same rules and information.
The chosen continuation, not just the first move, must follow the winning strategy.
A position reused across proofs must retain the prover, sufficient information/history,
within-turn phase, rules, and remaining horizon; equality of a public board alone is
not enough. Empty support cannot certify a win.
[Proof](sure-win-proofs.md#information-and-andor-algebra).

## Ending window

Number players cyclically $0,\ldots,n-1$. Let $s$ start each round, $a$ be the current
actor, and $q=(s+n-1)\bmod n$ the closing player. The zero-based offset of the first
remaining closing turn is

$$
f=(q-a)\bmod n.
$$

Within $K$ remaining completed turns, there is no ordinary ending if $f\ge K$.
Otherwise an already-triggered game ends in $f+1$ turns; if not yet triggered, its
window length through the latest possible closing turn within the horizon is

$$
W=f+n\left\lfloor\frac{K-1-f}{n}\right\rfloor+1.
$$

The latter is an upper bound **conditional on ending within the horizon**, not a
claim that any player can force a trigger. Under a variant whose turn cap is a draw,
restrict $K$ to the turns before that cap, including the last turn if ordinary ending
takes precedence. Never use the earliest possible trigger as a guaranteed deadline.
[Proof](sure-win-proofs.md#ending-window).

### Universal noble deadline

Use the standard nobles, each worth 3. At a MAIN decision before any trigger, let $E_i$
be the remaining nobles eligible to player $i$ now and $q_j=\lfloor(14-P_j)/3\rfloor$ the
nobles player $j$ can still claim without reaching 15 by nobles alone. Let $t_*$ be the
offset of $i$'s $(q_i+1)$-th turn, counting the current turn as offset 0, $h_j$ the number
of $j$'s turns before $t_*$, and $D_j(n)$ $j$'s total bonus deficit for noble $n$. With

$$
C_j=\min\bigl(q_j,\ h_j,\ |\{n\in E_i:D_j(n)\le h_j\}|\bigr),
\qquad
|E_i|>q_i+\sum_{j\ne i}C_j,
$$

every play triggers the endgame by offset $t_*$, so the game ends at the first closing at
or after it. Unlike the conditional window above, this deadline holds for all
strategies and draws and can shorten $W$. Failure of the test says nothing.

**Two players.** In a state reached from the standard setup, $E_i\ne\varnothing$ at a MAIN
decision means $i$ already claimed a noble, so at most two remain. The test then needs
$q_i\le1$, and the deadline falls within 4 completed turns when the current actor starts
the round and within 5 otherwise.
[Proof](sure-win-proofs.md#universal-noble-deadline).

## Noble releases and optimistic prestige

Freeze the current resources. Index the prover's future purchase opportunities by
own-turn slots $1,\ldots,F$ through the applicable ending window. Include every such
opportunity: truncating the slot set can invalidate an upper bound. If its current
primary action is already spent, it has no purchase slot in that turn, but an unclaimed
eligible noble may still use slot 0. For a remaining noble of requirement $q$, put

$$
D_q=\sum_i(q_i-b_i)_+,\qquad
\ell_q=\begin{cases}
0,&D_q=0\text{ and a slot-0 noble claim remains},\\
\max(1,D_q),&\text{otherwise}.
\end{cases}
$$

A noble cannot be collected earlier than $\ell_q$. A purchase can supply the last
required bonus and claim the noble in the **same** turn; no extra purchase-turn $+1$
belongs here. [Proof](sure-win-proofs.md#noble-releases).

For nonnegative-weight items with release slots $\ell_j$, let
$\operatorname{Sched}(J,u,F)$ be the maximum total weight assignable to distinct slots
$u,\ldots,F$, with item $j$ used at most once and only at or after $\ell_j$. Processing
items in nonincreasing weight and assigning each to its earliest free allowed slot
attains that maximum. [Proof](sure-win-proofs.md#release-slot-scheduling).

Let $C$ include every card the prover could acquire, using prestige as weight and
$L_{\rm buy}$ as release, and let $N$ be the remaining nobles with releases above.
Ignoring resource competition and availability delays gives the prestige upper bound

$$
U(F)=P_p+\operatorname{Sched}(C,1,F)+\operatorname{Sched}(N,u,F),
\qquad u=\begin{cases}0,&\text{a slot-0 noble claim remains},\\1,&\text{otherwise}.
\end{cases}
$$

Zero-prestige cards need not occupy this optimistic score schedule: their possible
bonus effects are already allowed by the purchase and noble lower bounds. Omitting
their turn/resource cost only makes the envelope more generous. Cards and nobles have
separate schedules, since one of each can be gained in the same turn.

A sole winner must have at least

$$
M=\max\bigl(15,\max_{j\ne p}P_j\bigr).
$$

Thus $U(F)<M$ refutes a win in this window. $U(F)\ge M$ proves neither attainability nor
a win: it ignores future opponent gains and purchased-card tie breaking. A feasible
schedule found by an unfinished optimizer is not necessarily an upper bound; exact
maximization or a certified upper bound is required.
[Proof](sure-win-proofs.md#prestige-envelope).

## Worst-case draws: conditional dead-first bound

Assume the prover knows its own reserve identities, so those cards are not in its
unknown pool. The draw adversary must be able to choose any still-unknown card of the
drawn tier at each observed draw, consistently along every continuation. A view-level
model that explicitly permits those branches satisfies this premise by construction.
Alternatively, exhibit a legal fixed-world/deck strategy enforcing the same bound.
Unknown-pool membership alone does not establish physical drawability.

If $F=0$, no further card contributes prestige. Otherwise freeze $F$ and let $L$ be the
number of game turns **strictly before** the last own purchase turn, counting the
current turn when it precedes that turn. An unknown card is *dead* for this score
envelope if it has zero prestige or $L_{\rm buy}>F$; all others are *live*. For tier $T$,
let $d_T,v_T$ count dead and live unknown cards. Under a legal dead-first strategy,
at most

$$
k_T=\min\bigl(v_T,(L-d_T)_+\bigr)
$$

live cards of tier $T$ can reach the prover in time to be bought. Replace them by $k_T$
optimistic copies, each with the maximum live prestige and minimum live release of
that tier, even if these extrema belong to different cards. Inserting those copies
into the envelope still upper-bounds the prover's score **against that strategy**.
If it misses $M$, that strategy defeats every prover strategy within the horizon.

The count includes the prover's private blind draws as well as public refills; a tier
containing only live cards can still supply a winning blind reservation. A concealed
opponent purchase also removes an unknown card and spends one of the $L$ turns.
Unobserved blind reservations do not remove cards from the observer's unknown pool.

The same bound has a physical-world witness when support allows **every** tier-consistent
assignment of unknown cards to opposing reserves, without replacement, and every
remaining deck order: place live cards in opposing reserves first and order each deck
dead-first. [Construction and counting proof](sure-win-proofs.md#dead-first-draws).

This is a bounded refutation only for the model admitting the adversarial strategy.
History-dependent restrictions can exclude that witness; a refutation in an enlarged
support or a restricted-prover game alone does not transfer to the exact game. If the
prover's own reserve identities are concealed from its policy, the observed-draw premise
also fails: those cards are already in hand and must be accounted for separately.

## Opponent purchase race

The envelope above compares the prover only with scores that already exist. Another
player's next purchases can be guaranteed too, and they raise the bar at every later
closing. Use the same window, frozen dead/live partition and dead-first draw strategy
as the envelope, so $U(F)$ is that envelope with $F$ own purchase slots.

Index the turns that may complete inside the window by offsets $u=0,\ldots,W-1$ from
the current one; offset 0 has a primary action left only at a MAIN decision. Fix a
player $B\ne p$ that is not in the middle of its turn. Let $u_1<u_2<\cdots<W$ be $B$'s
offsets and $r_j$ the number of primary actions of other players at offsets before
$u_j$. The pool $Q=S\cup R$ holds the face-up cards $S$ and the reserved cards $R$ of $B$
whose identities the prover observes, each affordable to $B$ now.

A remaining noble is **safe** if no player $s\ne B$ with a turn before $u_1$ can claim
it first: its deficit $D_s$ exceeds the number of $s$'s primary actions before $u_1$.
A turn whose primary is spent still has a claim, so a deficit of zero is unsafe there.
With $N_B(b)$ the largest prestige of a safe noble eligible with bonuses $b$ (zero if
none), value the first purchase by $v_1(c)=p_c+N_B(b_B+e_{\mathrm{bonus}(c)})$ and later
ones by $v_j(c)=p_c$. Writing $\mathrm{Top}_r(S)$ for the $r$ most valuable cards of $S$
under the value in use and counting an absent order statistic as zero,

$$
\pi_1=\max\bigl(N_B(b_B),\ \max v_1\text{ over }Q\setminus\mathrm{Top}_{r_1}(S)\bigr),
\qquad
\pi_j=\text{the }j\text{-th largest }v_j\text{ over }Q\setminus\mathrm{Top}_{r_j}(S)\quad(j\ge2).
$$

Use $K\ge1$ purchases, where $K\ge2$ requires that any $K$ cards of $Q$ are jointly
payable from $B$'s current tokens:
$G_K\le g_B$ in the [joint purchase budget](purchase-turn-bounds.md#joint-purchase-budget).
Put $\Pi_B(u)=P_B+\sum_{j\le K,\ u_j\le u}\pi_j$ and let $F_p(u)$ count the prover's
primary actions at offsets up to $u$.

**Race refutation.** If, at every closing offset $u<W$ up to and including the first one
with $\Pi_B(u)\ge15$ (every closing offset when none qualifies),

$$
U\bigl(F_p(u)\bigr)<\max\bigl(M,\Pi_B(u)\bigr),
$$

then the prover cannot force a win within the horizon. When $\Pi_B$ never reaches 15 the
condition reduces to $U(F)<M$, the envelope's own test. Equality is not enough: equal
prestige can still win on fewer purchased cards. Keeping $M$ as the bar while stopping
at the guaranteed trigger gives only a policy deadline, which is weaker.

**Forced removal.** Let the prover act at a MAIN decision with no other primary before
$u_1$, so $r_1=1$, and let $a$ be the largest $v_1$ over $Q$. If the race refutation holds
with $K=1$ and $\pi_1=\max(N_B(b_B),a)$, then every prover primary after which a card of
value $a$ remains in $Q$ leaves no forced win. Only buying or reserving the unique such
card can remain; with two or more, or one in $R$, the race already refutes the decision.

The premises are those of the dead-first bound, plus the prover's unrestricted policy;
a restricted prover's failure refutes only its restricted game.
[Proof](sure-win-proofs.md#opponent-purchase-race).

## Final-turn catch-up and tie breaking

Assume the current actor $a$ closes an already-triggered round and this turn ends
ordinarily. In a capped variant, this requires a remaining completed turn and ordinary
ending to take precedence over a simultaneous cap. Other players' score pairs
(prestige and purchased count) are fixed.
Use the [official terminal ordering](splendor-official-rules.md): greater prestige,
then fewer purchased cards. Write $x\preceq y$ when score pair $y$ is at least as good.

### Coupled terminal-score envelope

Let $N(b)$ be the maximum prestige of a remaining noble eligible with bonuses $b$,
zero if none. Let $C$ include every currently affordable market or reserved card in
any supported world, including zero-prestige cards and concealed reserve identities.
For actor prestige $P_a$, purchased count $m_a$ and bonuses $b_a$, define

$$
E_a=\{(P_a+N(b_a),m_a)\}
\cup\{(P_a+p_c+N(b_a+e_{\mathrm{bonus}(c)}),m_a+1):c\in C\},
\qquad U_a=\max_{\preceq} E_a.
$$

If the primary action is spent, use only the first pair. Let $\mathcal R_a$ be the
set of actor score pairs attainable by legal completions in the supported worlds.
Let $A=\max(\{0\}\cup\{p_c:c\in C\})$ and let $B$ be the largest remaining noble
prestige whose total bonus deficit is at most one (zero if none). After the primary,
use $A=0$ and only zero-deficit nobles for $B$.

**Admissibility and refinement.**

$$
\max_{\preceq}\mathcal R_a\ \preceq\ U_a\ \preceq\ (P_a+A+B,m_a).
$$

The coupled relaxation is therefore no weaker than independently maximizing card
and noble gains. It can be strictly tighter when those maxima are incompatible, or
when reaching the same prestige necessarily pays the extra purchase's tie-break cost.
The no-purchase pair need not correspond to a legal choice; retaining it and extra
concealed identities is conservative. Do not assume $U_a\in\mathcal R_a$.

**Safe inference.** A nonacting prover strictly above $U_a$ and every other fixed seat
wins every continuation. An acting prover whose $U_a$ is no better than some fixed
opponent cannot be sole winner. The converse is invalid: exceeding opponents with an
upper bound supplies neither an attainable outcome nor an observation-based policy.

[Proof](sure-win-proofs.md#coupled-terminal-score-envelope).


## Primary references

- [Official rules](splendor-official-rules.md#primary-sources).
- K. Chatterjee, L. Doyen, T. A. Henzinger, *A Survey of Partial-Observation Stochastic
  Parity Games*, Formal Methods in System Design 43, 268–284:
  [record and manuscript](https://research-explorer.ista.ac.at/record/3128).
  Sure winning, not almost-sure winning, is the relevant objective.
- A. Nagai, *Df-pn Algorithm for Searching AND/OR Trees and Its Applications*, doctoral
  dissertation, University of Tokyo, 2002:
  [university abstract](https://gakui.dl.itc.u-tokyo.ac.jp/cgi-bin/gazo.cgi?no=116829).
