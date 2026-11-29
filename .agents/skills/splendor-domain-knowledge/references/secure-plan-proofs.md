# Proofs for secure plans and interchangeable draws

Statements and notation: [secure plans](secure-plans.md). Fix any play in which $p$
follows the plan and the claim rule; every other choice and draw is arbitrary.

## Bank floors

$\delta$ is nondecreasing ($\delta(0..5)=0,0,1,2,2,3$, then $\beta-2$). In one turn of
another player a gem pile loses at most one token to a take of distinct colors, or two to
a pair, which needs four in the pile first; reservations remove only gold, payments and
returns only add, and a mid-turn player's remaining cleanup only returns. So a pile
$x\ge\beta$ ends the turn at least $\delta(x)\ge\delta(\beta)$. A plan step changes the pile
by exactly its payment minus its gain. By induction over offsets the floor never exceeds
the pile at a plan turn. $\square$

## Market safety

A face-up card leaves its slot only by being bought or reserved; refills fill vacated slots
only. Suppose $o$ removes $x$ at its $i$-th primary before $t_j$, $i\le m$. A purchase
contradicts $L_o(x)>m$. A reservation needs fewer than three reserves when that primary
starts; $o$ holds three now and frees a slot only by buying a reserve at an earlier primary
$i'\le m-1$, impossible when $m=1$ and contradicting $L_o(r)>m-1$ otherwise, for every
identity a concealed reserve may have. $\square$

## Noble safety

$o$ claims only at the end of its own turn, with deficit zero then, and only purchases add
bonuses, one per primary. With at most $m_o(t_j)$ primaries before $t_j$, a noble with
$D_o(n)>m_o(t_j)$ is never claimable by $o$; with no turn of $o$ before $t_j$, $o$ has no
claim opportunity. Safety at $t_j$ implies safety at every earlier plan turn and
eligibility grows with bonuses, so a noble planned for $t_j$ is never eligible at an earlier
turn without a safe claim: the rule's fallback never takes it. $\square$

## Rival envelope

Map every card $o$ buys at an offset $\le u$ to an item of $C_o(u)$: a card face-up now or a
known reserve to itself; a concealed reserve to its tier's copy; any other card, unknown now,
became visible to $o$ by a refill or $o$'s blind draw. Each turn draws at most one card, and
plan turns not buying a face-up card draw none, so mapping the card to its reveal turn $d$
is injective; $o$ can buy it only at a primary after $d$. Copies dominate in prestige and
release. Cards occupy distinct purchase slots and nobles distinct noble slots, each no
earlier than its release ([noble releases](sure-win-proofs.md#noble-releases)), and the
greedy schedule is exact ([scheduling](sure-win-proofs.md#release-slot-scheduling)). So $o$'s
prestige at the end of offset $u$ is at most $U_o(u)$. $\square$

## Secure plan theorem

No other player or draw changes $p$'s tokens, bonuses, reserves or score, so each
purchase is affordable exactly as the plan computed, and a known reserve leaves only when
$p$ buys it. With the bank floors and market safety every step is legal. A planned noble is
visible (noble safety) and eligible, so the claim rule is legal. $p$'s score after plan turn
$j$ lies in $[S_{\rm lo}(j),S_{\rm hi}(j)]$: beyond the plan it gains only forced claims at
turns without a safe claim, at most one per turn.

The game ends at the first closing at which someone has reached 15; the window excludes
cap-only endings. By $t_{j^*}$ the endgame is triggered, so it ends at some closing
$u_e\le u^*<W$, and every turn of $p$ before is planned. At $u_e$ someone reached 15, so
the premise applies there: $p$'s score is at least $S_{\rm lo}(F_p(u_e))>U_o(u_e)$, at least
every other final score. The strategy is a function of $p$'s observations and buys only
identities known in every world it admits: one strategy for all worlds, replies and draws.
$\square$

## Denial

The same arguments with $o$ in $p$'s place make every step of $o$'s plan legal in every
play and bound $p$'s score by $U_p(u)$. $p$ can win only at a closing $u<W$ where the game
ends, where $o$ has at least $S^o_{\rm lo}(F_o(u))>U_p(u)$; if $o$'s plan forces an ending
first, the theorem makes $o$ the sole winner. Since every primary of $o$ in the window is
planned, this is one strategy of the other players, legal in every compatible world, that
defeats every prover strategy. $\square$

## Horizon-inert cards

Let $\sigma$ exchange $c,c'$ in market slots, reserves and the unknown set; the draw's
successors satisfy $\sigma v_c=v_{c'}$. Releases count own turns from $v$, so by the combined
purchase theorem no player buys $c$ or $c'$ at any primary in the window, wherever they lie.
Inside the window, identities affect legality only through purchase costs, the identities a
concealed purchase may name, and a forced pass (legal when no concealed identity is
affordable); each test is false for $c$ and $c'$ alike and unchanged for other cards. Draws
map outcome $d$ to $\sigma d$; every other effect treats the card as opaque. Final scores,
purchased counts and the horizon cut are unchanged, and observations are renamed by
$\sigma$. A winning observation-based strategy from $v_c$ composed with $\sigma$ wins from
$v_{c'}$, and conversely. Inertness at $v$ persists below the draw within the window.
$\square$
