# Tier draws: variance and hidden reserves

## One real draw and a random shortlist

To estimate a move's expected payoff, how much of the benefit of evaluating every possible refill or blind draw can a single extra card recover?

Fix the move **before** the draw. Condition on the history and hidden reserve allocation, not on the shuffled order of the remaining tier. Let $P$ be its physical deck of $N\ge2$ cards, $C$ its uniform next card, and $Y$ a seat's bounded payoff under fixed continuation policies. The policies see only their seats' observations. Fix a score $g(c)$ for each possible draw and a coefficient $\beta$ before observing $C$.

Form $S$ from $C$ and $K-1$ distinct cards sampled uniformly from $P\setminus\{C\}$, $2\le K\le N$. These extra cards are hypothetical: conditional on $C$, sample them independently of subsequent play. Do **not** use the actual next cards of the shuffled deck. Write $\bar g_S=K^{-1}\sum_{c\in S}g(c)$ and $Y_K=Y-\beta(g(C)-\bar g_S)$. Then, under the conditioning above,

$$
E[Y_K]=E[Y],\qquad
\operatorname{Var}(Y)-\operatorname{Var}(Y_K)
=\frac{N(K-1)}{K(N-1)}\left[2\beta\operatorname{Cov}(Y,g(C))-\beta^2\operatorname{Var}(g(C))\right].
$$

The bracket is the **signed** gain using the entire deck. One extra card recovers $N/[2(N-1)]$ of that gain, not half the payoff variance. A bad score can increase variance. With $g(c)=E[Y\mid C=c]$ and $\beta=1$, the full-deck gain is exactly the between-card variance $\operatorname{Var}(E[Y\mid C])$; even perfect card scores cannot remove within-card uncertainty.

- **Comparing moves.** Two payments for one market card, or two moves drawing from the same physical tier, can share $C$ and $S$. Use $Y=Y_a-Y_b$ and $g=g_a-g_b$: any common card effect cancels. Continue each branch with only $C$ removed. A public refill and a blind reserve may share a card in the comparison, but the opponent sees it only in the public branch. Different tiers do not share a card identity.
- **Successive draws.** On a bounded horizon, center a fresh shortlist score at each eligible draw, using only pre-draw history to choose the table and coefficient. Subtracting the sum of these corrections preserves the root expectation. The corrections are pairwise uncorrelated along one branch; this does not remove covariance between two branches.

[Proof of the shortlist identity and its extensions](tier-draw-proofs.md#shortlist-identity).

## Refill bounds without a hidden-reserve posterior

From one seat's observation, let $U$ be the $n$ unknown cards of a tier: the $d>0$ physical deck cards and $h=n-d$ concealed cards across the other seats. For **any** belief on feasible concealed allocations, let $r_c$ be the probability that $c$ is in a concealed reserve. Assume that, conditional on the allocation, the remaining deck order is uniform. The probability of drawing $c$ next is $(1-r_c)/d$, not necessarily $1/n$.

For a fixed draw score or same-tier move gap $f(c)$ that does **not** also depend on the concealed allocation, sort its values on $U$ as $f_{(1)}\le\dots\le f_{(n)}$. Then

$$
L=\frac1d\sum_{i=1}^{d}f_{(i)}\ \le\ E[f(C)]\ \le\ \frac1d\sum_{i=n-d+1}^{n} f_{(i)}.
$$

Both bounds are sharp if every $h$-subset is a feasible concealed set. Thus $L>0$ certifies the sign **of the table's gap** regardless of the posterior. An opponent may act differently depending on the reserved cards. To certify a *payoff* ranking via this bound, a sufficient condition is a uniform error at most $\epsilon$ between $f(c)$ and the conditional expected payoff gap for **every feasible allocation and draw**, with $L>\epsilon$. An average prediction error is not such a bound.

[Proof of the posterior bounds](tier-draw-proofs.md#hidden-reserve-bounds).
