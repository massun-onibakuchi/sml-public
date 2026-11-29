# Proofs for [tier draws](tier-draws.md)

## Shortlist identity

Use the conditioning and notation of the [shortlist theorem](tier-draws.md#one-real-draw-and-a-random-shortlist). Write $D=g(C)-\bar g_S$ and $\mu=N^{-1}\sum_{c\in P}g(c)$. Every marked pair $(S,C)$ with $C\in S$ has the same probability, so $C\mid S$ is uniform on $S$. Hence $E[D\mid S]=0$: the correction has mean zero and is orthogonal to $\bar g_S$.

Given $C$, the expected score of each extra card is $(N\mu-g(C))/(N-1)$. Consequently

$$
E[D\mid C]=\frac{K-1}{K}\left(g(C)-\frac{N\mu-g(C)}{N-1}\right)=s_K(g(C)-\mu),\qquad s_K=\frac{N(K-1)}{K(N-1)}.
$$

Conditional independence of the extra cards and $Y$ given $C$ yields $\operatorname{Cov}(Y,D)=s_K\operatorname{Cov}(Y,g(C))$. Orthogonality gives $E[D^2]=E[Dg(C)]=s_K\operatorname{Var}(g(C))$. Expanding $\operatorname{Var}(Y-\beta D)$ gives the stated gain. For $g(C)=E[Y\mid C]$, conditioning gives $\operatorname{Cov}(Y,g(C))=\operatorname{Var}(g(C))$.

With two moves, the shared physical draw is uniform under either move. Conditional independence of the extra cards from **both** continuations permits the same calculation on the difference. For successive draws, let $A_t=\beta_t D_t$ (zero when ineligible), and include earlier corrections in the pre-draw history $F_t$. Then $E[A_t\mid F_t]=0$; for $i<t$, $A_i$ is already known, so $E[A_i A_t]=0$. On a bounded horizon summing preserves mean zero.

## Hidden-reserve bounds

For the [posterior bounds](tier-draws.md#refill-bounds-without-a-hidden-reserve-posterior), condition on the concealed set $H$. The physical deck is $U\setminus H$, so $P(C=c\mid H)=\mathbf1_{c\notin H}/d$. Averaging over $H$ gives $(1-r_c)/d$.

The conditional mean of $f(C)$ is the average of exactly $d$ entries of the same table for every possible $H$. Its minimum cannot be below the average of the bottom $d$ entries; its maximum cannot exceed the average of the top $d$. Mixing over $H$ preserves both inequalities. Concentrating the belief on the complement of an extremal $d$-set attains the corresponding endpoint whenever that complement is feasible. If the conditional true gap is everywhere at least $f(c)-\epsilon$, averaging the inequality gives a true gap of at least $L-\epsilon$.
