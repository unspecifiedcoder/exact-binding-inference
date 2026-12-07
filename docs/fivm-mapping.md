# Explicit mapping to a delta view

Ravi · 7 December 2026

This is a reduction attempt, not a separation theorem. [F-IVM](https://arxiv.org/html/2303.08583), §§3–6, already provides ring-valued relations, delta propagation and factored updates; §8.4 discusses matrix-chain maintenance. It cannot be dismissed merely because this evaluator uses noncommuting matrices.

Let the relation `P(a,b)` carry the m-vector pair state for `a != b`, with one-register relations `A(a)`, `B(b)` and a singleton current-name selector `X(z)=[z=x]`. Vectors can be embedded as a column of square matrix payloads so all operations are in a matrix ring. The exact current-event delta over the off-diagonal is:

```
ΔP(a,b) = (g0-I) P(a,b)
        + X(a) ((g1-g0) P(a,b) + bD0 B(b))
        + X(b) ((g2-g0) P(a,b) + aD0 A(a)).
```

Because `a != b`, the last two branches never overlap. Expanding the three cases reproduces the implemented recurrence. This is an algebraic delta encoding with signed payloads. It establishes that the operation is expressible using established annotated-relation operations; it does not give our evaluator a new expressive capability.

Maintaining the total `Σ_ab P(a,b)` requires old total, selected row/column sums, and selected-excluded one-register sums. The difficulty is maintaining those row/column sums for **future arbitrary selections** after a long sequence of state-dependent row/column changes. A factorization of one incoming delta is not automatically a constant-size factorization of the accumulated pair state. Supplying a persistent companion tree as a custom payload does not resolve priority: it simply hides the candidate data structure inside that payload.

No operation-preserving mapping was obtained from the published F-IVM view construction alone to an update cost depending on `Σrho_t`, with nonnegative subtraction-free arithmetic and no retained time-product history. Equally, this audit proves **no lower bound** for F-IVM or its extensions. A costlier straightforward materialization is not evidence that a better instantiation cannot exist.

The constructive route we do have is the ordinary lazy linear action plus persistent trees described in [the evaluator derivation](evaluator-derivation.md). Its residual specialized observation is that endpoint ownership makes the copied single-register vector current throughout a pair's dormancy. Whether that observation/combination is previously published remains unresolved. The conservative classification is a specialized construction from established tools, without a demonstrated new research technique.
