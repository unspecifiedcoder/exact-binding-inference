# Derivation from standard data structures

Ravi · 7 December 2026

This note makes the implementation's remaining candidate contribution precise. It is a derivation and invariant argument, not a claim of priority, a peer-reviewed theorem or a proof about floating-point error. The construction specializes established lazy linear actions, persistence and last-access ordering to a restricted pair recurrence.

## The recurrence being implemented

Let `P_ab` be an m-vector of weights for distinct bound names a,b, and `A_a`, `B_b` the corresponding one-register phases. On reading x, the old-to-new distinct-pair updates are:

```
P'_ab = g0 P_ab                         if a != x and b != x
P'_xb = g1 P_xb + bD0 B_b               if b != x
P'_ax = g2 P_ax + aD0 A_a               if a != x
```

Every matrix on the right belongs to the current event. Off-current single-register vectors evolve as `A'_a=a0 A_a`, `B'_b=b0 B_b`. The same-name phase D and the unbound phase Z are maintained separately. Register binding happens only on the current identifier. Joint reset can send pre-step phase aggregates to Z; it cannot create A/B mass at an unread name. Independent overwrite would violate this restriction.

The remaining current-name updates are `A'_x=a1 A_x+zA Z`, `B'_x=b1 B_x+zB Z`, and `D'_x=d1 D_x+aD1 A_x+bD1 B_x+zD Z`. Off-current diagonal vectors receive `D'_a=d0 D_a`. Without reset, `Z'=z0 Z`; with reset, add `rZ Z+rA ΣA+rB ΣB+rD ΣD+rP ΣP`, all from pre-step values. Thus each auxiliary branch uses only point values and a constant number of aggregate roots. No auxiliary branch requires a hidden scan across owners.

The desired output is the sum over configurations at each prefix and optional point-pair queries. It is not the explicit output of all V² pairs.

## What follows directly from known machinery

For a row leaf, set `v=[P_xy; B_y]`. Then one event at x applies

```
           [ g1   bD0 ]
v' = L v,  [  0    b0 ] = L.
```

This is an ordinary linear action on an additive vector monoid. It obeys `L(u+v)=Lu+Lv`; successive tags compose in their original order. Singular matrices are allowed and no inverse is needed. The [standard lazy-segment-tree interface](https://atcoder.github.io/ac-library/production/document_en/lazysegtree.html) already specifies exactly these algebraic requirements. The column uses the analogous block matrix with `g2,aD0,a0`. This block lifting is not a new algorithmic technique.

A fixed-universe binary tree stores the sum and a pending tag at each node. Changing a leaf pushes tags on the path, copies that path, and recomputes ancestor sums. A snapshot is a root reference. This is standard path-copying persistence, not a new cloning primitive; see [Driscoll, Sarnak, Sleator and Tarjan](https://www.cs.cmu.edu/~sleator/papers/making-data-structures-persistent.pdf), §2 for the path-copying technique. Rectangular lifts can also be expressed with fixed 2m-dimensional padding, so changing the vector dimension is not an essential new capability.

Last-occurrence ordering is established in [Benedikt, Ley and Puppis](https://www.cs.ox.ac.uk/files/3922/amw-main.pdf), §2.1, and the LAR policy is explicit in [Balachander et al.](https://drops.dagstuhl.de/storage/00lipics/lipics-vol345-mfcs2025/html/LIPIcs.MFCS.2025.14/LIPIcs.MFCS.2025.14.html), §5, Example 23. Those papers do not thereby establish this weighted evaluator, but recency itself cannot be claimed as our invention.

## The specialized invariant

For each distinct unordered pair {a,b}, choose its most recently read endpoint as owner. Store both ordered masses only at that owner: owner x has row leaf y `[P_xy;B_y]` and column leaf y `[P_yx;A_y]`. In the other endpoint's trees, the **entire** corresponding leaf is zero, including its companion.

Assume this holds before an event x.

1. **Which pairs move.** If x has been read before, the owners that can own its pairs are precisely the distinct names read after the previous x. These are the `rho_t` names. Their x-leaves are removed and both components cleared. Their pair masses move into x's tree, with current global companions. Other pairs retain their owners. A newly read x has no previous pair mass involving x; it starts from snapshots `[0;B_y]` and `[0;A_y]` of the global single-register trees.
2. **Why the companion is current.** While x owns its pair with y, y has not been read since x. Every intervening event is therefore off-y, and the companion and the global single-register vector undergo the same `b0`/`a0` transforms. On the event where y is read, migration happens before that event's transform, and the companion is refreshed at its new owner. Class-independent joint reset changes Z, not an off-current A/B vector. Thus it does not break this argument.
3. **Why a missing copy stays missing.** Its full leaf is `(0,0)`. Every lazy transform is linear, so it stays `(0,0)`, including under the triangular inflow block. Clearing only pair mass would be wrong: a nonzero companion could recreate the second copy. Pair inflow is enabled only after the leaf is installed at the current owner with a fresh companion.
4. **Why the updates match.** After migration, x owns every pair involving x. Its triangular row/column transforms implement the two special recurrence branches. Remaining owners receive diagonal blocks, implementing the off-x branch. D accounts for equal endpoints and is never part of these pair trees.
5. **Why sharing does not change semantics.** Inner nodes are immutable; a write creates a new path. The represented value of a stored leaf includes all pending inner tags and the owner's pending outer tags, composed in chronological order. Pushing replaces an ancestor tag by its action on children while preserving that represented value and the sum. A point read composes tags along its path; a point replacement path-copies and recomputes sums. Outer retrieval pushes its pending transform into the inner root before extraction. On migration from y to x, y's column mass at x becomes x's row mass at y, and y's row mass at x becomes x's column mass at y; both old leaves are zeroed. Clearing x's outer leaf before the all-owner update, then reinserting the transformed root, excludes x without subtraction. These operations preserve the represented invariant; root sharing never writes into an older version.

These steps establish the representation invariant by induction from the all-unbound initialization, at the algebraic level. They explain correctness of the construction; they do not establish that nobody previously used it. The implementation tests compare actual prefix values and gradients with a separate configuration DP. They are finite tests, not a machine-checked proof of this note.

### Supplied distinct-pair prior

`BindingFilter.distinct_prior` uses a different initialization. It assigns a **virtual initial read order** to every supplied name by calling `_touch` while building the prior. For name i, its row and column contain the uniform pair mass only at earlier names j<i; global A/B/Z and all companions are zero. Hence unique ownership already holds in the virtual order. Subsequent mover counts use that order until actual reads replace it. A name's first physical input occurrence can therefore migrate V−1 partners; the unbound-start convention `rho=0 on first occurrence` must **not** be used for this mode. Its separate setup and subsequent virtual-order stack distances belong in the cost. Arbitrary nonzero A/B priors on otherwise unread names are not covered by the first-read shortcut or this API.

## Cost accounting and a correction to the shorthand bound

For capacity V, let `h=ceil(log2 V)`. Each event performs a constant number of outer-tree paths and inner-tree paths, plus a constant number for each migrated partner. Each path has O(1+h) nodes. Straight matrix composition costs O(m³); vector operations cost O(m²). The resulting **update arithmetic** is

`O((T + Σrho_t) m³ log(1+V))`.

This shorthand excludes initialization. The current Python constructor eagerly allocates O(V) outer arrays of m-vectors, costing O(Vm) time/space, plus zero-tree setup. A complete conservative bound for an initially unbound filter is therefore

`O(Vm + (T + Σrho_t) m³ log(1+V))`.

Q point-pair queries add `O(Q m³ log(1+V))` with the implemented outer pushes. Prefix totals are available from aggregate roots. The supplied uniform distinct-pair prior has a **separate quadratic setup**, bounded by `O(Vm + V² m³ log(1+V))` for this implementation; it is not covered by a first-read O(1) cloning statement.

Each live fixed-universe tree has O(V) reachable nodes, each carrying O(m²) scalar slots. There are O(V) live owner roots plus the global roots, so their union has O(V²m²) slots. This counts only current forward state and assumes dead persistent versions are reclaimed. Reclamation can release many nodes at once; its total cost is charged amortized to created nodes, rather than asserted constant per event. Retaining old roots or a reverse-mode differentiation tape invalidates a stream-length-independent live-space claim. Exact-arithmetic bit growth and caller input buffers are separate.

Identifier-to-slot dictionaries use expected constant-time hashing; costs of hashing/comparing arbitrary identifier representations are separate. The matrix/vector operation bound assumes unit-cost scalar arithmetic. Floating-point underflow can discard positive mass, and overflow/NaN can invalidate the representation; no general numerical-stability theorem follows from the finite conformance tests.

The above cost derivation is specific to the restricted recurrence. It is not an optimality result. Since `rho_t` can be Θ(V), it provides no improved worst-case polynomial exponent in V over the stable explicit-pair lazy row/column baseline. That baseline already avoids a naive V²-cell update per event.

This comparison refers to the implemented `FlatTree`/`Flat` baseline in `cpp/reference.cpp`: it has matrix tags and O(V) pair point updates through a tree each event, giving a conservative O(Vm³ log(1+V)) update bound and O(V²m²) slots. It is not a claim that every possible explicit representation has those costs. The scalar-slot upper bounds do not explain away the measured 3.28× memory overhead of the owner implementation.

## The residual contribution

The implementation assembles a useful invariant and a locality-sensitive evaluation strategy for this restricted recurrence. The remaining potential priority claim is the **specific ownership/companion construction and its access-sensitive accounting**, not lazy tags, persistence, recency, weighted register semantics, or a new model capability. A distinct implementation and a derived bound are insufficient evidence that this combination is a new research algorithm.
