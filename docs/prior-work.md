# Prior-work audit and claim boundary

Ravi · 7 December 2026

The result being investigated is a subtraction-free evaluator for a restricted two-register recurrence. Its proposed operation count is `O((T + Σρ_t) m³ log(1+V))`, where `ρ_t` counts distinct identifiers read since the previous occurrence of the current identifier (zero on its first occurrence). This is a unit-cost algebraic bound under stated invariants, **not an established new theorem**. It has no better worst-case exponent than explicit-pair evaluation when recency distances are large. A complete written proof and an exhaustive priority search are outstanding.

The candidate combination assigns pairs to their most recently read endpoint, carries a dormant endpoint's companion vector, clones a global single-register tree on first read, and lazily updates the remaining owners. Each individual tool is established. The central question is whether this exact recurrence and access-sensitive combination already follow from another published evaluator.

## Closest methods examined

| Work | Relevant existing capability | Remaining distinction or uncertainty |
| --- | --- | --- |
| [Orbit-finite-dimensional vector spaces and weighted register automata](https://arxiv.org/html/2104.02438), §§3,5 | Weighted computation over identifiers and nominal state spaces | The model family is prior work. This project investigates online evaluation for a restricted recurrence, not a new automaton class. |
| [Register Set Automata](https://arxiv.org/html/2205.12114v5), §5, §5.1.2, §6.3 | Set-valued aggregation of possible register contents; locality through state-specific register copies; copy-free membership bound | Its determinization checks for lost tuple correlations. Our evaluator retains weighted ordered-pair correlations. This difference does not rule out a weighted extension or establish novelty. |
| [F-IVM](https://arxiv.org/html/2303.08583), §§4–6,8.4 | Factorized views and updates; ring abstraction, including noncommutative matrix computation | Noncommutativity and factorization are already supported. No derivation of the companion/owner invariant and the stated recency bound was established in this audit. That is an incomplete reduction search, not a separation theorem. |
| [Conjunctive Queries with Theta Joins Under Updates](https://arxiv.org/html/1905.09848), §§4–5 (limited inspection) | Generalized join trees and Dynamic Yannakakis for equality/inequality queries | A dynamically updated joint with ordered matrix payloads needs a concrete encoding and cost accounting. This comparison remains incomplete. |
| [DABA](https://arxiv.org/html/2009.13768), §§2,5 | Aggregation without inverses for noncommutative FIFO operations | FIFO aggregation is an established primitive; it does not by itself provide identifier-pair migration. |
| [Symbolic Register Transducers / Wayeb](https://arxiv.org/html/2407.02884), §6, and [PCEA](https://arxiv.org/html/2408.01652), §5 | Register-based event processing and equality-based complex-event evaluation | These have different output/ambiguity conditions. No claim of expressiveness superiority or universal runtime dominance is justified. |
| [Semiring IVM](https://arxiv.org/html/2606.07795), §5, and [annotated CROWN](https://arxiv.org/html/2607.23881), §§1.1,5 | Maintaining annotated query aggregates | Positive weighted aggregation is established. The mapping to this recursive pair recurrence was not completed. |

Reading depth matters. This is a bounded methods audit, not a full survey. The body of [Register Automata with Permutations](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.MFCS.2025.14) and the full [Optimal Run Problem for Weighted Register Automata](https://nagoya.repo.nii.ac.jp/record/2001421/files/main-1101.pdf) remain unchecked; the latter PDF fetch failed. Recency automata and dynamic counting with disequalities also need further review. These gaps prevent a priority claim.

## Independent challenge

The requested Claude review used the actual subscription CLI, with reported model IDs `claude-fable-5-2` and `claude-haiku-5-5`. Its visible verdict was “plausible unverified algorithmic contribution, narrow and at the routine end of that category.” It reconstructed the evaluator from standard block-triangular lazy operators, recency ownership and persistent cloning. It did not execute the implementation, did not re-read every earlier source, and accessed papers through summarized fetches. This is critical feedback, not peer review or proof of correctness. The full visible review is retained in the local evidence bundle; it is not listed as code authorship.

The challenge identified three proof obligations: single live ownership of every pair, equality of dormant companion states across shared/cloned trees, and correct propagation of pending outer operators into persistent inner roots. Live-space accounting must include reclamation. Existing numerical tests exercise these obligations but cannot prove them.

## What can be claimed now

“I implemented a subtraction-free streaming evaluator for a restricted two-register weighted program and compared it with reference dynamic programs and explicit-pair baselines. It combines established techniques in a recency-sensitive design. The tests and measured trade-offs are available; novelty is unverified.”

The timings must retain their loss cases, reused-fixture status and host limitations. “Exact” means algebraically exact inference with floating-point roundoff, not bit-exact real arithmetic. The learning pilot establishes that the supplied latent model can be fitted; it does not establish a training benefit from this evaluator, a general-purpose memory architecture, or product demand.

Do not claim “first,” a proven new algorithm, a new lower bound, a complexity breakthrough, general bounded memory, production readiness or top-company interest. The tested OuMv encoding follows established [dynamic-query hardness](https://arxiv.org/html/1702.06370) and the [OuMv hypothesis](https://arxiv.org/pdf/1511.06773); it is not a new unconditional lower bound.
