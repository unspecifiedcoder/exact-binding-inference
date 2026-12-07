# CPU inference and learning pilot

Ravi · 7 December 2026

The implementation agrees with configuration-DP references on the tested cases. The compiled owner method benefits from locality, loses on high-rank access, and uses more memory than the flat baseline on the large case. The learning pilot does **not** establish an advantage from the proposed evaluator. Novelty remains unverified.

## Learning

21 actual fits completed with no recorded training failures. Five primary methods and two additional GRU configurations were each fitted at three seeds. Each configuration received 30 active CPU seconds per seed; the GRU family therefore had 90 seconds of total search per seed. Cold optimizer initialization was unevenly charged (about 1.4–1.6 seconds on the first fit). Validation and serialization were outside the active budget.

Train: 96 synthetic episodes, V=8, L=32. Development: 24 episodes. Held-out: 64 unique worlds per regime, reused across the three fit seeds. Raw 16-bit identifiers are disjoint across all episodes. SAME uses V=8/L=32, LONG V=8/L=96, WIDE V=24/L=96. WIDE also changes the full-sweep fraction, so it is not a pure capacity ablation.

Mean predictive NLL in nats/observation, lower is better. Per-seed and per-world results are in the evidence files.

| Method | SAME | LONG | WIDE |
| --- | ---: | ---: | ---: |
| owner_exact | 0.490036 | 0.519480 | 0.492746 |
| dense_exact | 0.470465 | 0.480393 | 0.484464 |
| rb_stratified_4 | 0.473746 | 0.483029 | 0.485140 |
| rb_stratified_16 | 0.470638 | 0.479642 | 0.486589 |
| gru32 | 0.531153 | 0.581077 | 0.518082 |
| gru8 | 0.544389 | 0.581587 | 0.526275 |
| gru32_regularized | 0.518283 | 0.559325 | 0.506735 |
| gru_family_development_selected | 0.518283 | 0.559325 | 0.506735 |
| teacher | 0.450426 | 0.443521 | 0.462398 |
| bigram | 0.527295 | 0.564549 | 0.531872 |
| query_shuffled_teacher | 0.526849 | 0.611776 | 0.505809 |

The latent models have a supplied uniform distinct-pair prior, known model class and structure-informed sticky initialization. They learn 24 raw transition/emission logits. There are no binding/reset actions in the learning body, so the distinctive companion inflow is inactive. This is parameter learning in a realizable synthetic class, not discovery of binding policies.

At training V=8, N16 stratification enumerates the uniform first-role prior equally: it is a duplicate-exact control. N4 is approximate; the log of its unbiased likelihood estimate and its sampled log-loss gradient are not unbiased for exact NLL. Matched dense/N16 updates differed by at most 1.84e-16 in gradient; a 1,972-update selected checkpoint replay had weight difference 0.0.

The Python owner forward/backward probe took about 0.485 seconds per batch versus 0.00446 seconds for dense, roughly 109× slower. Clock-limited owner fits completed about 55–57 updates versus roughly 6,800–7,100 dense updates. Compiled forward timings cannot establish compiled training throughput: no compiled backward pass exists.

N4/dense differences are small and change sign across fit seeds. Post-hoc world-cluster intervals conditional on the three fixed fits exclude zero on SAME and LONG, but this does not resolve training-seed uncertainty. Do not describe the methods as statistically equivalent or claim a robust sampling disadvantage. Checkpoint curvature diagnostics are not certificates of stationary points.

The GRU receives candidate headers, identifier bits and past observations only. The causality test passed, but this is a data-starved and structure-mismatched baseline. No pointer/attention baseline or training-size curve was run. Its losses do not demonstrate general superiority to neural models.

## Compiled forward timing

81 runs: nine previously used cases × three implementations × three repetitions. Single CPU thread, m=2, float64, GCC 13.3.0, `-std=c++20 -O3 -ffp-contract=off -DSTATE_DIM=2`. Timing includes allocation, forward work, every-prefix readout and destruction; fixture parsing is excluded equally. The Windows/WSL host was not dedicated to benchmarking. Medians of three runs are not confidence intervals.

| Case | Stream seconds | Earlier history seconds | Flat seconds | Flat / stream |
| --- | ---: | ---: | ---: | ---: |
| future-live-22013-256-16384 | 0.173659 | 0.182313 | 1.273163 | 7.331 |
| future-live-22013-1024-65536 | 5.163620 | 4.962003 | 34.128795 | 6.609 |
| time-21913-128-2048-128 | 0.189509 | 0.188757 | 0.085908 | 0.453 |
| wikipedia-held-window-0 | 0.243605 | 0.239841 | 0.340478 | 1.398 |
| wikipedia-held-window-1 | 0.203164 | 0.211702 | 0.304964 | 1.501 |
| wikipedia-held-window-2 | 0.134118 | 0.134816 | 0.273082 | 2.036 |
| mooc-held-window-0 | 0.077313 | 0.073735 | 0.134580 | 1.741 |
| mooc-held-window-1 | 0.107802 | 0.108935 | 0.121632 | 1.128 |
| mooc-held-window-2 | 0.107715 | 0.102004 | 0.121062 | 1.124 |

The high-rank loss is 2.21× relative to flat. On the large locality-heavy case, streaming used 503,916 KiB peak process RSS versus flat 153,748 KiB (3.28×), and was slightly slower than the earlier history implementation. Public windows use real identifier order with synthetic transition weights. They are not trained-model or forecasting results. All 64 original prefix comparisons (16 fixtures × four methods) passed.

## Fixed-V storage

Current-event-only generation, V=8, three synthetic noncommutative tables, no retained input buffer. One run per cell; whole-process peak RSS in KiB:

| Events | Stream KiB | Earlier history KiB | Stream live inner nodes |
| ---: | ---: | ---: | ---: |
| 1,024 | 3,604 | 3,796 | 187 |
| 16,384 | 3,600 | 6,492 | 187 |
| 262,144 | 3,608 | 52,568 | 187 |

About 3.5 MiB versus 51.3 MiB at the last point. Final totals and prefix fingerprints agree. This is evidence at fixed V=8, not a general constant-memory result. The proposed worst-case forward storage is quadratic in V and excludes the AD tape, input buffer and exact-arithmetic bit lengths.

## Evidence and reproduction limits

The numeric JSON records, registered protocols, data/source hashes, selected update counts, post-hoc diagnostics and sample predictions are included. Paths in public copies are replaced with relative artifact references; private application-workflow metadata is omitted. Original local records remain unchanged. Weights and raw public datasets are not distributed.

Publication preparation added a separate self-contained C++ fixture generator: 64 comparisons on 16 newly generated fixtures also passed. These are additional correctness checks, not a rerun of the archived timing experiment. All 13 Python tests passed again. See [commands and the missing-fixture limitation](../../docs/reproduction.md) and [the prior-work audit](../../docs/prior-work.md).

No general AI-memory, novel-algorithm, product-demand or hiring claim follows from this pilot. Fresh held-out worlds and stronger baselines are required for subsequent confirmatory work.
