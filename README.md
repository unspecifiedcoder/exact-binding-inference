# Exact binding inference

A CPU research prototype for summing latent paths in a restricted two-register weighted program. The input contains identifiers and small transition matrices. The evaluator maintains the total weight of every possible pair of bound identifiers without explicitly updating every pair on each event.

The implementation groups pairs by their most recently read endpoint. Persistent trees hold each pair together with a dormant endpoint's one-register state; an outer lazy tree updates inactive owners. This exploits access locality while avoiding subtraction and matrix inverses. The model supports bind-once registers and phase-dependent **joint** reset. Independent register overwrite is unsupported.

**Status:** implemented and tested; a new research contribution has not been established. The follow-up audit classifies this as a specialized construction from established techniques. No identical published evaluator was identified in the bounded comparison; that is insufficient evidence of novelty. See [the design](DESIGN.txt), [the prior-work audit](docs/prior-work.md), [the derivation](docs/evaluator-derivation.md) and [the explicit delta mapping](docs/fivm-mapping.md).

## Run locally

Linux or WSL, Python 3.11+, and a C++20 compiler. The recorded environment was Python 3.12.3, NumPy 2.2.6, PyTorch 2.7.0+cpu and GCC 13.3.0. A GPU or model API is not needed.

```sh
git clone https://github.com/unspecifiedcoder/exact-binding-inference.git
cd exact-binding-inference
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.0
python -m pip install numpy==2.2.6
python -m pip install --no-deps -e .
python -m unittest discover -s tests -v

mkdir -p results/bin
g++ -std=c++20 -O3 -ffp-contract=off -DSTATE_DIM=2 cpp/stream.cpp -o results/bin/stream
python experiments/compiled_smoke.py --binary results/bin/stream --output results/smoke
```

The compiled check generates its own fixtures and compares **every prefix** against the independent configuration DP. The Python tests also check joint reset, normalization, gradients, renaming invariance, sampling controls and observation causality. The C++ fixture format has no reset branch and the compiled engine is forward-only.

For the learning runs, storage experiment and original timing record, see [reproduction commands](docs/reproduction.md). Training is clock-limited: a rerun can select a different update count on a different host. The protocols, seeds and recorded results are included; datasets and checkpoints are generated outside version control.

## What the experiments show

The [7 December report](reports/2026-12-07/README.md) includes per-run measurements, failures and comparison limits.

| Check | Recorded result | Scope |
| --- | --- | --- |
| Python conformance | 13 tests passed | Configuration DP, gradients and learning controls |
| Compiled conformance | 64 comparisons passed | 16 fixtures × 4 implementations, every prefix |
| Locality-heavy synthetic sequence | 6.61× faster than flat baseline | V=1,024, T=65,536; median of 3 reused-case runs |
| High-rank sequence | 2.21× slower than flat baseline | Loss case retained |
| Large-case process memory | 3.28× the flat baseline | Includes input fixture and executable |
| Fixed-eight-name storage curve | About 3.5 MiB through 262,144 events | One run/cell, no input buffer or AD tape |
| Learning pilot | No established training advantage | 21 fits; Python owner method much slower than dense |

The C++ implementation was also slightly slower than the earlier time-history implementation on the large locality-heavy case. Six public identifier-order windows gave 1.12–2.04× speedups over the flat method, with **synthetic weights**. These are kernel timings, not forecasting or language-model results. The host was not dedicated to benchmarking.

The learning task supplies a known latent model class and uniform pair prior. It learns transition/emission parameters, not a binding policy. Binding inflow and reset are inactive in that experiment. Small sampling approximations performed close to dense exact training, and the generic GRU is a limited, structure-mismatched comparator. This pilot does not establish a need for the new evaluator or a general AI-memory capability.

## Code map

- `src/exact_bindings/engine.py`: online evaluator and pair readout.
- `src/exact_bindings/trees.py`: persistent inner trees and lazy owner forest.
- `src/exact_bindings/learning.py`: latent likelihoods, sampling and GRU baseline.
- `src/exact_bindings/data.py`: synthetic episodes and disjoint identifier splits.
- `tests/test_inference.py`: independent DP and numerical/causality controls.
- `cpp/stream.cpp`: streaming C++ port; `reference.cpp`: earlier comparison code.
- `experiments/`: registered protocols and experiment drivers.
- `reports/2026-12-07/`: numeric evidence and its interpretation.

Ravi
