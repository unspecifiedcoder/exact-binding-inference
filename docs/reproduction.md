# Reproducing the experiments

Run commands from the repository root in Linux/WSL, after installing the CPU dependencies in the README. Use a fresh output directory for a new training run. Do not run timing experiments alongside training.

## Correctness

```sh
python -m unittest discover -s tests -v
mkdir -p results/bin
g++ -std=c++20 -O3 -ffp-contract=off -DSTATE_DIM=2 cpp/stream.cpp -o results/bin/stream
python experiments/compiled_smoke.py --binary results/bin/stream --output results/smoke
```

The self-contained smoke driver was added while preparing the repository for publication. Its fixtures are separate from the original 64 compiled comparisons in the archived report. It includes random, singular, repeated-name, all-new-name and small-mass cases. It is a correctness check, not a timing benchmark.

## Learning pilot

```sh
OUT="$PWD/results/learning"
python -m exact_bindings.experiment develop --protocol experiments/learning-protocol.json --output "${OUT}-development"
python -m exact_bindings.experiment train --protocol experiments/learning-protocol.json --output "$OUT"
python experiments/neural_controls.py --protocol experiments/neural-control-protocol.json --output "$OUT"
python -m exact_bindings.experiment evaluate --protocol experiments/learning-protocol.json --output "$OUT"
python experiments/evaluate_neural_controls.py --output "$OUT"
python experiments/optimizer_control.py --output "$OUT"
python experiments/replay_checkpoint.py --run "$OUT" --method rb_stratified_16 --seed 23213
python experiments/posthoc_diagnostics.py --output "$OUT"
```

The primary protocol fits five methods at three seeds, 30 active seconds per fit. The two additional GRU configurations add six fits, for roughly 630 active CPU seconds plus validation, serialization and setup. Checkpoint selection uses development NLL; held-out evaluation follows training of all configurations. The additional controls were registered from development behavior before the original held-out evaluation. They are now part of the published protocol, not fresh confirmatory work.

The 64 held-out episodes per regime are reused across the three fit seeds. Generated identifier sets are disjoint across episodes and splits. WIDE changes both capacity and the initial full-sweep fraction. There is no trained fixed-vocabulary ID embedding. Data generation seeds are fixed, but a clock-limited run need not reproduce the original update counts or scores. Replay reproduces a selected checkpoint by its recorded update count within the recorded runtime; it is not a cross-version bitwise guarantee.

## Fixed-capacity storage curve

```sh
g++ -std=c++20 -O3 -ffp-contract=off -DSTATE_DIM=2 cpp/state_curve.cpp -o results/bin/state-curve
python experiments/state_curve.py --binary results/bin/state-curve --output results/memory-curve
```

This generates only the current event, keeps V=8 fixed, and compares the streaming and older time-history implementations. It reports Linux VmHWM and peak live inner nodes. It excludes AD and exact-arithmetic bit growth. The original experiment used one run per cell; it is not a statistically characterized memory benchmark.

## Original compiled timing record

`reports/2026-12-07/evidence/compiled/results.json` contains the original 81 runs, including every measured loss. The exact timed source is `cpp/stream-benchmark-v1.cpp`. `stream.cpp` adds an include guard for `state_curve.cpp`; the class definitions are identical.

```sh
g++ -std=c++20 -O3 -ffp-contract=off -DSTATE_DIM=2 cpp/stream-benchmark-v1.cpp -o results/bin/measured-stream
```

The original driver `experiments/compiled_check.py` takes a directory of BND1 fixtures. The original public-data fixtures are not distributed: their raw-data redistribution license was not established. Their provenance and hashes are retained in `reports/2026-12-07/fixture-provenance.json`. Thus a fresh clone can reproduce the self-contained correctness and storage checks and the full synthetic learning experiment, but **cannot reproduce all nine original timing cases from the repository alone**. Do not silently replace these fixtures and call the resulting timings a reproduction. The archived measurements are reused-case engineering comparisons, not an untouched benchmark.

BND1 stores a 16-byte `<4sIII` header (magic, control dimension, name count, event count), followed by little-endian uint32 identifiers and float64 matrices of shape `(T,17,m,m)` in `engine.KEYS` order. It does not encode joint reset. Parsing is excluded from the timed interval for all methods; process RSS still includes the fixture.

## Archived evidence

Numeric records were copied from the completed local run. Public copies replace local machine paths with relative artifact references; the numeric measurements, seeds, hashes and timestamps are preserved. `SHA256SUMS.json` covers the published evidence files. `source-manifest.json` identifies the frozen Python training source. Machine-specific archive assembly helpers remain in the original local archive; they are not required by the portable commands above.
