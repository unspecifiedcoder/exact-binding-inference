#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python3}"
CHECK_OUTPUT="${CHECK_OUTPUT:-$PWD/results/check}"
mkdir -p "$CHECK_OUTPUT"
"$PYTHON" -m unittest discover -s tests -v
g++ -std=c++20 -O3 -ffp-contract=off -DSTATE_DIM=2 cpp/stream.cpp -o "$CHECK_OUTPUT/stream"
"$PYTHON" experiments/compiled_smoke.py --binary "$CHECK_OUTPUT/stream" --output "$CHECK_OUTPUT/smoke"
