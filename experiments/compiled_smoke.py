"""Generate local fixtures and compare every compiled prefix to configuration DP.

These publication checks are separate from the archived timing fixtures. No
downloads or pre-existing runtime directories are required. Author: Ravi.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import subprocess

import numpy as np


def oracle_module():
    path = Path(__file__).resolve().parents[1] / "tests/test_inference.py"
    spec = importlib.util.spec_from_file_location("configuration_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(seed, world, keys):
    rng = np.random.default_rng(seed)
    ids = (rng.integers(0, 7, 48) if world == 0 else
           np.array([0] * 12 + [1] * 10 + [0, 2, 1, 3] * 6) if world == 1 else
           np.arange(24) if world == 2 else np.array([0, 1, 0, 1]))
    tables = rng.random((len(ids), len(keys), 2, 2)) * .1
    if world == 1:
        tables[:, keys.index("g0"), 0, :] = 0  # singular off-match operators
    if world == 3:
        tables.fill(0)
        tables[:, keys.index("z0")] = np.eye(2)
        tables[0, keys.index("zA")] = np.eye(2)
        tables[:, keys.index("a0")] = np.eye(2)
        tables[:, keys.index("a1")] = np.eye(2)
        tables[1, keys.index("aD0")] = 2.0 ** -60 * np.eye(2)
        for key in ("g0", "g1", "g2"):
            tables[:, keys.index(key)] = np.eye(2)
    return ids.astype("<u4"), tables.astype("<f8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    oracle = oracle_module()
    records = []
    for seed in (23701, 23713, 23721, 23739):
        for world in range(4):
            ids, tables = fixture(seed, world, oracle.KEYS)
            path = args.output / f"check-{seed}-{world}.bin"
            path.write_bytes(struct.pack("<4sIII", b"BND1", 2, int(ids.max()) + 1, len(ids))
                             + ids.tobytes() + tables.tobytes())
            algebra = oracle.NumpyAlgebra()
            state = {(None, None): np.array([1., 0.])}
            expected = []
            for identifier, matrices in zip(ids, tables):
                event = dict(zip(oracle.KEYS, matrices))
                state = oracle.reference_step(state, int(identifier), event, algebra, 2)
                expected.append(np.concatenate(oracle.phase_totals(state, algebra, 2)))
            for method in ("stream_owner", "stream_explicit", "time_owner", "flat_lazy"):
                process = subprocess.run([str(binary), method, str(path), "--trace"],
                                         capture_output=True, text=True, timeout=60, check=True)
                rows = [json.loads(line) for line in process.stdout.splitlines()]
                actual = np.array([row["totals"] for row in rows[:-1]])
                np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=1e-300)
                records.append(dict(seed=seed, world=world, method=method,
                                    prefixes=len(ids), all_prefixes_match=True,
                                    fixture_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    report = dict(checks=records, comparisons=len(records),
                  unique_fixtures=16, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  scope="Generated publication conformance checks; not original timing fixtures")
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("comparisons", "unique_fixtures", "scope")}))


if __name__ == "__main__":
    main()
