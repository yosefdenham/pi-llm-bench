"""Compare the CPU-only and OpenBLAS builds, model by model.

Reads the paired runs written by scripts/run_blas_compare.sh. Prompt
processing and token generation are reported separately and never averaged
together, because they have different bottlenecks.

Usage:
    python compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

import parse

BLAS_DIR = Path(__file__).resolve().parent / "data" / "raw" / "blas"


def load(path: Path, want_blas: bool) -> dict:
    """Load one run as {test: Measurement}, checking it used the right build."""
    text = path.read_text()
    for record in json.loads(text):
        if ("BLAS" in record["backends"]) != want_blas:
            raise SystemExit(f"{path.name}: unexpected backend {record['backends']!r}")
    return {m.test: m for m in parse.parse_output(text)}


def percent_change(cpu: float, blas: float) -> float:
    """Positive means OpenBLAS is faster."""
    return (blas - cpu) / cpu * 100


def load_pairs() -> list:
    """Every model with both runs, as (cpu, openblas) pairs of {test: Measurement}."""
    pairs = []
    for cpu_path in sorted(BLAS_DIR.glob("*.cpu.json")):
        blas_path = cpu_path.with_name(cpu_path.name.replace(".cpu.", ".openblas."))
        if not blas_path.exists():
            print(f"skipping {cpu_path.name}: no OpenBLAS run")
            continue
        cpu, blas = load(cpu_path, False), load(blas_path, True)
        for test in cpu:
            if cpu[test].build_commit != blas[test].build_commit:
                raise SystemExit(f"{cpu_path.name}: builds differ in source commit")
        pairs.append((cpu, blas))
    if not pairs:
        raise SystemExit(f"no paired runs in {BLAS_DIR}")
    return pairs


def main():
    pairs = load_pairs()

    for test, title in (("pp512", "Prompt processing"), ("tg128", "Token generation")):
        print(f"\n{title} ({test}, median tokens/s, 4 threads)")
        print(f"  {'model':<36}{'cpu-only':>10}{'openblas':>10}{'change':>10}")
        for cpu, blas in pairs:
            a, b = cpu[test], blas[test]
            change = percent_change(a.tps_median, b.tps_median)
            print(f"  {a.model_stem:<36}{a.tps_median:>10.2f}"
                  f"{b.tps_median:>10.2f}{change:>+9.1f}%")


if __name__ == "__main__":
    main()
