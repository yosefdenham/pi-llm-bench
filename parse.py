"""Turn llama-bench JSON output into typed measurements.

Pure functions only: no file I/O, no subprocess, no clock. Callers read the
text and pass it in, so everything here can be tested against saved fixtures
on any machine.

llama-bench emits one JSON object per test. It does not label the test type,
so the label ("pp512", "tg128") is derived from n_prompt and n_gen here, in
exactly one place.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import PurePath

GIB = 2**30


@dataclass(frozen=True)
class Measurement:
    """One llama-bench test: a model, a thread count, pp or tg, and its rates."""

    model_stem: str        # filename without directory or .gguf
    model_size_bytes: int
    n_threads: int
    test: str              # "pp512" or "tg128"
    samples_ts: tuple      # tokens/s for each repetition
    build_commit: str

    @property
    def tps_median(self) -> float:
        return statistics.median(self.samples_ts)

    @property
    def tps_mean(self) -> float:
        return statistics.mean(self.samples_ts)

    @property
    def size_gib(self) -> float:
        return self.model_size_bytes / GIB


def test_label(n_prompt: int, n_gen: int) -> str:
    """Name a test from its token counts.

    Exactly one of the two must be non-zero. Anything else raises instead of
    guessing: a silently mislabeled row would corrupt the dataset in a way
    nobody notices until the charts are wrong.
    """
    if n_prompt > 0 and n_gen == 0:
        return f"pp{n_prompt}"
    if n_gen > 0 and n_prompt == 0:
        return f"tg{n_gen}"
    raise ValueError(
        f"cannot label test with n_prompt={n_prompt}, n_gen={n_gen}: "
        "exactly one must be non-zero"
    )


def to_measurement(record: dict) -> Measurement:
    """Convert one llama-bench JSON object into a Measurement."""
    samples = record.get("samples_ts") or [record["avg_ts"]]
    return Measurement(
        model_stem=PurePath(record["model_filename"]).name.removesuffix(".gguf"),
        model_size_bytes=int(record["model_size"]),
        n_threads=int(record["n_threads"]),
        test=test_label(int(record["n_prompt"]), int(record["n_gen"])),
        samples_ts=tuple(float(s) for s in samples),
        build_commit=str(record.get("build_commit", "")),
    )


def parse_output(text: str) -> list[Measurement]:
    """Parse the full text of a llama-bench `-o json` run."""
    records = json.loads(text)
    if isinstance(records, dict):
        records = [records]
    return [to_measurement(r) for r in records]
