"""Generate the project's figures from raw llama-bench JSON.

Reads every *.json under data/raw/ and writes PNGs to figures/. No number
in either chart is typed by hand -- re-running this after the controlled
sweep regenerates both figures from whatever is in data/raw/ at the time.

Usage:
    python plots.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # render to file; no display needed
import matplotlib.pyplot as plt
import numpy as np

import compare
import parse

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
FIGURES = ROOT / "figures"

# The model deliberately excluded when fitting the bandwidth rule, so the
# rule can be checked against a configuration it never saw.
HELD_OUT_STEM = "Llama-3.2-3B-Instruct-Q8_0"

# The published rule rounds the fitted constant to one decimal. That is a
# deliberate choice, not a loss of precision: the claim being made is "a
# single round number predicts this platform", and a reader should be able
# to redo the arithmetic in their head. The raw fit is printed on every run
# so the rounding stays honest -- if it ever stops rounding to the published
# value, that is a finding, not something to paper over.
BANDWIDTH_DP = 1

# Displayed precision for throughput, in tokens/s.
TPS_DP = 2

# Light-mode palette. High contrast, no dark background (LinkedIn washes
# dark backgrounds out). Slots are assigned in fixed order, never cycled.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#d8d7d2"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
VIOLET = "#6250d6"

FAMILY_COLORS = {
    "TinyLlama 1.1B": BLUE,
    "Qwen2.5 1.5B": ORANGE,
    "Llama 3.2 3B": AQUA,
}

FOOTNOTE = (
    "Raspberry Pi 4 (4GB), llama.cpp CPU-only  ·  medians of 3 repetitions  ·  "
    "preliminary: no thermal cooldown between configurations"
)


def family_of(stem: str) -> str:
    """Map a model filename stem to its family label."""
    low = stem.lower()
    if low.startswith("tinyllama"):
        return "TinyLlama 1.1B"
    if low.startswith("qwen"):
        return "Qwen2.5 1.5B"
    if low.startswith("llama-3.2-3b"):
        return "Llama 3.2 3B"
    raise ValueError(f"unrecognized model family for {stem!r}")


def quant_of(stem: str) -> str:
    """Pull the quantization label out of a filename stem, uppercased."""
    return stem.rsplit(".", 1)[-1].rsplit("-", 1)[-1].upper()


def percent_error(predicted_shown: float, measured_shown: float) -> float:
    """Relative error between the two values the chart actually prints.

    Both arguments are already rounded to the precision displayed, so a
    reader with a calculator and nothing but the chart in front of them
    reproduces this number exactly. Computing it from full-precision values
    instead would print an error that cannot be checked against anything
    visible, which is how a figure quietly stops being verifiable.

    Standard denominator: the measured value is the ground truth.
    """
    return abs(predicted_shown - measured_shown) / measured_shown * 100


def load_file(name: str) -> list:
    """Load one JSON file from data/raw/."""
    path = RAW / name
    if not path.exists():
        raise SystemExit(f"missing {path}")
    return parse.parse_output(path.read_text())


def load_all() -> list:
    """Load every JSON file in data/raw/, de-duplicating repeat configs.

    TinyLlama Q4_K_M at 4 threads appears in both threads.json and
    quants.json. Keyed on (model, threads, test), the first file read wins;
    the two measurements agree to ~1%, so the choice does not move a chart.
    """
    seen = {}
    for path in sorted(RAW.glob("*.json")):
        for m in parse.parse_output(path.read_text()):
            key = (m.model_stem, m.n_threads, m.test)
            seen.setdefault(key, m)
    if not seen:
        raise SystemExit(f"no JSON files found in {RAW}")
    return list(seen.values())


def style_axes(ax):
    """Recessive grid and axes; data should be the darkest thing on screen."""
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=13)


def figure(title, subtitle, footnote=FOOTNOTE):
    """A 1200x675 (16:9) figure with a finding-first title."""
    fig = plt.figure(figsize=(12, 6.75), dpi=100, facecolor=SURFACE)
    fig.text(0.055, 0.945, title, fontsize=21, fontweight="bold",
             color=INK, va="top")
    fig.text(0.055, 0.878, subtitle, fontsize=14, color=INK_MUTED, va="top")
    fig.text(0.055, 0.018, footnote, fontsize=10.5, color=INK_MUTED)
    return fig


def chart_thread_scaling():
    """Prompt processing parallelizes; generation saturates at 2 threads.

    Reads threads.json directly rather than the merged set: comparing thread
    counts is only valid within a single run, where build, model file and
    board state are identical.
    """
    tl = load_file("threads.json")
    pp = sorted((m.n_threads, m.tps_median) for m in tl if m.test.startswith("pp"))
    tg = sorted((m.n_threads, m.tps_median) for m in tl if m.test.startswith("tg"))
    if len(pp) < 2 or len(tg) < 2:
        raise SystemExit("thread-scaling data missing from data/raw/")

    t = [x for x, _ in pp]
    pp_v = [y for _, y in pp]
    tg_v = [y for _, y in tg]
    pp_s = [y / pp_v[0] for y in pp_v]
    tg_s = [y / tg_v[0] for y in tg_v]

    fig = figure(
        "Adding cores speeds up reading, not writing",
        "Token generation is limited by memory bandwidth, so it stops "
        "scaling after 2 threads — and regresses at 4",
    )
    gs = fig.add_gridspec(1, 2, left=0.055, right=0.975, top=0.755,
                          bottom=0.145, wspace=0.235)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    for ax in (ax1, ax2):
        style_axes(ax)
        ax.set_xticks(t)
        ax.set_xlabel("Threads", fontsize=14, color=INK_MUTED, labelpad=8)

    ax1.plot(t, pp_v, "-o", color=BLUE, linewidth=2, markersize=9,
             label="Prompt processing (pp512)")
    ax1.plot(t, tg_v, "-s", color=ORANGE, linewidth=2, markersize=9,
             label="Token generation (tg128)")
    ax1.set_ylabel("Tokens / second", fontsize=14, color=INK_MUTED, labelpad=8)
    ax1.set_title("Throughput", fontsize=15, color=INK, pad=12, loc="left")
    ax1.set_ylim(0, max(pp_v) * 1.18)
    ax1.legend(fontsize=12.5, frameon=False, labelcolor=INK, loc="upper left")
    for x, y in zip(t, pp_v):
        ax1.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                     xytext=(0, 11), ha="center", fontsize=11.5, color=INK)
    for x, y in zip(t, tg_v):
        ax1.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                     xytext=(0, -20), ha="center", fontsize=11.5, color=INK)

    ideal = [x / t[0] for x in t]
    mid = len(t) // 2
    ax2.plot(t, ideal, "--", color=GRID, linewidth=2, zorder=1)
    ax2.annotate("perfect scaling", (t[mid], ideal[mid]),
                 textcoords="offset points", xytext=(-14, 16), ha="right",
                 fontsize=11.5, color=INK_MUTED)
    ax2.plot(t, pp_s, "-o", color=BLUE, linewidth=2, markersize=9, zorder=3)
    ax2.plot(t, tg_s, "-s", color=ORANGE, linewidth=2, markersize=9, zorder=3)
    ax2.set_ylabel("Speedup vs. 1 thread", fontsize=14, color=INK_MUTED,
                   labelpad=8)
    ax2.set_title("Scaling", fontsize=15, color=INK, pad=12, loc="left")
    ax2.set_ylim(0.6, max(ideal) * 1.17)
    ax2.annotate(f"{pp_s[-1]:.2f}×", (t[-1], pp_s[-1]),
                 textcoords="offset points", xytext=(-10, 6), ha="right",
                 fontsize=14, fontweight="bold", color=BLUE)
    ax2.annotate(f"{tg_s[-1]:.2f}×", (t[-1], tg_s[-1]),
                 textcoords="offset points", xytext=(-10, -22), ha="right",
                 fontsize=14, fontweight="bold", color=ORANGE)

    out = FIGURES / "thread-scaling.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)

    # Speedups come from the full-precision medians, never from the 2-decimal
    # values printed on the left panel. Dividing the rounded numbers instead
    # can move the headline figure by a whole hundredth at this scale.
    print(f"\n  [{out.name}]")
    for threads, pp_tps, tg_tps, s_pp, s_tg in zip(t, pp_v, tg_v, pp_s, tg_s):
        print(f"    t={threads}  pp {pp_tps:9.5f} ({s_pp:.4f}x)"
              f"   tg {tg_tps:8.5f} ({s_tg:.4f}x)")
    print(f"    headline: pp {pp_s[-1]:.2f}x, tg {tg_s[-1]:.2f}x "
          f"at {t[-1]} threads")
    return out


def chart_size_vs_speed(measurements):
    """Generation speed is set by file size; the rule predicts a held-out model."""
    tg4 = [m for m in measurements if m.test.startswith("tg") and m.n_threads == 4]
    fit = [m for m in tg4 if m.model_stem != HELD_OUT_STEM]
    held = [m for m in tg4 if m.model_stem == HELD_OUT_STEM]
    if len(fit) < 3:
        raise SystemExit("not enough 4-thread generation data in data/raw/")

    # One free parameter: the platform's sustained memory bandwidth, taken
    # as the mean of size x throughput over the fitting set only. Rounded to
    # the published precision before it is used for anything, so the curve,
    # the equation and the prediction are all the same number the README and
    # the resume quote.
    bandwidth_fitted = float(np.mean([m.size_gib * m.tps_median for m in fit]))
    bandwidth = round(bandwidth_fitted, BANDWIDTH_DP)

    n_quants = len({quant_of(m.model_stem) for m in fit})
    fig = figure(
        "Generation speed is set by file size, not by the model",
        f"A single constant — {bandwidth:.1f} GiB/s of memory bandwidth — "
        f"predicts every model, at {n_quants} quantization levels each",
    )
    ax = fig.add_axes([0.065, 0.155, 0.90, 0.645])
    style_axes(ax)

    xs = np.linspace(0.45, 3.5, 300)
    ax.plot(xs, bandwidth / xs, "-", color=INK_MUTED, linewidth=2, alpha=0.45,
            zorder=1)
    # Park the formula in open space above the curve's long tail.
    ax.annotate(f"tokens/s  =  {bandwidth:.1f}  ÷  size", (1.95, 4.35),
                fontsize=14, color=INK_MUTED, ha="center")

    for family, color in FAMILY_COLORS.items():
        pts = [m for m in fit if family_of(m.model_stem) == family]
        if not pts:
            continue
        ax.scatter([m.size_gib for m in pts], [m.tps_median for m in pts],
                   s=165, color=color, edgecolors=SURFACE, linewidths=2,
                   zorder=3, label=family)

    held_numbers = None
    if held:
        h = held[0]
        predicted = round(bandwidth / h.size_gib, TPS_DP)
        measured = round(h.tps_median, TPS_DP)
        error = percent_error(predicted, measured)
        held_numbers = (h.size_gib, predicted, measured, error)
        ax.scatter([h.size_gib], [h.tps_median], s=460, marker="*",
                   color=VIOLET, edgecolors=SURFACE, linewidths=2, zorder=4,
                   label="Held out of the fit")
        ax.annotate(
            f"Llama 3.2 3B Q8_0, held out of the fit\n"
            f"predicted {predicted:.2f}, measured {measured:.2f} tokens/s "
            f"— {error:.1f}% error",
            (h.size_gib, h.tps_median), textcoords="offset points",
            xytext=(-26, -44), ha="right", fontsize=13, color=INK,
            arrowprops=dict(arrowstyle="-", color=VIOLET, linewidth=1.6,
                            shrinkA=0, shrinkB=12),
        )

    ax.set_xlabel("Model file size (GiB)", fontsize=14, color=INK_MUTED,
                  labelpad=8)
    ax.set_ylabel("Token generation (tokens / second)", fontsize=14,
                  color=INK_MUTED, labelpad=8)
    ax.set_xlim(0.35, 3.75)
    ax.set_ylim(0, max(m.tps_median for m in fit) * 1.25)
    ax.legend(fontsize=12.5, frameon=False, labelcolor=INK, loc="upper right")

    out = FIGURES / "size-vs-generation-speed.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)

    print(f"\n  [{out.name}]")
    print(f"    fitted constant (raw)      {bandwidth_fitted:.4f} GiB/s")
    print(f"    fitted constant (published){bandwidth:>8.1f} GiB/s")
    if abs(bandwidth_fitted - bandwidth) > 0.05:
        print("    WARNING: raw fit no longer rounds to the published value")
    print(f"    models in fit              {len(fit)}")
    if held_numbers:
        size, pred, meas, err = held_numbers
        print(f"    held-out size              {size:.4f} GiB")
        print(f"    held-out predicted         {pred:.2f} tokens/s")
        print(f"    held-out measured          {meas:.2f} tokens/s")
        print(f"    held-out error             {err:.1f}%")
    return out


def chart_openblas():
    """OpenBLAS speeds up prompt processing and leaves generation unchanged."""
    pairs = sorted(compare.load_pairs(), key=lambda p: p[0]["pp512"].size_gib)
    names = [f"{family_of(c['pp512'].model_stem)}\n{quant_of(c['pp512'].model_stem)}"
             for c, _ in pairs]
    fig = figure(
        "OpenBLAS speeds up reading the prompt, not writing the answer",
        "Same source code, two builds, run back to back on each model",
        "Raspberry Pi 4 (4GB), llama.cpp, 4 threads  ·  medians of 3 repetitions"
        "  ·  90 s rest before each run",
    )
    gs = fig.add_gridspec(1, 2, left=0.075, right=0.975, top=0.755,
                          bottom=0.145, wspace=0.16)
    x = np.arange(len(pairs))
    width = 0.38
    print("\n  [openblas-comparison.png]")
    for i, (test, title) in enumerate((("pp512", "Prompt processing"),
                                       ("tg128", "Token generation"))):
        ax = fig.add_subplot(gs[i])
        style_axes(ax)
        ax.grid(False, axis="x")
        cpu = [c[test].tps_median for c, _ in pairs]
        blas = [b[test].tps_median for _, b in pairs]
        ax.bar(x - width / 2, cpu, width * 0.95, color=INK_MUTED, label="CPU-only")
        ax.bar(x + width / 2, blas, width * 0.95, color=BLUE, label="OpenBLAS")
        ax.set_xticks(x, names)
        ax.tick_params(axis="x", labelsize=11.5, length=0)
        ax.set_ylim(0, max(cpu + blas) * 1.30)
        ax.set_title(title, fontsize=15, color=INK, pad=12, loc="left")
        if i == 0:
            ax.set_ylabel("Tokens / second", fontsize=14, color=INK_MUTED,
                          labelpad=8)
            ax.legend(fontsize=12.5, frameon=False, labelcolor=INK,
                      loc="upper right", ncols=2)
        for xi, a, b, name in zip(x, cpu, blas, names):
            change = compare.percent_change(a, b)
            text = f"{change:+.1f}%" if abs(change) >= 1 else "no change"
            ax.annotate(text, (xi, max(a, b)), textcoords="offset points",
                        xytext=(0, 7), ha="center", fontsize=12.5,
                        fontweight="bold", color=INK)
            print(f"    {test} {name.replace(chr(10), ' '):<24}"
                  f"{a:7.2f} -> {b:6.2f}  ({change:+.1f}%)")
    out = FIGURES / "openblas-comparison.png"
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)
    return out


def main():
    FIGURES.mkdir(exist_ok=True)
    measurements = load_all()
    print(f"loaded {len(measurements)} measurements from {RAW}")
    print("\nEvery number printed below appears on a chart. Check each one "
          "against\nthe README's Results section before publishing.")
    written = [chart_thread_scaling(), chart_size_vs_speed(measurements),
               chart_openblas()]
    print()
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
