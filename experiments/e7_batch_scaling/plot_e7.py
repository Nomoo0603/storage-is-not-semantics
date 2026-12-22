"""Figure: the turn-unit discrepancy against batch size, from one E7 analysis.json.

  .venv/bin/python experiments/e7_batch_scaling/plot_e7.py runs/<run>/analysis.json [--title T] [--out PATH]
        [--model-from runs/<other pool>/analysis.json]

Points: direct observation on disjoint batches (means over independent pairs, +- 1 SE where
there are >= 2 pairs). Dashed curves: the fixed-theta model with the U-statistic estimates
(no fit to the points): noise tr Sigma_G / n, discrepancy |b|^2 + tr Sigma_Delta / n, and the
between-batch cross-product |b|^2 (gray reference line). With --model-from, the curves come from
another, independent pool's estimates (a cross-pool prediction of these points). Writes PNG (2x) and PDF.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference palette (dataviz skill, light mode): categorical slots 1-3 validate all-pairs;
# slot 3 is below 3:1 contrast on white, so every series is direct-labelled
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def main():
    args = sys.argv[1:]
    title = out = model_src = None
    if "--title" in args:
        k = args.index("--title"); title = args[k + 1]; args = args[:k] + args[k + 2:]
    if "--out" in args:
        k = args.index("--out"); out = Path(args[k + 1]); args = args[:k] + args[k + 2:]
    if "--model-from" in args:
        k = args.index("--model-from"); model_src = Path(args[k + 1]); args = args[:k] + args[k + 2:]
    src = Path(args[0])
    a = json.loads(src.read_text())
    rows = a["direct_turn"]
    m = json.loads(model_src.read_text()) if model_src else a
    U, trD, trG = m["U"][1][1], m["trS"][1], m["trS"][0]  # index 0 = G, 1 = turn (analyze_e7.NAMES)
    n = np.array([r["n"] for r in rows], float)
    nn = np.geomspace(n.min(), n.max(), 100)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=1, linestyle="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # gray reference line: |b|^2 from the U-statistic (the model's prediction for the cross-product)
    ax.hlines(U, n.min() / 1.25, n.max() * 1.25, color=TEXT2, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1)
    ax.text(n.max() * 1.35, U, f"|b|² = {U:.2g}\n({'from ' + m['run'].split('/')[-1] if model_src else 'U-statistic'})",
            color=TEXT2, va="center", fontsize=9)

    series = [("noise2", "noise2_se", BLUE, trG / nn, "sampling noise\n|g_B − g_B′|²/2"),
              ("D2", "D2_se", ORANGE, U + trD / nn, "discrepancy |Δ_B|²"),
              ("cross", "cross_se", AQUA, None, "cross-product\n⟨Δ_B, Δ_B′⟩")]
    for key, sek, col, model, label in series:
        y = np.array([r[key] for r in rows], float)
        se = np.array([r[sek] if r[sek] == r[sek] else 0.0 for r in rows], float)
        pos = y > 0
        single = np.array([r["pairs"] < 2 for r in rows])  # one pair: no SE, drawn hollow
        if model is not None:
            ax.plot(nn, model, color=col, linewidth=1.5, linestyle=(0, (6, 4)), alpha=0.9, zorder=2)
        ax.errorbar(n[pos], y[pos], yerr=np.minimum(se[pos], y[pos] * 0.95), color=col, linewidth=2,
                    marker="o", markersize=7, markeredgecolor=SURFACE, markeredgewidth=2,
                    capsize=0, elinewidth=1.5, solid_capstyle="round", zorder=3)
        if (pos & single).any():
            ax.plot(n[pos & single], y[pos & single], "o", ms=7, mfc=SURFACE, mec=col, mew=2, zorder=4)
        if (~pos).any():  # a non-positive mean cannot sit on a log axis: mark it at the floor, hollow
            ax.plot(n[~pos], np.full((~pos).sum(), ax.get_ylim()[0]), "o", mfc="none", mec=col, ms=7)
        ax.annotate(label, (n[0], y[0]), xytext=(-10, 0), textcoords="offset points", ha="right",
                    va="center", color=TEXT, fontsize=9)

    ax.set_xlim(n.min() / 6.5, n.max() * 1.3)  # room inside the plot for the direct labels
    ax.set_xticks(n)
    ax.minorticks_off()
    ax.set_xticklabels([f"{int(v)}" for v in n])
    ax.set_xlabel("batch size n (complete GRPO groups of 8 episodes)")
    ax.set_ylabel("squared gradient norm")
    t = title or f"{a['run'].split('/')[-1]}: turn rows vs episode rows"
    ax.set_title(t, loc="left", color=TEXT, fontsize=11, pad=34)
    ax.text(0, 1.02, "points: disjoint batches, mean over independent pairs ± 1 SE (hollow: one pair, no SE)\n"
            + ("dashed: fixed-θ model from the U-statistics (not fitted to the points)" if not model_src else
               f"dashed: prediction from the independent pool {m['run'].split('/')[-1]} (not fitted to these points)"),
            transform=ax.transAxes, color=TEXT2, fontsize=8, va="bottom")
    fig.tight_layout()
    out = out or src.parent / "discrepancy_vs_batch.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    fig.savefig(out.with_suffix(".pdf"), facecolor=SURFACE)
    print(out)


if __name__ == "__main__":
    main()
