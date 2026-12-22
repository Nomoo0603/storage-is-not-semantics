"""experiments/e1.png: learning curves (primary run) and the paired final-reward difference for
every E1 setting.  Static image, light surface.  Palette: dataviz reference slots 1-3."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R = Path(__file__).resolve().parent / "results"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

prim = json.loads((R / "e1_primary.json").read_text())
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
for ax in (a1, a2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y" if ax is a1 else "x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

k = 10
for arm, col in (("episode", BLUE), ("segment", ORANGE)):
    c = np.array(prim["curves"][arm])  # [seeds, iters]
    sm = np.array([np.convolve(x, np.ones(k) / k, mode="valid") for x in c])
    m = sm.mean(0)
    se = sm.std(0, ddof=1) / np.sqrt(len(sm))
    x = np.arange(k - 1, k - 1 + len(m))
    a1.fill_between(x, m - 1.96 * se, m + 1.96 * se, color=col, alpha=0.18, linewidth=0)
    a1.plot(x, m, color=col, linewidth=2, label=f"ratio per {arm}")
    a1.text(x[-1] + 8, m[-1], f"per {arm}", color=TEXT, fontsize=8.5, va="center")
a1.set_xlim(0, 680)
a1.set_xlabel("rollout batch (iteration)", color=TEXT2, fontsize=9)
a1.set_ylabel("mean reward (10-iter moving average)", color=TEXT2, fontsize=9)
a1.set_title("Primary run: 20 paired seeds, 4 minibatches, lr 0.002\n(band: 95% CI of the seed mean)",
             fontsize=9.5, color=TEXT, loc="left")
a1.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)

rows = [("primary (lr 0.002, 4 mb)", "e1_primary.json", "final reward (last 10 iters)_diff", ORANGE),
        ("lr 0.001", "e1_lr0.001.json", "final reward (last 10 iters)_diff", ORANGE),
        ("lr 0.005", "e1_lr0.005.json", "final reward (last 10 iters)_diff", ORANGE),
        ("2 minibatches", "e1_mb2.json", "final reward (last 10 iters)_diff", ORANGE),
        ("8 minibatches", "e1_mb8.json", "final reward (last 10 iters)_diff", ORANGE),
        ("exploratory: per token", "e1x_token_exploratory.json", "final reward (last 10 iters)_diff_token", AQUA)]
for i, (lab, f, key, col) in enumerate(rows):
    d = json.loads((R / f).read_text())[key]
    y = len(rows) - 1 - i
    lo, hi = d["t95"]
    a2.plot([lo, hi], [y, y], color=col, linewidth=2)
    a2.plot([d["mean"]], [y], "o", color=col, markersize=7, markeredgecolor="#ffffff", markeredgewidth=1.5)
    a2.text(0.004, y, f"{d['mean']:+.3f}", fontsize=8, color=TEXT, va="center")
a2.axvline(0, color=AXIS, linewidth=1)
a2.set_yticks(range(len(rows)))
a2.set_yticklabels([r[0] for r in reversed(rows)], fontsize=8.5, color=TEXT)
a2.set_xlim(-0.16, 0.03)
a2.set_xlabel("final reward: arm minus per-episode (paired, 95% t CI)", color=TEXT2, fontsize=9)
a2.set_title("Every setting: per-segment learns less\n(orange: per segment, pre-registered; aqua: exploratory)",
             fontsize=9.5, color=TEXT, loc="left")
fig.text(0.01, 0.01, "Toy model (tabular multi-turn policy, GSPO eps 3e-4/4e-4); not a framework measurement. "
         "Plan: experiments/PREREGISTRATION.md.", fontsize=7.5, color=TEXT2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(Path(__file__).resolve().parent / "e1.png", dpi=200, facecolor="#ffffff")
print("wrote experiments/e1.png")
