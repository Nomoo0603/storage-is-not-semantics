"""Render matrix.png from results/*.json (static image; light surface).

    .venv/bin/python scripts/make_matrix_png.py

Status colours are the reference status palette (dataviz skill, references/palette.md); every
non-pass cell also carries its symbol (s / X / E), so colour never carries meaning alone.
"""
import json
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unitprobe.relations import REGISTRY  # noqa: E402

ORDER = ["slime", "verl", "trl", "skyrl", "prime-rl", "nemo-rl"]
NON_NATIVE = {"verl", "trl", "nemo-rl"}  # adapters with native_multirow = False
SPLIT = {"R15", "R16", "R17", "R18"}
POINTS = ["on", "off", "off_clip"]
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e7e7e7"
STYLE = {  # status -> (fill, symbol, symbol ink)
    "pass": ("#eeeeee", "", TEXT),
    "scale": ("#fbb315", "s", "#0b0b0b"),   # status warning
    "fail": ("#dc3c3d", "X", "#ffffff"),    # status critical
    "error": ("#f18a59", "E", "#ffffff"),   # status serious
    "na": (SURFACE, "-", TEXT2),
}

rels = list(REGISTRY)
rows = []  # (adapter, mode, {(rel, point): status}) or None for a gap
for ad in ORDER:
    p = ROOT / "results" / f"{ad}.json"
    if not p.exists():
        continue
    cells = json.loads(p.read_text())
    modes = list(OrderedDict((c["mode"], 1) for c in cells))
    grid = {(c["mode"], c["relation"], c["point"]): c["status"] for c in cells}
    rows.append(("header", ad, cells[0]["commit"][:8]))
    for m in modes:
        rows.append(("row", ad, m, {(r, pt): grid.get((m, r, pt), "na") for r in rels for pt in POINTS}))

CW, GAP, RH = 0.26, 0.22, 0.30  # cell width, gap between relations, row height (inches)
LABEL_W = 3.1
W = LABEL_W + len(rels) * (3 * CW + GAP) + 0.3
H = 0.9 + sum(RH * (1.25 if r[0] == "header" else 1) for r in rows) + 1.0
fig = plt.figure(figsize=(W, H), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
fig.patch.set_facecolor(SURFACE)

y = 0.75
for j, r in enumerate(rels):
    x = LABEL_W + j * (3 * CW + GAP)
    ax.text(x + 1.5 * CW, y - 0.12, r, ha="center", va="bottom", fontsize=9, color=TEXT)
ax.text(LABEL_W - 0.1, y - 0.12, "relation  →\non / off / off_clip per cell", ha="right", va="bottom",
        fontsize=7.5, color=TEXT2)

for r in rows:
    if r[0] == "header":
        y += RH * 0.25
        ax.text(0.15, y + RH * 0.5, f"{r[1]}  @ {r[2]}", ha="left", va="center", fontsize=10,
                color=TEXT, fontweight="bold")
        y += RH
        continue
    _, ad, mode, st = r
    ax.text(0.3, y + RH * 0.5, mode if len(mode) <= 38 else mode[:37] + "…", ha="left", va="center",
            fontsize=8, color=TEXT)
    for j, rel in enumerate(rels):
        x0 = LABEL_W + j * (3 * CW + GAP)
        informational = ad in NON_NATIVE and rel in SPLIT
        for k, pt in enumerate(POINTS):
            fill, sym, ink = STYLE[st[(rel, pt)]]
            ax.add_patch(Rectangle((x0 + k * CW + 0.01, y + 0.03), CW - 0.02, RH - 0.06, facecolor=fill,
                                   edgecolor="none", alpha=0.35 if informational else 1.0))
            if sym:
                ax.text(x0 + k * CW + CW / 2, y + RH / 2, sym, ha="center", va="center", fontsize=7,
                        color=ink, alpha=0.5 if informational else 1.0)
    y += RH

y += 0.35
lx = 0.15
for status, label in [("pass", "pass"), ("scale", "s  scale-only (same direction, k ≠ 1)"),
                      ("fail", "X  fail: not c (or k·c) within 1e-5 rel."), ("error", "E  framework raised")]:
    fill, sym, ink = STYLE[status]
    ax.add_patch(Rectangle((lx, y), CW - 0.02, RH - 0.06, facecolor=fill))
    if sym:
        ax.text(lx + CW / 2 - 0.01, y + (RH - 0.06) / 2, sym, ha="center", va="center", fontsize=7, color=ink)
    ax.text(lx + CW + 0.08, y + (RH - 0.06) / 2, label, ha="left", va="center", fontsize=8, color=TEXT)
    lx += 0.6 + 0.065 * len(label)
ax.text(0.15, y + 0.5, "Faded cells: R15–R18 for verl, TRL, NeMo RL (no native multi-row episode; informational). "
        "A difference is not a bug: see MATRIX.md notes and findings/.", ha="left", va="center", fontsize=8,
        color=TEXT2)
out = ROOT / "matrix.png"
fig.savefig(out, dpi=200, facecolor=SURFACE)
print(f"wrote {out}")
