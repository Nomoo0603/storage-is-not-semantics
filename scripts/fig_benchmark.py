"""The one figure: which test arm catches which real historical bug.

    python scripts/fig_benchmark.py [--rules 4]   ->  benchmark/benchmark.png

Reads benchmark/results/summary.json (written by ``python -m benchmark.aggregate``).
A static image, so there is no hover layer: the cell labels carry the oracle and the shrunk
counterexample size, and benchmark/RESULTS.md is the table view.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ARMS = [("A0", "A0\non-policy\nreference"), ("A1", "A1\noff-policy\nreference\n(polgrad-style)"),
        ("A2", "A2\n+ layout\n(GA, DP, pad)"), ("A3", "A3\n+ accounting\n& reward"),
        ("A3on", "A3, on-policy\npoints only")]
LABEL = {"slime-2457": "slime #2457  per-segment reward norm.",
         "transformers-ga": "transformers 4.46  grad-accum loss",
         "slime-2247": "slime #2247  dual-clip c dropped",
         "skyrl-1353": "SkyRL #1353  KL loss under no_grad",
         "skyrl-1507": "SkyRL #1507  step-wise advantages",
         "prime-2562": "prime-rl #2562  DP loss scale",
         "openrlhf-gspo": "OpenRLHF 1b23ecf  GSPO token mean",
         "verl-5366": "verl #5366  1/dp rescale (scale-only)",
         "nemo-rl-3882": "NeMo RL #3882  groups keyed by prompt",
         "trl-6024": "TRL #6024  GA window divisor",
         "openrlhf-df78645": "OpenRLHF df78645  per-micro-batch tokens",
         "slime-1372": "slime #1372  KL on tool tokens (REINFORCE++)",
         "verl-5417": "verl #5417  missing 1/B (scale-only)",
         "skyrl-1296": "SkyRL #1296  per-micro-batch token mean",
         "trl-4454": "TRL #4454  GFPO unfiltered old log-probs"}
SEC_BUILT = "__built__"
SEC_HELD = "__held__"
INK, INK2, SURF, GRID = "#191919", "#666666", "#ffffff", "#d9d9d9"
CAUGHT = "#257de0"  # categorical slot 1 (validated default palette)
NOTBUILT = "#efefef"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", default="4")
    a = ap.parse_args()
    S = json.loads((ROOT / "benchmark/results/summary.json").read_text())[a.rules]
    rows = list(S["rows"])

    def first_arm(b):
        for i, (arm, _) in enumerate(ARMS[:4]):
            if S["rows"][b]["arms"][arm]["state"] == "detected":
                return i
        return 9
    rows.sort(key=first_arm)
    H = S.get("held_out") or {"rows": {}, "not_built": {}, "detected": {}, "n_included": 0}
    hrows = list(H["rows"])
    hrows.sort(key=lambda b: next((i for i, (arm, _) in enumerate(ARMS[:4])
                                   if H["rows"][b]["arms"][arm]["state"] == "detected"), 9))
    rows = [SEC_BUILT] + rows + list(S["not_built"]) + [SEC_HELD] + hrows + list(H["not_built"])
    n, m = len(rows), len(ARMS)
    fig, ax = plt.subplots(figsize=(9.0, 0.46 * n + 2.6), dpi=200)
    fig.patch.set_facecolor(SURF)
    ax.set_xlim(-2.75, m)
    ax.set_ylim(n + 0.2, -1.9)
    ax.axis("off")
    for j, (_, lab) in enumerate(ARMS):
        ax.text(j + 0.5, -0.15, lab, ha="center", va="bottom", fontsize=7.6, color=INK, linespacing=1.15)
    for i, b in enumerate(rows):
        if b in (SEC_BUILT, SEC_HELD):
            title = ("Built set: 8 bugs, read while the rules were written (v4 is retrospective here)"
                     if b == SEC_BUILT else
                     "Held-out set: screened and run after rules v4 was frozen (pre-registered, benchmark/HELDOUT.md)")
            ax.text(-2.75, i + 0.62, title, ha="left", va="center", fontsize=8.0, color=INK, fontweight="bold")
            if b == SEC_HELD:
                ax.plot([-2.75, m], [i + 0.05, i + 0.05], color=GRID, lw=0.8)
            continue
        ax.text(-0.12, i + 0.5, LABEL.get(b, b), ha="right", va="center", fontsize=8.2, color=INK)
        held = b in H["rows"] or b in H["not_built"]
        for j, (arm, _) in enumerate(ARMS):
            x, y = j + 0.06, i + 0.08
            if b in S["not_built"] or b in H["not_built"]:
                fc, ec, txt, tc = NOTBUILT, NOTBUILT, "not built", INK2
            else:
                o = (H["rows"] if held else S["rows"])[b]["arms"][arm]
                if o["state"] == "detected":
                    top = (o.get("first") or {}).get("oracle") or max(o["discriminating"], key=o["discriminating"].get)
                    sz = (o.get("first") or {}).get("shrunk_tokens")
                    fc, ec, tc = CAUGHT, CAUGHT, SURF
                    txt = f"{top}" + (f" · {sz} tok" if sz else "")
                else:
                    fc, ec, txt, tc = SURF, GRID, "miss", INK2
            ax.add_patch(FancyBboxPatch((x, y), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.08",
                                        fc=fc, ec=ec, lw=1.0))
            ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=7.4, color=tc,
                    fontweight="bold" if tc == SURF else "normal")
    det = S["detected"]
    built = len(S["rows"])
    tot = built + len(S["not_built"])
    for j, (arm, _) in enumerate(ARMS):
        hd = len(H["detected"].get(arm, []))
        ax.text(j + 0.5, n + 0.05, f"built {len(det[arm])}/{built} ({len(det[arm])}/{tot} all)\nheld-out {hd}/{H['n_included']}",
                ha="center", va="top", fontsize=7.2, color=INK2)
    fig.text(0.012, 0.985, "Which test arm catches real, fixed gradient bugs in RL post-training code?",
             fontsize=11, color=INK, fontweight="bold", va="top")
    fig.text(0.012, 0.952,
             "Each bug: the same test code run at the pre-fix and the post-fix commit. Caught = an oracle fails "
             "pre-fix and never post-fix.\nCell text: the oracle (ref = declared reference objective; R12 grad-accum split; R13 DP split; R15/R16 "
             "episode\nsplit into rows) and the shrunk counterexample size in response tokens.",
             fontsize=7.6, color=INK2, va="top", linespacing=1.3)
    fig.legend(handles=[Patch(fc=CAUGHT, ec=CAUGHT, label="caught"), Patch(fc=SURF, ec=GRID, label="missed"),
                        Patch(fc=NOTBUILT, ec=NOTBUILT, label="qualifying, not built (counted as miss)")],
               loc="lower left", bbox_to_anchor=(0.012, 0.028), ncol=3, frameon=False, fontsize=7.6)
    fig.text(0.012, 0.004, f"rules v{a.rules} · 4 false positives under v1-v3 (benchmark/RESULTS.md); none on any held-out fixed side · "
             "60 seeded trials per arm and side · counterexample sizes re-validated on the fixed side · CPU",
             ha="left", fontsize=7, color=INK2)
    out = ROOT / "benchmark/benchmark.png"
    fig.savefig(out, facecolor=SURF, bbox_inches="tight", pad_inches=0.15)
    print(out)


if __name__ == "__main__":
    main()
