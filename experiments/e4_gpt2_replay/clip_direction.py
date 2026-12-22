"""Exploratory (written after the E4 results were read): in which direction does storage change
the clip decision?

For each point, replay.py saved, over the same token set (all tokens of the minibatch):
  zeroed_turn  = fraction of tokens zeroed with turn rows,
  zeroed_ep    = fraction zeroed with episode rows,
  mismatch     = fraction whose zeroed status differs between the two.
With a = tokens zeroed by turn rows only and b = tokens zeroed by episode rows only,
  mismatch = a + b and zeroed_turn - zeroed_ep = a - b, so
  a = (mismatch + zeroed_turn - zeroed_ep) / 2,  b = (mismatch - zeroed_turn + zeroed_ep) / 2.
Both fractions are token-weighted. Writes results/clip_direction.txt.
Run: .venv/bin/python experiments/e4_gpt2_replay/clip_direction.py
"""
import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
TAGS = ["compact_lr1e-05", "compact_lr1e-06", "full_lr1e-05", "full_lr1e-06"]

lines = ["| point | old | zeroed episode rows | zeroed turn rows | mismatch | turn-only (a) | episode-only (b) |",
         "|---|---|---|---|---|---|---|"]
rows = []
for tag in TAGS:
    d = json.loads((RES / f"{tag}.json").read_text())
    for p in d["points"]:
        if p["k"] < 1:
            continue
        for mode in ("recompute", "rollout"):
            q = p["per"].get(mode)
            if not q or "turn" not in q:
                continue
            ze, zt, m = q["episode"]["zeroed"], q["turn"]["zeroed"], q["turn"]["clip_mismatch"]
            a, b = (m + zt - ze) / 2, (m - zt + ze) / 2
            assert a >= -1e-6 and b >= -1e-6, (tag, p["k"], mode)
            rows.append((tag, p["k"], mode, ze, zt, m, a, b))
            lines.append(f"| {tag}_k{p['k']} | {mode} | {ze:.3f} | {zt:.3f} | {m:.3f} | {a:.3f} | {b:.3f} |")

rec = [r for r in rows if r[2] == "recompute"]
summ = [
    "",
    f"recompute k>=1 points: {len(rec)}",
    f"  both directions present (a > 0.01 and b > 0.01): {sum(r[6] > 0.01 and r[7] > 0.01 for r in rec)}",
    f"  turn rows zero fewer tokens (zt < ze): {sum(r[4] < r[3] for r in rec)}",
    f"  mismatch range: {min(r[5] for r in rec):.3f}-{max(r[5] for r in rec):.3f}",
    f"  turn-only a range: {min(r[6] for r in rec):.3f}-{max(r[6] for r in rec):.3f}; "
    f"episode-only b range: {min(r[7] for r in rec):.3f}-{max(r[7] for r in rec):.3f}",
]
out = "\n".join(lines + summ) + "\n"
(RES / "clip_direction.txt").write_text(out)
print(out)
