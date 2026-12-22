"""Build site/index.html from benchmark/results/summary.json (numbers are never retyped).

    .venv/bin/python site/build.py            # writes site/public/index.html
"""
import html
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
S = json.loads((ROOT / "benchmark/results/summary.json").read_text())["4"]
H = S["held_out"]
ARMS = ["A0", "A1", "A2", "A3", "A3on"]
ARM_DESC = {
    "A0": "reference check, on-policy, one batch layout",
    "A1": "reference check, off-policy points, one layout",
    "A2": "A1 + layout relations (micro-batching, DP sharding, padding)",
    "A3": "A2 + accounting & reward relations (episode split across rows, ...)",
    "A3on": "A3 restricted to on-policy points",
}
ARM_SHORT = {"A0": "reference check, on-policy", "A1": "reference check, off-policy", "A2": "+ layout relations", "A3": "+ accounting & reward relations", "A3on": "A3, on-policy points only"}
BUG_DESC = {
    "slime-2457": "group reward normalised over segments, not rollouts",
    "transformers-ga": "grad-accumulation loss = mean of per-micro-batch means",
    "slime-2247": "dual-clip ε not forwarded to the policy loss",
    "skyrl-1353": "no_grad on the KL term zeroed the KL-loss gradient",
    "skyrl-1507": "step-wise advantage broadcast through the last step's mask",
    "prime-2562": "loss normalised by each DP rank's local token count",
    "openrlhf-gspo": "sequence-level GSPO loss computed incorrectly",
    "verl-5366": "pure 1/dp rescaling (reported as scale, by design)",
    "nemo-rl-3882": "duplicate-prompt groups (axis not generated)",
    "trl-6024": "pure per-step rescaling",
    "openrlhf-df78645": "token loss averaged per micro-batch (finished in a later commit)",
    "slime-1372": "loss mask not applied to KL in REINFORCE++ returns",
    "verl-5417": "missing 1/B in seq-mean-token-sum-norm (pure rescaling)",
    "skyrl-1296": "token_mean reduced per micro-batch",
    "trl-4454": "GFPO filtering inside the generation method",
}
NOT_BUILT_HELD = {"trl-4454": "filtering inside the generation method: not buildable as a loss-path SUT"}

e = html.escape
built = list(S["rows"])
n_built = len(built)
n_all = n_built + len(S["not_built"])
held_rows = list(H["rows"])
n_held = H["n_included"]
det_b = {a: len(S["detected"][a]) for a in ARMS}
det_h = {a: len(H["detected"][a]) for a in ARMS}
shr = sorted(S["shrunk_tokens_A3"])
median_shr = shr[len(shr) // 2] if len(shr) % 2 else (shr[len(shr) // 2 - 1] + shr[len(shr) // 2]) / 2
fp_fixed = sorted({b for v in (H.get("fp_on_fixed_side") or {}).values() for b in v})  # unexplained flags on fixed code, any arm


def fig_rates() -> str:
    """Horizontal paired bars: detection rate per arm, historical vs held-out."""
    W, left, right, top = 760, 230, 70, 34
    bar, gap, row = 12, 2, 50
    h = top + row * len(ARMS) + 34
    x = lambda f: left + f * (W - left - right)  # noqa: E731
    out = [f'<svg viewBox="0 0 {W} {h}" role="img" aria-labelledby="f1t" class="chart">',
           '<title id="f1t">Share of bugs detected by each test arm, historical vs held-out set</title>']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 8}" y2="{h - 30}" class="grid"/>')
        out.append(f'<text x="{x(t):.1f}" y="{h - 12}" class="tick" text-anchor="middle">{int(t * 100)}%</text>')
    for i, a in enumerate(ARMS):
        y0 = top + i * row
        out.append(f'<text x="0" y="{y0 + 12}" class="arm">{a}</text>')
        out.append(f'<text x="0" y="{y0 + 28}" class="armd">{e(ARM_SHORT[a])}</text>')
        for j, (k, n, cls, lab) in enumerate(((det_b[a], n_built, "s1", "historical"), (det_h[a], n_held, "s2", "held-out"))):
            yb = y0 + j * (bar + gap)
            w = max(x(k / n) - left, 0)
            out.append(f'<g class="mark"><title>{a}, {lab}: {k} of {n} bugs detected</title>'
                       f'<rect x="{left}" y="{yb}" width="{w:.1f}" height="{bar}" rx="3" class="{cls}"/>'
                       f'<rect x="{left}" y="{yb - 2}" width="{W - left - right}" height="{bar + 4}" fill="transparent"/></g>')
            out.append(f'<text x="{left + w + 6:.1f}" y="{yb + 10}" class="val">{k}/{n}</text>')
    out.append(f'<line x1="{left}" x2="{left}" y1="{top - 8}" y2="{h - 30}" class="axis"/>')
    out.append("</svg>")
    return "\n".join(out)


def cell(arm: dict) -> str:
    if arm["state"] == "detected":
        f = arm.get("first", {})
        tok = f.get("shrunk_tokens")
        n_or = arm.get("discriminating", {}).get(f.get("oracle"))
        tip = (f"first detection by {f.get('oracle')}"
               + (f"; {f.get('oracle')} failed {n_or}/{arm['trials']} pre-fix trials" if n_or is not None else "")
               + f"; {arm['pre_trials_flagged']}/{arm['trials']} flagged by any check; 0 on fixed code")
        return f'<td class="hit" title="{e(tip)}"><b>{e(str(f.get("oracle")))}</b><span>{tok} tok</span></td>'
    return '<td class="miss" title="missed">–</td>'


def matrix() -> str:
    head = "".join(f'<th scope="col">{a}</th>' for a in ARMS)
    rows = [f'<table class="matrix"><thead><tr><th scope="col">bug</th><th scope="col" class="desc">defect</th>{head}</tr></thead><tbody>']
    rows.append(f'<tr class="sect"><td colspan="{2 + len(ARMS)}">Historical set ({n_built} built, {len(S["not_built"])} qualifying but not built)</td></tr>')
    for b in built:
        r = S["rows"][b]
        rows.append(f'<tr><th scope="row">{e(b)}</th><td class="desc">{e(BUG_DESC.get(b, ""))}</td>' + "".join(cell(r["arms"][a]) for a in ARMS) + "</tr>")
    for b in S["not_built"]:
        rows.append(f'<tr class="nb"><th scope="row">{e(b)}</th><td class="desc">{e(BUG_DESC.get(b, ""))}</td><td colspan="{len(ARMS)}" class="nbc">not built, counted as a miss</td></tr>')
    rows.append(f'<tr class="sect"><td colspan="{2 + len(ARMS)}">Held-out set, pre-registered ({len(held_rows)} built, {len(H["not_built"]) if isinstance(H["not_built"], (list, dict)) else 1} not built)</td></tr>')
    for b in held_rows:
        r = H["rows"][b]
        rows.append(f'<tr><th scope="row">{e(b)}</th><td class="desc">{e(BUG_DESC.get(b, ""))}</td>' + "".join(cell(r["arms"][a]) for a in ARMS) + "</tr>")
    nbh = H["not_built"] if isinstance(H["not_built"], (list, dict)) else NOT_BUILT_HELD
    for b in nbh:
        rows.append(f'<tr class="nb"><th scope="row">{e(b)}</th><td class="desc">{e(BUG_DESC.get(b, ""))}</td><td colspan="{len(ARMS)}" class="nbc">not built, counted as a miss</td></tr>')
    rows.append("</tbody></table>")
    return "\n".join(rows)


tpl = (HERE / "template.html").read_text()
import os, re  # noqa: E401,E402
REPO = os.environ.get("REPO_URL", "").rstrip("/")
if REPO:
    tpl = tpl.replace("%%REPO%%", REPO)
else:  # no public repo yet: drop repo links rather than ship broken ones
    tpl = re.sub(r'<a class="gh" data-repo href="[^"]*">.*?</a>', "", tpl)
    tpl = re.sub(r'<a data-repo href="[^"]*">(.*?)</a>', r"<code>\1</code>", tpl)
    tpl = tpl.replace(" · <code>Code &amp; raw data</code>", "")
subs = {
    "%%FIG_RATES%%": fig_rates(),
    "%%MATRIX%%": matrix(),
    "%%B_A3%%": f"{det_b['A3']}/{n_built}",
    "%%B_A1%%": f"{det_b['A1']}/{n_built}",
    "%%H_A3%%": f"{det_h['A3']}/{n_held}",
    "%%H_A1%%": f"{det_h['A1']}/{n_held}",
    "%%N_ALL%%": str(n_all),
    "%%SHR_MED%%": f"{median_shr:g}",
    "%%SHR_RANGE%%": f"{shr[0]}–{shr[-1]}",
    "%%FP_FIXED%%": str(len(fp_fixed)),
}
for k, v in subs.items():
    assert k in tpl, k
    tpl = tpl.replace(k, v)
out = HERE / "public"
out.mkdir(exist_ok=True)
(out / "index.html").write_text(tpl)
print("wrote", out / "index.html", {k: v for k, v in subs.items() if len(v) < 20})
