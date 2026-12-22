"""Driver for E3 (see PROTOCOL.md). Stages: tune -> select -> eval -> drift -> analyze.

  .venv/bin/python experiments/e3_calibration/run_e3.py tune
  .venv/bin/python experiments/e3_calibration/run_e3.py eval      # selects from tune results first
  .venv/bin/python experiments/e3_calibration/run_e3.py drift
  .venv/bin/python experiments/e3_calibration/run_e3.py analyze
Results are appended to results/*.jsonl (resumable)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e3 import run_many  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
LRS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
KS = [1, 2, 4, 8, 16, 32]
KD = [1, 1.25, 1.5, 1.75, 2, 2.5, 3]
TOK_EPS = [0.0016, 0.0064, 0.0256, 0.1, 0.2, 0.4]
CAL = [100, 101, 102]
EVAL = list(range(200, 230))
PAPER = [3e-4, 4e-4]


def k_clip(k):
    return [round(3e-4 * k, 10), round(4e-4 * k, 10)]


def tok_clip(e):
    return [round(0.75 * e, 10), e]


def tune_cfgs():
    c = []
    for s in CAL:
        for lr in LRS:
            for k in KS:
                c.append(dict(seed=s, unit="episode", lr=lr, clip=k_clip(k), tag="tune"))
                c.append(dict(seed=s, unit="segment", lr=lr, clip=k_clip(k), tag="tune"))
            for e in TOK_EPS:
                c.append(dict(seed=s, unit="token", lr=lr, clip=tok_clip(e), tag="tune"))
            c.append(dict(seed=s, unit="episode", lr=lr, clip=None, tag="tune"))
            c.append(dict(seed=s, unit="segment", lr=lr, clip=None, tag="tune"))
        for k in KD:
            c.append(dict(seed=s, unit="segment", lr=0.002, clip=k_clip(k), tag="tune-D"))
        c.append(dict(seed=s, unit="episode", lr=0.002, clip=PAPER, tag="tune-D"))
    return c


LR_EXT, K_EXT, TOK_EXT = 0.1, 64, 0.8


def ext_cfgs():
    """Grid-edge rule (PROTOCOL.md): one step in each dimension that some arm selected at its edge."""
    c = []
    for s in CAL:
        for k in KS + [K_EXT]:  # new lr for every eps (A*, E)
            for u in ("episode", "segment"):
                c.append(dict(seed=s, unit=u, lr=LR_EXT, clip=k_clip(k), tag="tune"))
        for lr in LRS:  # new eps for every old lr (A*, E; includes C's lr 0.002)
            for u in ("episode", "segment"):
                c.append(dict(seed=s, unit=u, lr=lr, clip=k_clip(K_EXT), tag="tune"))
        for e in TOK_EPS + [TOK_EXT]:
            c.append(dict(seed=s, unit="token", lr=LR_EXT, clip=tok_clip(e), tag="tune"))
        for lr in LRS:
            c.append(dict(seed=s, unit="token", lr=lr, clip=tok_clip(TOK_EXT), tag="tune"))
        for u in ("episode", "segment"):
            c.append(dict(seed=s, unit=u, lr=LR_EXT, clip=None, tag="tune"))
    return c


def load(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def mean(xs):
    return sum(xs) / len(xs)


def select():
    rows = load("tune.jsonl") + load("tune_ext.jsonl")
    by = {}
    for r in rows:
        k = (r["tag"], r["unit"], r["lr"], tuple(r["clip"]) if r["clip"] else None)
        by.setdefault(k, []).append(r)
    stat = {k: (mean([x["final"] for x in v]), mean([x["auc"] for x in v]), mean([x["zero_all"] for x in v]), len(v))
            for k, v in by.items()}

    def best(pred):
        cands = [(k, s) for k, s in stat.items() if pred(k) and s[3] == len(CAL)]
        top = max(s[0] for _, s in cands)
        near = [(k, s) for k, s in cands if s[0] >= top - 0.002]
        k, s = max(near, key=lambda ks: ks[1][1])
        return {"unit": k[1], "lr": k[2], "clip": list(k[3]) if k[3] else None, "cal_final": s[0], "cal_auc": s[1],
                "cal_zero": s[2]}

    sel = {
        "A": {"unit": "episode", "lr": 0.002, "clip": PAPER},
        "B": {"unit": "segment", "lr": 0.002, "clip": PAPER},
        "C": best(lambda k: k[0] == "tune" and k[1] == "segment" and k[2] == 0.002 and k[3] is not None),
        "E": best(lambda k: k[0] == "tune" and k[1] == "segment" and k[3] is not None),
        "A*": best(lambda k: k[0] == "tune" and k[1] == "episode" and k[3] is not None),
        "F-ep": best(lambda k: k[0] == "tune" and k[1] == "episode" and k[3] is None),
        "F-seg": best(lambda k: k[0] == "tune" and k[1] == "segment" and k[3] is None),
        "H": best(lambda k: k[0] == "tune" and k[1] == "token"),
    }
    ep_rate = stat[("tune-D", "episode", 0.002, tuple(PAPER))][2]
    dc = [(k, s) for k, s in stat.items() if k[0] == "tune-D" and k[1] == "segment"]
    kd, sd = min(dc, key=lambda ks: abs(ks[1][2] - ep_rate))
    sel["D"] = {"unit": "segment", "lr": 0.002, "clip": list(kd[3]), "cal_zero": sd[2], "target_zero": ep_rate}
    sel["G"] = {"unit": "recon", "lr": sel["A*"]["lr"], "clip": sel["A*"]["clip"]}
    # grid-edge check (protocol: extend once if an edge is selected)
    edges = {}
    for arm in ("C", "E", "A*", "F-ep", "F-seg", "H"):
        s = sel[arm]
        e = []
        lr_grid = LRS + ([LR_EXT] if (RES / "tune_ext.jsonl").exists() else [])
        if arm not in ("C",) and s["lr"] in (lr_grid[0], lr_grid[-1]):
            e.append(f"lr={s['lr']}")
        if s["clip"] is not None:
            ext = (RES / "tune_ext.jsonl").exists()
            grid = ([tok_clip(x)[1] for x in TOK_EPS + ([TOK_EXT] if ext else [])] if arm == "H"
                    else [k_clip(k)[1] for k in KS + ([K_EXT] if ext else [])])
            if s["clip"][1] in (grid[0], grid[-1]):
                e.append(f"eps_h={s['clip'][1]}")
        if e:
            edges[arm] = e
    (RES / "selection.json").write_text(json.dumps({"selected": sel, "grid_edges": edges,
                                                     "table": {str(k): v for k, v in stat.items()}}, indent=1))
    print(json.dumps(sel, indent=1))
    print("grid edges:", edges)
    return sel, edges


def eval_cfgs(sel):
    c = []
    for arm, s in sel.items():
        for seed in EVAL:
            c.append(dict(seed=seed, unit=s["unit"], lr=s["lr"], clip=s["clip"], tag=f"eval:{arm}"))
    return c


def drift_cfgs(sel):
    c = []
    for arm in ("A*", "E", "H"):
        s = sel[arm]
        for M in (2, 8):
            for seed in EVAL[:10]:
                c.append(dict(seed=seed, unit=s["unit"], lr=s["lr"], clip=s["clip"], minibatches=M,
                              tag=f"drift:{arm}:M{M}"))
    return c


def tstats(diffs):
    from scipy.stats import t as T
    n = len(diffs)
    m = mean(diffs)
    sd = math.sqrt(sum((x - m) ** 2 for x in diffs) / (n - 1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n)
    tq = T.ppf(0.975, n - 1)
    p = 2 * (1 - T.cdf(abs(m / se), n - 1)) if se > 0 else 0.0
    return m, m - tq * se, m + tq * se, sd, p


def boot(diffs, B=10000, seed=0):
    import random
    rnd = random.Random(seed)
    n = len(diffs)
    ms = sorted(mean([diffs[rnd.randrange(n)] for _ in range(n)]) for _ in range(B))
    return ms[int(0.025 * B)], ms[int(0.975 * B)]


def analyze():
    sel = json.loads((RES / "selection.json").read_text())["selected"]
    rows = load("eval.jsonl")
    by = {}
    for r in rows:
        by.setdefault(r["tag"].split(":", 1)[1], {})[r["seed"]] = r
    base = by["A*"]
    metrics = ["final", "auc", "zero_all", "zero_pos", "zero_neg", "kl", "kl_max", "upd", "last50_sd",
               "cos_vs_episode", "rel_vs_episode"]
    lines = ["# E3 evaluation (30 paired seeds, 200-229)", "",
             "Selected configs: " + json.dumps(sel), "",
             "| arm | unit | lr | clip | final | AUC | zeroed tok (A>0 / A<0) | KL k3 | update norm | cos vs ep-grad | rel. discrepancy |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ["A*", "A", "G", "B", "C", "D", "E", "F-ep", "F-seg", "H"]
    summary = {}
    for arm in order:
        if arm not in by:
            continue
        rs = list(by[arm].values())
        s = sel[arm]
        avg = {m: mean([r[m] for r in rs]) for m in metrics}
        summary[arm] = avg
        lines.append(f"| {arm} | {s['unit']} | {s['lr']} | {s['clip']} | {avg['final']:.4f} | {avg['auc']:.4f} | "
                     f"{avg['zero_pos']:.3f} / {avg['zero_neg']:.3f} | {avg['kl']:.2e} | {avg['upd']:.2e} | "
                     f"{avg['cos_vs_episode']:.4f} | {avg['rel_vs_episode']:.4f} |")
    lines += ["", "## Paired differences vs A* (arm - A*), final reward and AUC", "",
              "| arm | metric | mean diff | 95% t CI | 95% bootstrap CI | sd | p (t) | Holm p | n |",
              "|---|---|---|---|---|---|---|---|---|"]
    contrasts = []
    for arm in order[1:]:
        if arm not in by:
            continue
        seeds = sorted(set(by[arm]) & set(base))
        for metric in ("final", "auc"):
            d = [by[arm][s][metric] - base[s][metric] for s in seeds]
            m, lo, hi, sd, p = tstats(d)
            blo, bhi = boot(d)
            contrasts.append([arm, metric, m, lo, hi, blo, bhi, sd, p, len(d)])
    # Holm over the final-reward contrasts (8 non-G arms)
    fin = sorted([c for c in contrasts if c[1] == "final" and c[0] != "G"], key=lambda c: c[8])
    holm = {}
    k = len(fin)
    running = 0.0
    for i, c in enumerate(fin):
        running = max(running, min(1.0, (k - i) * c[8]))
        holm[c[0]] = running
    for c in contrasts:
        hp = holm.get(c[0]) if c[1] == "final" else None
        lines.append(f"| {c[0]} | {c[1]} | {c[2]:+.4f} | [{c[3]:+.4f}, {c[4]:+.4f}] | [{c[5]:+.4f}, {c[6]:+.4f}] | "
                     f"{c[7]:.4f} | {c[8]:.2g} | {'' if hp is None else f'{hp:.2g}'} | {c[9]} |")
    if "G" in by:
        gd = [abs(by["G"][s]["final"] - base[s]["final"]) for s in sorted(set(by["G"]) & set(base))]
        lines += ["", f"G vs A*: max |final diff| over seeds = {max(gd):.3e} (identical gradients; any nonzero value is "
                      "float summation-order rounding amplified over 600 iterations)"]
    drift = load("drift.jsonl")
    if drift:
        lines += ["", "## Drift sensitivity (selected configs, not retuned; seeds 200-209)", "",
                  "| M | arm | final | zeroed | KL | E - A* final (95% t CI) | H - A* final (95% t CI) |", "|---|---|---|---|---|---|---|"]
        dby = {}
        for r in drift:
            _, arm, M = r["tag"].split(":")
            dby.setdefault(M, {}).setdefault(arm, {})[r["seed"]] = r
        for M in sorted(dby):
            for arm in ("A*", "E", "H"):
                rs = list(dby[M].get(arm, {}).values())
                if not rs:
                    continue
                extra = ""
                if arm == "A*":
                    cells = []
                    for other in ("E", "H"):
                        ss = sorted(set(dby[M].get(other, {})) & set(dby[M]["A*"]))
                        if ss:
                            m, lo, hi, _, _ = tstats([dby[M][other][s]["final"] - dby[M]["A*"][s]["final"] for s in ss])
                            cells.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                        else:
                            cells.append("")
                    extra = " | ".join(cells)
                else:
                    extra = " | "
                lines.append(f"| {M} | {arm} | {mean([r['final'] for r in rs]):.4f} | {mean([r['zero_all'] for r in rs]):.3f} | "
                             f"{mean([r['kl'] for r in rs]):.2e} | {extra} |")
    (RES / "E3_RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "tune":
        run_many(tune_cfgs(), RES / "tune.jsonl")
    elif stage == "tune_ext":
        run_many(ext_cfgs(), RES / "tune_ext.jsonl")
    elif stage == "select":
        select()
    elif stage == "eval":
        sel, _ = select()
        run_many(eval_cfgs(sel), RES / "eval.jsonl")
    elif stage == "drift":
        sel = json.loads((RES / "selection.json").read_text())["selected"]
        run_many(drift_cfgs(sel), RES / "drift.jsonl")
    elif stage == "analyze":
        analyze()
