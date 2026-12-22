"""E3b driver (PROTOCOL_E3b.md).

  .venv/bin/python experiments/e3_calibration/run_e3b.py screen     # stage 1, regimes in order
  .venv/bin/python experiments/e3_calibration/run_e3b.py tune       # stage 2 in the chosen regime
  .venv/bin/python experiments/e3_calibration/run_e3b.py eval       # stage 3
  .venv/bin/python experiments/e3_calibration/run_e3b.py analyze
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e3 import run_many  # noqa: E402
from run_e3 import boot, mean, tstats  # noqa: E402

RES = HERE / "results_e3b"
RES.mkdir(exist_ok=True)
REGIMES = [("R1", 4, 0.05), ("R2", 4, 0.3), ("R3", 8, 0.3)]
LRS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
# Amendment 1 (PROTOCOL_E3b.md, before stage 2): two larger lrs for every arm in stage 2, so a
# tuned optimum at the old edge (0.1) can be seen to be interior or not. Stage 1 is unchanged.
LRS_EXT = [0.2, 0.5]
KS = [1, 4, 16, 64, 256]
TOK = [0.0256, 0.1, 0.2, 0.4, 0.8]
DMULT = [1, 1.25, 1.5, 2, 3, 4]
CAL, EVAL = [100, 101, 102], list(range(200, 230))


def kc(k):
    return [round(3e-4 * k, 10), round(4e-4 * k, 10)]


def tc(e):
    return [round(0.75 * e, 10), e]


def cfg(seed, unit, lr, clip, regime, tag):
    name, ep, noise = regime
    return dict(seed=seed, unit=unit, lr=lr, clip=clip, epochs=ep, noise=noise, diag=False,
                tag=f"{name}:{tag}")


def load(name):
    p = RES / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def table(rows, tag):
    by = {}
    for r in rows:
        if r["tag"] != tag:
            continue
        k = (r["unit"], r["lr"], tuple(r["clip"]) if r["clip"] else None)
        by.setdefault(k, []).append(r)
    return {k: (mean([x["final"] for x in v]), mean([x["auc"] for x in v]), mean([x["zero_all"] for x in v]), len(v))
            for k, v in by.items()}


def best(stat, pred):
    c = [(k, s) for k, s in stat.items() if pred(k) and s[3] == len(CAL)]
    top = max(s[0] for _, s in c)
    k, s = max([(k, s) for k, s in c if s[0] >= top - 0.002], key=lambda ks: ks[1][1])
    return {"unit": k[0], "lr": k[1], "clip": list(k[2]) if k[2] else None, "cal_final": s[0], "cal_auc": s[1],
            "cal_zero": s[2]}


def screen():
    for regime in REGIMES:
        cfgs = [cfg(s, "episode", lr, kc(k), regime, "screen") for s in CAL for lr in LRS for k in KS]
        cfgs += [cfg(s, "episode", lr, None, regime, "screen") for s in CAL for lr in LRS]
        run_many(cfgs, RES / "screen.jsonl")
        st = table(load("screen.jsonl"), f"{regime[0]}:screen")
        bc = best(st, lambda k: k[0] == "episode" and k[2] is not None)
        bn = best(st, lambda k: k[0] == "episode" and k[2] is None)
        gap = bc["cal_final"] - bn["cal_final"]
        rec = {"regime": regime, "best_clipped": bc, "best_noclip": bn, "gap": gap, "pass": gap >= 0.02}
        with (RES / "screen_decisions.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        if gap >= 0.02:
            (RES / "regime.json").write_text(json.dumps(rec))
            return rec
    (RES / "regime.json").write_text(json.dumps({"pass": False}))
    return None


def regime():
    r = json.loads((RES / "regime.json").read_text())
    assert r.get("pass"), "no regime passed stage 1"
    return tuple(r["regime"]), r


def tune():
    reg, rec = regime()
    c = []
    for s in CAL:
        for lr in LRS_EXT:  # amendment 1: episode arm at the extra lrs (stage-1 grid otherwise)
            c += [cfg(s, "episode", lr, kc(k), reg, "tune") for k in KS]
            c.append(cfg(s, "episode", lr, None, reg, "tune"))
        for lr in LRS + LRS_EXT:
            c += [cfg(s, "segment", lr, kc(k), reg, "tune") for k in KS]
            c += [cfg(s, "token", lr, tc(e), reg, "tune") for e in TOK]
            c.append(cfg(s, "segment", lr, None, reg, "tune"))
    run_many(c, RES / "tune.jsonl")
    a = episode_best()[0]
    c = [cfg(s, "segment", a["lr"], [round(a["clip"][0] * m, 12), round(a["clip"][1] * m, 12)], reg, "tune-D")
         for s in CAL for m in DMULT]
    run_many(c, RES / "tune.jsonl")
    return select()


def episode_best():
    """A* and F-ep over stage-1 rows plus the amendment-1 episode rows at LRS_EXT."""
    reg, _ = regime()
    st = table(load("screen.jsonl"), f"{reg[0]}:screen")
    st.update({k: v for k, v in table(load("tune.jsonl"), f"{reg[0]}:tune").items() if k[0] == "episode"})
    return (best(st, lambda k: k[0] == "episode" and k[2] is not None),
            best(st, lambda k: k[0] == "episode" and k[2] is None))


def select():
    reg, rec = regime()
    st = table(load("tune.jsonl"), f"{reg[0]}:tune")
    a_star, f_ep = episode_best()
    sel = {
        "A*": a_star, "F-ep": f_ep,
        "E": best(st, lambda k: k[0] == "segment" and k[2] is not None),
        "F-seg": best(st, lambda k: k[0] == "segment" and k[2] is None),
        "H": best(st, lambda k: k[0] == "token"),
    }
    a = sel["A*"]
    dt = table(load("tune.jsonl"), f"{reg[0]}:tune-D")
    dk, ds = min(dt.items(), key=lambda kv: abs(kv[1][2] - a["cal_zero"]))
    sel["D*"] = {"unit": "segment", "lr": dk[1], "clip": list(dk[2]), "cal_zero": ds[2], "target_zero": a["cal_zero"]}
    sel["B*"] = {"unit": "segment", "lr": a["lr"], "clip": a["clip"]}
    sel["G"] = {"unit": "recon", "lr": a["lr"], "clip": a["clip"]}
    edges = {arm: s for arm, s in sel.items() if s.get("lr") in (LRS[0], LRS_EXT[-1])}
    (RES / "selection.json").write_text(json.dumps({"regime": reg, "selected": sel, "lr_edges": list(edges)}, indent=1))
    print(json.dumps(sel, indent=1))
    return sel


def evaluate():
    reg, _ = regime()
    sel = json.loads((RES / "selection.json").read_text())["selected"]
    c = [cfg(s, v["unit"], v["lr"], v["clip"], reg, f"eval:{arm}") | {"diag": True} for arm, v in sel.items() for s in EVAL]
    run_many(c, RES / "eval.jsonl")


def analyze():
    sel = json.loads((RES / "selection.json").read_text())
    by = {}
    for r in load("eval.jsonl"):
        by.setdefault(r["tag"].split("eval:")[1], {})[r["seed"]] = r
    base = by["A*"]
    lines = [f"# E3b evaluation, regime {sel['regime']} (30 paired seeds)", "", "Selected: " + json.dumps(sel["selected"]), "",
             "| arm | unit | lr | clip | final | AUC | zeroed (A>0/A<0) | KL | last-50 SD | cos vs ep | rel. disc. |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = ["A*", "G", "B*", "D*", "E", "F-ep", "F-seg", "H"]
    for arm in order:
        rs = list(by.get(arm, {}).values())
        if not rs:
            continue
        s = sel["selected"][arm]
        m = lambda f: mean([r[f] for r in rs])
        lines.append(f"| {arm} | {s['unit']} | {s['lr']} | {s['clip']} | {m('final'):.4f} | {m('auc'):.4f} | "
                     f"{m('zero_pos'):.3f}/{m('zero_neg'):.3f} | {m('kl'):.2e} | {m('last50_sd'):.4f} | "
                     f"{m('cos_vs_episode'):.4f} | {m('rel_vs_episode'):.4f} |")
    lines += ["", "| contrast | metric | mean diff | 95% t CI | 95% bootstrap CI | p | Holm p |", "|---|---|---|---|---|---|---|"]
    res = []
    for arm in order[1:]:
        if arm not in by:
            continue
        ss = sorted(set(by[arm]) & set(base))
        for met in ("final", "auc"):
            d = [by[arm][s][met] - base[s][met] for s in ss]
            mm, lo, hi, sd, p = tstats(d)
            blo, bhi = boot(d)
            res.append([arm, met, mm, lo, hi, blo, bhi, p])
    fin = sorted([r for r in res if r[1] == "final" and r[0] != "G"], key=lambda r: r[7])
    holm, run = {}, 0.0
    for i, r in enumerate(fin):
        run = max(run, min(1.0, (len(fin) - i) * r[7]))
        holm[r[0]] = run
    for r in res:
        hp = holm.get(r[0]) if r[1] == "final" else None
        lines.append(f"| {r[0]} - A* | {r[1]} | {r[2]:+.4f} | [{r[3]:+.4f}, {r[4]:+.4f}] | [{r[5]:+.4f}, {r[6]:+.4f}] | "
                     f"{r[7]:.2g} | {'' if hp is None else f'{hp:.2g}'} |")
    (RES / "E3b_RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"screen": screen, "tune": tune, "select": select, "eval": evaluate, "analyze": analyze}[sys.argv[1]]()
