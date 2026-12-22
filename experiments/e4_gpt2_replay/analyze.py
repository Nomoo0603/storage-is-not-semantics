"""E4 offline analysis (PROTOCOL.md, including amendment 1 and deviation 3).

  .venv/bin/python experiments/e4_gpt2_replay/analyze.py
Writes results/E4_RESULTS.md and results/analysis.json. Reads results/<run>.json,
results/baseline_<run>.json (if present) and results/arrays/*.pt. Set E4_RES to read another
results directory (used only for the smoke test on a tiny random model).

Analysis rules fixed before any replay result existed (amendment 1, written 2026-12-17):
- P1, P2: implementation checks (gate), not predictions.
- P3 ordering and P6: reported, not counted as evidence.
- P5 (confirmatory form): Spearman(D_c, D) within each of turn, random, fixed16, over all
  (run, k >= 1, parameter-space mode) points. Pass if > 0.8 in each. Pooled version reported as weak.
- P7 (de-confounded): episodes with >= 2 turns and A != 0; Spearman(n_turns, per-episode credit
  discrepancy) separately for A > 0 and A < 0, per recompute condition with k >= 1.
  Aggregation rule (fixed here, before results): "holds" iff rho > 0 in both strata in every such
  condition; otherwise the fraction is reported.
- Decision rules per (run, k >= 1, mode with parameter-space metrics, R in turn/random/fixed16/token):
  material if D >= N_mb; negligible if D < 0.1 N_mb; sub-noise otherwise (N_mb from the baseline job;
  halves N if no baseline). Coherence (turn only): excess = mean offdiag cos(Delta) - mean offdiag
  cos(g0) (baseline); coherent if excess >= 0.1. Horizon T* = (N_mb / D)^2, flagged if <= 100.
- Realism band: episode-unit zeroed fraction (recompute, k >= 1) in [0.05, 0.30] = in band.
- rollout mode: labelled; k = 0 per-token delta statistics reported next to it.
- Mismatch model: in-sample (as before) and out-of-sample (fit on even episodes, predict odd),
  both exploratory.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch
from scipy.stats import multivariate_normal, norm, spearmanr

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("E4_RES", HERE / "results"))
sys.path.insert(0, str(HERE))
EPS = (3e-4, 4e-4)
REPS = ["turn", "random", "fixed16", "token", "recon", "ppo_token"]
STORAGE = ["turn", "random", "fixed16", "token"]
BAND = (0.05, 0.30)


def runs():
    return {p.stem: json.loads(p.read_text()) for p in sorted(RES.glob("*_lr*.json")) if not p.stem.startswith("baseline_")}


def baselines():
    return {p.stem[len("baseline_"):]: json.loads(p.read_text()) for p in sorted(RES.glob("baseline_*_lr*.json"))}


def fmt(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    if abs(x) != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4):
        return f"{x:.2e}"
    return f"{x:.{nd}f}"


def has_param(q, rep="turn"):
    return "D" in q.get(rep, {})


def param_modes(r):
    return r["meta"].get("param_modes", ["recompute", "rollout"])


def band_label(z):
    return "in band" if BAND[0] <= z <= BAND[1] else ("under-drifted" if z < BAND[0] else "over-drifted")


# ----------------------------------------------------------------------------- tables
def main_table(R, B):
    L = ["| run | k | old | drift band (ep. zeroed) | tok δ std | ICC turn | N halves | N_mb | D turn | C turn | D random | D fixed16 | D token | D recon | D ppo_token | D_c turn | clip-mismatch turn | mismatch share turn | zeroed ep / turn |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, r in R.items():
        for pt in r["points"]:
            for m in ("recompute", "rollout"):
                q = pt["per"][m]
                d = q["drift"]
                nmb = None
                if tag in B and m in B[tag]["points"][pt["k"]]["per"]:
                    nmb = B[tag]["points"][pt["k"]]["per"][m]["noise_N_mb"]
                g = lambda rep, f: q.get(rep, {}).get(f)
                ez = q["episode"]["zeroed"]
                lab = band_label(ez) if (m == "recompute" and pt["k"] >= 1) else ("label: GPT-2 bf16 sampler" if m == "rollout" else "k=0")
                L.append(f"| {tag} | {pt['k']} | {m} | {lab} ({fmt(ez, 3)}) | {fmt(d['tok_std'])} | {fmt(d['icc_turn'], 3)} | "
                         f"{fmt(q.get('noise_N'), 3)} | {fmt(nmb, 3)} | {fmt(g('turn', 'D'))} | {fmt(g('turn', 'C'))} | "
                         f"{fmt(g('random', 'D'))} | {fmt(g('fixed16', 'D'))} | {fmt(g('token', 'D'))} | {fmt(g('recon', 'D'))} | "
                         f"{fmt(g('ppo_token', 'D'))} | {fmt(g('turn', 'D_c'))} | {fmt(g('turn', 'clip_mismatch'), 3)} | "
                         f"{fmt(g('turn', 'mismatch_share'), 3)} | {fmt(ez, 3)} / {fmt(g('turn', 'zeroed'), 3)} |")
    return L


def predictions(R):
    out, L = {}, []
    get = lambda t, k, m, rep, f: R[t]["points"][k]["per"][m].get(rep, {}).get(f)
    p1 = [get(t, 0, "recompute", rep, "D") for t in R for rep in ("turn", "random", "fixed16", "token", "recon")]
    p2 = [get(t, pt["k"], m, "recon", "D") for t, r in R.items() for pt in r["points"] for m in param_modes(r)]
    out["P1_max_D"] = max(x for x in p1 if x is not None)
    out["P2_max_D"] = max(x for x in p2 if x is not None)
    out["gate_pass"] = out["P1_max_D"] <= 1e-4 and out["P2_max_D"] <= 1e-4
    nontriv = [(t, pt["k"], m) for t, r in R.items() for pt in r["points"] for m in param_modes(r)
               if not (m == "recompute" and pt["k"] == 0)]
    pos = [all((get(t, k, m, r, "D") or 0) > 0 for r in STORAGE) for t, k, m in nontriv]
    order_ok = [get(t, k, m, "token", "D") >= max(get(t, k, m, r, "D") for r in ("turn", "random", "fixed16")) - 1e-12
                for t, k, m in nontriv]
    out["P3_positive_frac"] = sum(pos) / len(pos) if pos else None
    out["P3_token_largest_frac"] = sum(order_ok) / len(order_ok) if order_ok else None
    mono = []
    for t, r in R.items():
        ds = [r["points"][k]["per"]["recompute"]["turn"]["D"] for k in range(1, len(r["points"]))]
        mono.append(all(a <= b for a, b in zip(ds, ds[1:])))
    out["P4_monotone_in_k_frac"] = sum(mono) / len(mono) if mono else None
    lr_cmp = []
    for ds in ("full", "compact"):
        a, b = R.get(f"{ds}_lr1e-06"), R.get(f"{ds}_lr1e-05")
        if a and b:
            for k in range(1, min(len(a["points"]), len(b["points"]))):
                lr_cmp.append(b["points"][k]["per"]["recompute"]["turn"]["D"] > a["points"][k]["per"]["recompute"]["turn"]["D"])
    out["P4_larger_lr_larger_D_frac"] = sum(lr_cmp) / len(lr_cmp) if lr_cmp else None
    # P5 confirmatory: within representation
    out["P5_within"] = {}
    for rep in ("turn", "random", "fixed16"):
        xs = [get(t, k, m, rep, "D_c") for t, k, m in nontriv]
        ys = [get(t, k, m, rep, "D") for t, k, m in nontriv]
        out["P5_within"][rep] = {"rho": spearmanr(xs, ys).statistic if len(xs) > 2 else None, "n": len(xs)}
    rhos = [v["rho"] for v in out["P5_within"].values()]
    out["P5_pass"] = all(x is not None and x > 0.8 for x in rhos)
    xs = [get(t, k, m, rep, "D_c") for t, k, m in nontriv for rep in STORAGE]
    ys = [get(t, k, m, rep, "D") for t, k, m in nontriv for rep in STORAGE]
    out["P5_pooled_weak"] = spearmanr(xs, ys).statistic if len(xs) > 2 else None
    shares = [get(t, k, m, rep, "mismatch_share") for t, k, m in nontriv for rep in STORAGE
              if (get(t, k, m, rep, "D_c") or 0) > 1e-9]
    out["P6_frac_share_gt_0.8"] = sum(s > 0.8 for s in shares) / len(shares) if shares else None
    out["P6_median_share"] = sorted(shares)[len(shares) // 2] if shares else None
    v = lambda ok: "holds" if ok else "fails"
    vn = lambda x: "n/a (condition missing)" if x is None else v(x == 1)
    L += ["| item | status | statistic | value | verdict |", "|---|---|---|---|---|",
          f"| P1 k=0 recompute: all GSPO units equal | gate (implementation check) | max D | {fmt(out['P1_max_D'])} | {v(out['P1_max_D'] <= 1e-5)} |",
          f"| P2 corrected = episode | gate (implementation check) | max D | {fmt(out['P2_max_D'])} | {v(out['P2_max_D'] <= 1e-5)} |",
          f"| P3 D > 0 off-policy | reported, not counted | fraction | {fmt(out['P3_positive_frac'], 3)} | {v(out['P3_positive_frac'] == 1)} |",
          f"| P3 token unit largest | reported, not counted | fraction | {fmt(out['P3_token_largest_frac'], 3)} | {v(out['P3_token_largest_frac'] == 1)} |",
          f"| P4 D rises with k (recompute) | prediction | fraction of runs | {fmt(out['P4_monotone_in_k_frac'], 3)} | {v(out['P4_monotone_in_k_frac'] == 1)} |",
          f"| P4 D larger at lr 1e-5 than 1e-6 | prediction | fraction of (dataset, k) | {fmt(out['P4_larger_lr_larger_D_frac'], 3)} | {vn(out['P4_larger_lr_larger_D_frac'])} |"]
    for rep, s in out["P5_within"].items():
        L.append(f"| P5 D_c predicts D, within {rep} | confirmatory | Spearman (n={s['n']}) | {fmt(s['rho'], 3)} | {v(s['rho'] is not None and s['rho'] > 0.8)} |")
    L += [f"| P5 pooled across representations | weak (token dominates) | Spearman | {fmt(out['P5_pooled_weak'], 3)} | – |",
          f"| P6 mismatch share > 0.8 | reported, not counted | fraction; median | {fmt(out['P6_frac_share_gt_0.8'], 3)}; {fmt(out['P6_median_share'], 3)} | {v((out['P6_frac_share_gt_0.8'] or 0) >= 0.8)} |"]
    return out, L


def arrays(tag, k):
    p = RES / "arrays" / f"{tag}_k{k}.pt"
    return torch.load(p, weights_only=False) if p.exists() else None


def per_episode(R):
    """P7 (de-confounded and unrestricted) from the saved arrays (rep = turn)."""
    rows = []
    for tag in R:
        for k in range(len(R[tag]["points"])):
            a = arrays(tag, k)
            if a is None:
                continue
            for m in ("recompute", "rollout"):
                if m == "recompute" and k == 0:
                    continue
                c0, c1 = a["credits"][f"episode|{m}"], a["credits"][f"turn|{m}"]
                B = int(a["ep"].max()) + 1
                num = torch.zeros(B, dtype=torch.float64).index_add(0, a["ep"], ((c1 - c0) ** 2).double())
                den = torch.zeros(B, dtype=torch.float64).index_add(0, a["ep"], (c0 ** 2).double())
                keep = den > 0
                rel = torch.zeros(B, dtype=torch.float64)
                rel[keep] = (num[keep] / den[keep]).sqrt()
                nt = a["n_turns"].double()
                A = a["A"].double()
                row = {"tag": tag, "k": k, "mode": m,
                       "unrestricted_rho_nturns": float(spearmanr(nt[keep].numpy(), rel[keep].numpy()).statistic),
                       "n_unrestricted": int(keep.sum())}
                for name, sel in (("pos", keep & (nt >= 2) & (A > 0)), ("neg", keep & (nt >= 2) & (A < 0))):
                    n = int(sel.sum())
                    row[f"n_{name}"] = n
                    row[f"rho_{name}"] = float(spearmanr(nt[sel].numpy(), rel[sel].numpy()).statistic) if n > 2 else float("nan")
                row["median_rel"] = float(rel[keep].median())
                rows.append(row)
    rec = [r for r in rows if r["mode"] == "recompute"]
    both = [r["rho_pos"] > 0 and r["rho_neg"] > 0 for r in rec]
    summary = {"P7_conditions": len(rec), "P7_both_strata_positive": sum(both),
               "P7_holds": bool(both) and all(both)}
    L = [f"P7 (de-confounded; recompute, k ≥ 1): ρ > 0 in both strata in {summary['P7_both_strata_positive']}/{summary['P7_conditions']} conditions "
         f"→ {'holds' if summary['P7_holds'] else 'does not hold'}.", "",
         "| run | k | old | n (≥2 turns, A>0) | ρ_s(n_turns) A>0 | n (≥2 turns, A<0) | ρ_s(n_turns) A<0 | unrestricted ρ_s (confounded) | median per-episode rel. credit disc. |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['tag']} | {r['k']} | {r['mode']} | {r['n_pos']} | {fmt(r['rho_pos'], 3)} | {r['n_neg']} | {fmt(r['rho_neg'], 3)} | "
                 f"{fmt(r['unrestricted_rho_nturns'], 3)} | {fmt(r['median_rel'])} |")
    return rows, summary, L


def drift_stats(R):
    """Per (run, k): k3 KL, |delta| quantiles, A != 0 episodes; rollout-mode delta at k = 0 (from arrays)."""
    rows, L = [], ["| run | k | old | k3 KL (mean e^δ−1−δ) | median abs δ | p90 abs δ | max abs δ | episodes with A≠0 / total |",
                   "|---|---|---|---|---|---|---|---|"]
    for tag in R:
        for k in range(len(R[tag]["points"])):
            a = arrays(tag, k)
            if a is None:
                continue
            nz_ep = int((a["A"] != 0).sum())
            for m in ("recompute", "rollout"):
                old = a["old_recompute"] if m == "recompute" else a["old_rollout"]
                d = (a["cur"] - old).double()
                ad = d.abs()
                q = torch.quantile(ad, torch.tensor([0.5, 0.9], dtype=torch.float64)) if ad.numel() < 16_000_000 else None
                row = {"tag": tag, "k": k, "mode": m, "k3": float((d.exp() - 1 - d).mean()),
                       "med_abs": float(q[0]), "p90_abs": float(q[1]), "max_abs": float(ad.max()),
                       "A_nonzero_episodes": nz_ep, "episodes": int(a["A"].numel())}
                rows.append(row)
                L.append(f"| {tag} | {k} | {m} | {fmt(row['k3'])} | {fmt(row['med_abs'])} | {fmt(row['p90_abs'])} | {fmt(row['max_abs'])} | {nz_ep} / {row['episodes']} |")
    return rows, L


def decisions(R, B):
    """Amendment 1, item 5."""
    rows, L = [], []
    rep_check = []
    for tag, r in R.items():
        b = B.get(tag)
        for pt in r["points"]:
            k = pt["k"]
            for m in param_modes(r):
                q = pt["per"][m]
                if b is not None and m in b["points"][k]["per"]:
                    bq = b["points"][k]["per"][m]
                    rep_check.append({"tag": tag, "k": k, "mode": m,
                                      "g0_rel": abs(bq["g0_norm"] - q["g0_norm"]) / q["g0_norm"],
                                      "N_rel": abs(bq["noise_N_halves"] - q["noise_N"]) / q["noise_N"]})
                if k == 0:
                    continue
                n_ref = b["points"][k]["per"][m]["noise_N_mb"] if (b is not None and m in b["points"][k]["per"]) else None
                src = "N_mb" if n_ref is not None else "N halves (no baseline)"
                n_use = n_ref if n_ref is not None else q["noise_N"]
                for rep in STORAGE:
                    D = q[rep]["D"]
                    cls = "material" if D >= n_use else ("negligible" if D < 0.1 * n_use else "sub-noise")
                    rows.append({"tag": tag, "k": k, "mode": m, "rep": rep, "D": D, "N": n_use, "N_source": src,
                                 "ratio": D / n_use, "class": cls, "T_star": (n_use / D) ** 2 if D > 0 else float("inf"),
                                 "band": band_label(q["episode"]["zeroed"]) if m == "recompute" else "rollout (labelled)"})
    # coherence (turn only)
    coh = []
    for tag, r in R.items():
        b = B.get(tag)
        for m, M in r.get("bias_coherence_turn", {}).items():
            off = [M[i][j] for i in range(len(M)) for j in range(len(M)) if i < j]
            base = None
            if b is not None and m in b.get("g0_coherence_k_ge_1", {}):
                G = b["g0_coherence_k_ge_1"][m]
                base = [G[i][j] for i in range(len(G)) for j in range(len(G)) if i < j]
            mo = sum(off) / len(off) if off else None
            mb = sum(base) / len(base) if base else None
            exc = (mo - mb) if (mo is not None and mb is not None) else None
            coh.append({"tag": tag, "mode": m, "mean_cos_delta": mo, "mean_cos_g0": mb, "excess": exc,
                        "coherent": (exc is not None and exc >= 0.1)})
    cohmap = {(c["tag"], c["mode"]): c for c in coh}
    for row in rows:
        c = cohmap.get((row["tag"], row["mode"])) if row["rep"] == "turn" else None
        row["coherent"] = c["coherent"] if c else None
        row["T_star_relevant"] = bool(row["class"] == "sub-noise" and row["coherent"] and row["T_star"] <= 100)
    L += ["Replication check (baseline job vs run): max relative difference "
          + (f"g0 norm {max(x['g0_rel'] for x in rep_check):.2e}, halves N {max(x['N_rel'] for x in rep_check):.2e} "
             f"over {len(rep_check)} points (criterion 1e-6)." if rep_check else "not available (no baseline output)."), "",
          "| run | k | old | R | D | noise ref | D / noise | class | coherent (turn) | T* = (N/D)² | drift band |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['tag']} | {x['k']} | {x['mode']} | {x['rep']} | {fmt(x['D'])} | {fmt(x['N'], 3)} ({x['N_source']}) | {fmt(x['ratio'], 3)} | "
                 f"{x['class']} | {'–' if x['coherent'] is None else ('yes' if x['coherent'] else 'no')} | {fmt(x['T_star'], 2)} | {x['band']} |")
    L += ["", "| run | old | mean cos(Δ_k, Δ_k′) | baseline mean cos(g0_k, g0_k′) | excess | coherent (excess ≥ 0.1) |", "|---|---|---|---|---|---|"]
    for c in coh:
        L.append(f"| {c['tag']} | {c['mode']} | {fmt(c['mean_cos_delta'], 3)} | {fmt(c['mean_cos_g0'], 3)} | {fmt(c['excess'], 3)} | "
                 f"{'–' if c['excess'] is None else ('yes' if c['coherent'] else 'no')} |")
    return {"rows": rows, "coherence": coh, "replication": rep_check}, L


# ----------------------------------------------------------------------------- mismatch model
def bvn_mismatch(mu, var_u, var_t, cov, b):
    """P(unit and episode means on opposite sides of b) under a bivariate normal."""
    if var_u <= 0 or var_t <= 0:
        return 0.0
    corr = max(min(cov / math.sqrt(var_u * var_t), 0.999999), -0.999999)
    zu, zt = (b - mu) / math.sqrt(var_u), (b - mu) / math.sqrt(var_t)
    both_below = multivariate_normal.cdf([zu, zt], mean=[0, 0], cov=[[1, corr], [corr, 1]])
    return float(norm.cdf(zu) + norm.cdf(zt) - 2 * both_below)


def _zeroed(d, units, A):
    uid, inv = torch.unique(units, return_inverse=True)
    s = torch.zeros(len(uid), dtype=torch.float64).index_add(0, inv, d)
    c = torch.zeros(len(uid), dtype=torch.float64).index_add(0, inv, torch.ones_like(d))
    mm = (s / c)[inv]
    return ((A > 0) & (mm > math.log(1 + EPS[1]))) | ((A < 0) & (mm < math.log(1 - EPS[0])))


def _predict(d, ep, turn, A_ep, fit_mask, pred_eps):
    """Fit (mu by A sign, sigma^2, rho) on tokens in fit_mask; predict the token-weighted mismatch
    fraction for turns of episodes in pred_eps (A != 0)."""
    from replay import icc_within
    A = A_ep[ep]
    sel = fit_mask & (A != 0)
    sig2 = float(d[sel].var())
    rho = icc_within(d[sel], ep[sel])
    mu = {1: float(d[sel & (A > 0)].mean()) if (sel & (A > 0)).any() else 0.0,
          -1: float(d[sel & (A < 0)].mean()) if (sel & (A < 0)).any() else 0.0}
    tid, tinv = torch.unique(turn, return_inverse=True)
    tsize, esize = torch.bincount(tinv), torch.bincount(ep)
    first = torch.full((len(tid),), -1, dtype=torch.long)
    first.scatter_reduce_(0, tinv, torch.arange(len(tinv)), reduce="amin", include_self=False)
    tot = wsum = 0.0
    for u in range(len(tid)):
        e = int(ep[first[u]])
        a_e = float(A_ep[e])
        if a_e == 0 or e not in pred_eps:
            continue
        kk, n = int(tsize[u]), int(esize[e])
        vu, vt = sig2 * (1 + (kk - 1) * rho) / kk, sig2 * (1 + (n - 1) * rho) / n
        b = math.log(1 + EPS[1]) if a_e > 0 else math.log(1 - EPS[0])
        tot += bvn_mismatch(mu[1 if a_e > 0 else -1], vu, vt, vt, b) * kk
        wsum += kk
    return (tot / wsum if wsum else float("nan")), rho


def mismatch_model(R):
    L = ["Exploratory. In-sample: (μ, σ², ρ) fitted on all episodes. Out-of-sample: fitted on even-indexed episodes, "
         "evaluated on odd-indexed ones.", "",
         "| run | k | old | ρ (ICC within episode, in-sample) | observed mismatch (A≠0 tokens) | predicted in-sample | observed (odd eps) | predicted out-of-sample |",
         "|---|---|---|---|---|---|---|---|"]
    out = []
    for tag in R:
        for k in range(len(R[tag]["points"])):
            a = arrays(tag, k)
            if a is None:
                continue
            for m in ("recompute", "rollout"):
                if m == "recompute" and k == 0:
                    continue
                old = a["old_recompute"] if m == "recompute" else a["old_rollout"]
                d = (a["cur"] - old).double()
                ep, A_ep = a["ep"], a["A"].double()
                A = A_ep[ep]
                nz = A != 0
                turn = a["units"]["turn"]
                mism = _zeroed(d, turn, A) != _zeroed(d, ep, A)
                obs = float(mism[nz].float().mean())
                all_eps = set(range(int(ep.max()) + 1))
                pred_in, rho = _predict(d, ep, turn, A_ep, torch.ones_like(nz), all_eps)
                odd = {e for e in all_eps if e % 2 == 1}
                pred_out, _ = _predict(d, ep, turn, A_ep, (ep % 2 == 0), odd)
                odd_tok = nz & (ep % 2 == 1)
                obs_odd = float(mism[odd_tok].float().mean()) if odd_tok.any() else float("nan")
                out.append({"tag": tag, "k": k, "mode": m, "rho": rho, "obs": obs, "pred_in": pred_in,
                            "obs_odd": obs_odd, "pred_out": pred_out})
                L.append(f"| {tag} | {k} | {m} | {fmt(rho, 3)} | {fmt(obs, 3)} | {fmt(pred_in, 3)} | {fmt(obs_odd, 3)} | {fmt(pred_out, 3)} |")
    ok = [o for o in out if not math.isnan(o["pred_out"]) and not math.isnan(o["obs_odd"])]
    if len(ok) > 2:
        L += ["", f"Out-of-sample across {len(ok)} conditions: Spearman(observed, predicted) = "
              f"{spearmanr([o['obs_odd'] for o in ok], [o['pred_out'] for o in ok]).statistic:.3f}; "
              f"mean |observed − predicted| = {sum(abs(o['obs_odd'] - o['pred_out']) for o in ok) / len(ok):.3f}."]
    return out, L


def main():
    R, B = runs(), baselines()
    if not R:
        print("no results yet")
        return
    pred, Lp = predictions(R)
    ep_rows, p7, Le = per_episode(R)
    drift, Ld = drift_stats(R)
    dec, Ldec = decisions(R, B)
    mm, Lm = mismatch_model(R)
    meta = ["| run | episodes | success | episodes with A=0 | model tokens | parameter-space modes | wall time (s) |",
            "|---|---|---|---|---|---|---|"]
    for t, r in R.items():
        meta.append(f"| {t} | {r['meta']['episodes']} | {r['meta']['success_rate']:.3f} | {r['meta']['zero_adv_episodes']} | "
                    f"{r['meta']['model_tokens']} | {', '.join(param_modes(r))} | {r['secs']:.0f} |")
    num = []
    p = RES / "numerics_full.json"
    if p.exists():
        num = ["```", p.read_text(), "```"]
    gate = "PASSED" if pred["gate_pass"] else "FAILED: results withheld per protocol until the cause is found"
    text = ["# E4 results (generated by analyze.py)", "",
            "Labels: `rollout` mode compares an fp32 trainer with a bf16 GPT-2 sampler whose logits reach ±150–310; it is "
            "not evidence about production bf16-vs-bf16 pipelines (amendment 1, item 7). One rollout batch per dataset: "
            "conditions are pseudo-replicated, so patterns are described, not tested (item 8).", "",
            f"Implementation gate (P1, P2 ≤ 1e-4): **{gate}**.", "",
            "## Runs", *meta, "", "## Predictions and checks", *Lp, "", *Le[:1], "",
            "## Decision rules (amendment 1, item 5)", *Ldec, "",
            "## Drift statistics per minibatch step", *Ld, "",
            "## Per condition", *main_table(R, B), "",
            "## Per-episode decomposition (turn vs episode credits)", *Le[2:], "",
            "## Mismatch model (exploratory)", *Lm, "", "## Storage numerics", *num]
    (RES / "E4_RESULTS.md").write_text("\n".join(text) + "\n")
    (RES / "analysis.json").write_text(json.dumps({"predictions": pred, "P7": p7, "per_episode": ep_rows, "drift": drift,
                                                   "decisions": dec, "mismatch": mm}, indent=1, default=float))
    print("\n".join(text))


if __name__ == "__main__":
    main()
