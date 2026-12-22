"""E8 analysis: does the storage discrepancy accumulate along an online trajectory faster than noise?

  .venv/bin/python experiments/e8_online/analyze_e8.py runs/<tag> [runs/<tag> ...] [--e7 <analysis.json>]
  .venv/bin/python experiments/e8_online/analyze_e8.py runs/recon --recon-vs runs/episode

Per iteration t (minibatch 1, one Adam step off-policy) the run logs
  Delta_t = g_turn - g_episode            (counterfactual, same data and parameters)
  xi_t    = (mean of groups 1-4 - mean of groups 5-8) / 2 of g_episode
            (mean zero; covariance = Sigma_G / 8, the sampling covariance of the 8-group minibatch)
with exact norms per iteration, exact running sums, and a CountSketch of each vector.

Exact:  U_D  = (|sum_t Delta_t|^2 - sum_t |Delta_t|^2) / (T(T-1))   mean of <Delta_s, Delta_t>, s != t
        U_xi = the same for xi (control: expectation 0)
        V    = mean_t |xi_t|^2                                       (= tr Sigma_G / 8)
Accumulation horizon (THEORY §10.4, with the bias allowed to change along the trajectory):
        E|sum_{t<=T} Delta_t|^2 ~ T^2 U_D + T (mean |Delta_t|^2 - U_D),  E|sum_{t<=T} xi_t|^2 = T V,
        so the systematic part of the accumulated discrepancy equals the accumulated noise at
        T* = V / U_D steps (n* = 8 T* groups), and the whole accumulated discrepancy (systematic
        plus its own fluctuation) reaches the accumulated noise at T_cross = 1 + (V - m) / U_D,
        m = mean |Delta_t|^2 (the quantity E4's 15-26 steps described).
Uncertainty: delete-one-iteration jackknife (cross terms from the sketch). Iterations are not
independent along one trajectory (the parameters carry over); the jackknife treats them as
exchangeable, which is stated as a limitation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

Z95 = 1.959964
E4_T = (15.0, 26.0)


def load(run_dir):
    """Returns the log, the sketched Gram of (Delta, xi, g_ep) over iterations (T, T, 3) and the
    exact |sum Delta|^2, |sum xi|^2. From the sketch and sums if present, else from stats.npz."""
    run_dir = Path(run_dir)
    log = [json.loads(l) for l in (run_dir / "log.jsonl").read_text().splitlines()]
    T = len(log)
    if (run_dir / "sketch.f32").exists():
        sk = np.fromfile(run_dir / "sketch.f32", dtype=np.float32)
        K = sk.size // (T * 3)
        assert sk.size == T * 3 * K, (sk.size, T)
        sk = sk.reshape(T, 3, K).astype(np.float64)
        gram = np.einsum("tik,sik->tsi", sk, sk)
        S = torch.load(run_dir / "sums.pt")
        S2 = {"delta": float(S["delta"].double().norm() ** 2), "xi": float(S["xi"].double().norm() ** 2)}
        np.savez_compressed(run_dir / "stats.npz", gram=gram, S2_delta=S2["delta"], S2_xi=S2["xi"])
    else:
        z = np.load(run_dir / "stats.npz")
        gram, S2 = z["gram"], {"delta": float(z["S2_delta"]), "xi": float(z["S2_xi"])}
    return log, gram, S2


def u_and_jack(norm2, S2, G):
    """norm2: exact |x_t|^2 (T,); S2: exact |sum x_t|^2; G: (T, T) sketched Gram over iterations."""
    T = len(norm2)
    D = norm2.sum()
    U = (S2 - D) / (T * (T - 1))
    r = G.sum(1)  # <x_t, S> from the sketch
    pv = []
    for t in range(T):
        S2t = S2 - 2 * r[t] + norm2[t]
        Dt = D - norm2[t]
        pv.append((S2t - Dt) / ((T - 1) * (T - 2)))
    pv = np.array(pv)
    se = math.sqrt((T - 1) / T * ((pv - pv.mean()) ** 2).sum())
    return float(U), float(se), pv


def analyze(run_dir, e7=None):
    log, gram, S2 = load(run_dir)
    T = len(log)
    nD = np.array([r["delta_norm"] ** 2 for r in log])
    nX = np.array([r["xi_norm"] ** 2 for r in log])
    UD, seD, pvD = u_and_jack(nD, S2["delta"], gram[:, :, 0])
    UX, seX, _ = u_and_jack(nX, S2["xi"], gram[:, :, 1])
    V = float(nX.mean())
    seV = float(nX.std(ddof=1) / math.sqrt(T))
    # T* = V / U_D with a jackknife interval on U_D / V
    th = UD / V
    se_th = math.sqrt((seD / V) ** 2 + (UD * seV / V ** 2) ** 2)
    lo, hi = th - Z95 * se_th, th + Z95 * se_th
    Tci = [1 / hi if hi > 0 else float("inf"), 1 / lo if lo > 0 else float("inf")]
    # Expected crossing of |sum Delta|^2 and |sum xi|^2 (E4's T_c, THEORY 10.4):
    #   T^2 U + T (m - U) = T V  =>  T_cross = 1 + (V - m) / U,  m = mean |Delta_t|^2.
    # Interval: delete-one-iteration jackknife on inv = U / (V - m), inverted.
    m = float(nD.mean())
    loo_V = (nX.sum() - nX) / (T - 1)
    loo_m = (nD.sum() - nD) / (T - 1)
    inv_full = UD / (V - m) if V != m else float("nan")
    inv_loo = pvD / (loo_V - loo_m)
    se_inv = math.sqrt((T - 1) / T * ((inv_loo - inv_loo.mean()) ** 2).sum())
    lo_i, hi_i = inv_full - Z95 * se_inv, inv_full + Z95 * se_inv
    Tx = 1 + 1 / inv_full if inv_full > 0 else float("inf")
    Txci = [1 + 1 / hi_i if hi_i > 0 else float("inf"), 1 + 1 / lo_i if lo_i > 0 else float("inf")]
    # lag structure of <Delta_s, Delta_t> (sketch off-diagonals): does the bias decorrelate as theta moves?
    G = gram[:, :, 0]
    lags = {}
    for L in (1, 2, 4, 8, 16):
        if L < T:
            v = np.array([G[t, t + L] for t in range(T - L)])
            lags[str(L)] = {"mean_dot": float(v.mean()), "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan"),
                            "mean_cos": float(np.mean([G[t, t + L] / math.sqrt(nD[t] * nD[t + L]) for t in range(T - L)]))}
    curve = [{"t": r["iter"] + 1, "acc_delta2": r["acc_delta_norm"] ** 2, "acc_xi2": r["acc_xi_norm"] ** 2} for r in log]
    cross = next((c["t"] for c in curve if c["acc_delta2"] >= c["acc_xi2"]), None)
    res = {"run": str(run_dir), "arm": log[0]["arm"], "iterations": T,
           "reward_mean_first_last": [log[0]["reward_mean"], log[-1]["reward_mean"]],
           "clip_episode_mb1": {"mean": float(np.mean([r["clip_episode"] for r in log])),
                                "min": float(min(r["clip_episode"] for r in log)), "max": float(max(r["clip_episode"] for r in log))},
           "clip_turn_mb1_mean": float(np.mean([r["clip_turn"] for r in log])),
           "U_delta": UD, "U_delta_se": seD, "z_delta": UD / seD if seD > 0 else float("nan"),
           "systematic_part_persists": bool(seD > 0 and UD / seD > 1.6449),
           "U_xi": UX, "U_xi_se": seX, "xi_control_ok": bool(abs(UX) <= Z95 * seX) if seX > 0 else None,
           "V_noise_per_step": V, "mean_delta2_per_step": float(nD.mean()),
           "rho2_per_step": float(nD.mean() / V),
           "T_star_steps": 1 / th if th > 0 else float("inf"), "T_star_ci": Tci,
           "n_star_groups": 8 / th if th > 0 else float("inf"),
           "T_cross_steps": Tx, "T_cross_ci": Txci, "inv_T_cross_minus_1": inv_full, "inv_T_cross_minus_1_se": se_inv,
           # E4's 15-26 steps were a crossing of accumulated difference and accumulated noise: compare to T_cross
           "E4_prediction_15_26": ("consistent" if (Txci[0] <= E4_T[1] and Txci[1] >= E4_T[0]) else "fails"),
           "observed_crossing_iteration": cross, "lags": lags, "curve": curve}
    if any("verl_episode_stat_max_abs_diff" in r for r in log):
        res["verl_episode_stat_max_abs_diff"] = max(r.get("verl_episode_stat_max_abs_diff", 0.0) for r in log)
    if e7:
        a = json.loads(Path(e7).read_text())
        t = a["units"]["turn"]
        res["e7_fixed_theta"] = {"n_star": t["n_star"], "n_star_ci": t["n_star_ci"], "T_star_at_8_groups": t["n_star"] / 8,
                                 "Tc_at_8": t.get("Tc_at_8"), "Tc_at_8_ci": t.get("Tc_at_8_ci"), "source": e7}
    return res


def recon_vs_episode(recon_dir, episode_dir):
    """End-to-end check of the correction: recon arm (turn rows + episode statistic rebuilt from
    stored ids) against the episode arm. Credits are asserted equal to rel <= 1e-5 inside the run;
    here: are the rollouts identical (token ids), and how far apart are the parameters?"""
    lr_ = [json.loads(l) for l in (Path(recon_dir) / "log.jsonl").read_text().splitlines()]
    le_ = [json.loads(l) for l in (Path(episode_dir) / "log.jsonl").read_text().splitlines()]
    T = min(len(lr_), len(le_))
    same = [lr_[t].get("rollout_sha1") is not None and lr_[t].get("rollout_sha1") == le_[t].get("rollout_sha1")
            for t in range(T)]
    fp = [abs(lr_[t]["param_fingerprint"] - le_[t]["param_fingerprint"]) for t in range(T)]
    out = {"iterations_compared": T, "rollouts_identical": same, "param_fingerprint_abs_diff": fp,
           "recon_credit_rel_diff_max": max(r.get("recon_credit_rel_diff_max", float("nan")) for r in lr_[:T]),
           "verl_episode_stat_max_abs_diff": max(r.get("verl_episode_stat_max_abs_diff", float("nan")) for r in lr_[:T])}
    a, b = Path(recon_dir) / "state_it3.pt", Path(episode_dir) / "state_it3.pt"
    if a.exists() and b.exists():
        sa, sb = torch.load(a), torch.load(b)
        num = sum(float((sa[k].double() - sb[k].double()).norm() ** 2) for k in sa)
        den = sum(float(sb[k].double().norm() ** 2) for k in sb)
        out["state_it3_rel_l2_diff"] = math.sqrt(num / den)
        out["state_it3_bitwise_equal"] = all(torch.equal(sa[k], sb[k]) for k in sa)
        # for scale: the distance either arm moved from theta_0 (pretrained GPT-2; Adam warm-up is at lr 0)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e4_gpt2_replay"))
            import game
            s0 = game.load()[1].state_dict()
            moved = sum(float((sb[k].double() - s0[k].double()).norm() ** 2) for k in sb if k in s0)
            out["state_it3_diff_over_distance_moved"] = math.sqrt(num / moved) if moved > 0 else float("nan")
        except Exception as e:  # reported, not fatal
            out["state_it3_diff_over_distance_moved"] = f"not computed: {e!r}"
    return out


def report(res):
    f = lambda x: "inf" if x == float("inf") else (f"{x:.3g}" if isinstance(x, float) else str(x))
    L = [f"## E8 {res['arm']} arm: {res['iterations']} iterations ({res['run']})", "",
         f"- clip fraction at minibatch 1 (episode unit, all tokens): mean {f(res['clip_episode_mb1']['mean'])} "
         f"(range {f(res['clip_episode_mb1']['min'])}–{f(res['clip_episode_mb1']['max'])}); turn unit {f(res['clip_turn_mb1_mean'])}",
         f"- mean <Delta_s, Delta_t> (s != t): {f(res['U_delta'])} ± {f(res['U_delta_se'])} (z {f(res['z_delta'])}): "
         f"systematic part persists along the trajectory: **{res['systematic_part_persists']}**",
         f"- control, same for xi: {f(res['U_xi'])} ± {f(res['U_xi_se'])} (within 1.96 SE of 0: {res['xi_control_ok']})",
         f"- noise per step V = mean |xi|^2 = {f(res['V_noise_per_step'])}; mean |Delta|^2 per step {f(res['mean_delta2_per_step'])} "
         f"(rho^2 per step {f(res['rho2_per_step'])})",
         f"- horizon T* = V / U = **{f(res['T_star_steps'])} steps** (95% CI {f(res['T_star_ci'][0])}–{f(res['T_star_ci'][1])}); "
         f"n* = 8 T* = {f(res['n_star_groups'])} groups",
         f"- expected crossing of |sum Delta|^2 and |sum xi|^2: T_cross = 1 + (V - m)/U = **{f(res['T_cross_steps'])} steps** "
         f"(95% CI {f(res['T_cross_ci'][0])}–{f(res['T_cross_ci'][1])})",
         f"- E4's 15–26-step prediction (a crossing, compared with T_cross): **{res['E4_prediction_15_26']}**",
         f"- observed: |sum Delta|^2 first reaches |sum xi|^2 at iteration {res['observed_crossing_iteration']} (one trajectory; descriptive)"]
    if "e7_fixed_theta" in res:
        e = res["e7_fixed_theta"]
        L.append(f"- E7 at fixed theta: n* {f(e['n_star'])} groups (CI {f(e['n_star_ci'][0])}–{f(e['n_star_ci'][1])}), "
                 f"i.e. T* {f(e['T_star_at_8_groups'])} steps at 8 groups; predicted crossing T_c(8) {f(e['Tc_at_8'])} "
                 f"(CI {f(e['Tc_at_8_ci'][0]) if e['Tc_at_8_ci'] else 'n/a'}–{f(e['Tc_at_8_ci'][1]) if e['Tc_at_8_ci'] else 'n/a'})")
    if "verl_episode_stat_max_abs_diff" in res:
        L.append(f"- verl's compute_episode_log_ratio from stored episode ids vs direct episode statistic: max |diff| "
                 f"{res['verl_episode_stat_max_abs_diff']:.3g}")
    if "recon_vs_episode" in res:
        r = res["recon_vs_episode"]
        L.append(f"- correction end to end vs episode arm ({r['iterations_compared']} iterations): rollouts identical "
                 f"{r['rollouts_identical']}; credit rel. diff max {f(r['recon_credit_rel_diff_max'])}; verl statistic max |diff| "
                 f"{f(r['verl_episode_stat_max_abs_diff'])}; parameters after 3 iterations: rel. L2 diff "
                 f"{f(r.get('state_it3_rel_l2_diff', float('nan')))}, bitwise {r.get('state_it3_bitwise_equal')}, "
                 f"diff / distance moved {f(r.get('state_it3_diff_over_distance_moved', float('nan')))}")
    L.append("- lag structure of <Delta_s, Delta_t>: " + "; ".join(
        f"lag {k}: {f(v['mean_dot'])} ± {f(v['se'])} (cos {f(v['mean_cos'])})" for k, v in res["lags"].items()))
    return "\n".join(L)


if __name__ == "__main__":
    args = sys.argv[1:]
    e7 = None
    if "--e7" in args:
        k = args.index("--e7")
        e7 = args[k + 1]
        args = args[:k] + args[k + 2:]
    recon_vs = None
    if "--recon-vs" in args:
        k = args.index("--recon-vs")
        recon_vs = args[k + 1]
        args = args[:k] + args[k + 2:]
    out = []
    for rd in args:
        res = analyze(rd, e7)
        if recon_vs:
            res["recon_vs_episode"] = recon_vs_episode(rd, recon_vs)
        (Path(rd) / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
        md = report(res)
        (Path(rd) / "ANALYSIS.md").write_text(md + "\n")
        out.append(md)
    print("\n\n".join(out))
