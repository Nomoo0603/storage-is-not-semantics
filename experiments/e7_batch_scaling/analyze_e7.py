"""E7 analysis: systematic part b vs sampling noise of the storage discrepancy (THEORY §10).

  .venv/bin/python experiments/e7_batch_scaling/analyze_e7.py <run_dir> [<run_dir> ...]
       [--predict-from <run_dir>]   (cross-pool prediction of the direct-observation curve)

Per run (one pool, one theta). Exact quantities use the exact running sums S_X and the exact
per-group Gram matrices. The sketch is used only where per-group cross terms are needed:
jackknife row sums, and the direct observation on disjoint batches.

Vectors per group: G (episode-unit gradient) and Delta^R = G^R - G for R in UNITS.
For X, Y:
    U_XY   = (<S_X,S_Y> - sum_g <X_g,Y_g>) / (N(N-1))    unbiased for <E X, E Y>
    trS_X  = (sum_g |X_g|^2 - |S_X|^2 / N) / (N-1)       unbiased for tr Cov(X)
Primary estimand per unit R: theta_R = U_RR / trS_G = 1 / n*_R  (n* in complete groups).
Uncertainty: delete-one-group jackknife (pseudo-values), normal 95% intervals.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
UNITS = ["turn", "perm", "random", "fixed16", "token"]
NAMES = ["G"] + UNITS
PROD_N = 512  # groups: upper end of production GSPO batch sizes (prompts per step)
E4_TC = (15.0, 26.0)  # E4's exploratory T_c, steps of ~8 groups (THEORY 10.4: T_c = (n* - n_x)/n)
Z95 = 1.959964


CHUNK = 1 << 22  # elements per streamed chunk of the exact sums


def exact_SS(sum_files):
    """Exact <S_X, S_Y> (fp64 accumulation) of the per-vector sums, added over runs when pooling.
    The sums (6 x 124M fp32 per run, 3 GB) are memory-mapped and streamed in chunks, so memory
    stays small; the result equals a full-vector fp64 dot product up to summation order."""
    Ss = [torch.load(f, mmap=True) for f in sum_files]
    n = Ss[0][NAMES[0]].numel()
    SS = np.zeros((len(NAMES), len(NAMES)))
    for a in range(0, n, CHUNK):
        b = min(a + CHUNK, n)
        X = torch.stack([sum(S[nm][a:b].double() for S in Ss) for nm in NAMES])
        SS += (X @ X.T).numpy()
    return SS, [int(S["n"]) for S in Ss]


def open_sketch(run_dir, N, M, K):
    """The sketch file as a read-only fp32 memory map (N, M, K)."""
    return np.memmap(Path(run_dir) / "sketch.f32", dtype=np.float32, mode="r", shape=(N, M, K))


def kernels(parts, block=32):
    """Everything the analysis uses from the sketch, as small arrays, from one or more fp32
    sketches (pooled runs are concatenated along groups); fp64 accumulation, streamed in
    blocks of groups:
    R[g, m, n] = <X_g^m, S^n> (row sums), pairwise Gram of G and of Delta^turn (N, N), sketched
    per-group squared norms (N, M) and sketched |S|^2 (M,). These are saved in stats.npz so the
    analysis reruns without the sketch files."""
    N = sum(q.shape[0] for q in parts)
    M, K = parts[0].shape[1:]
    blocks = [(q, a, min(a + block, q.shape[0])) for q in parts for a in range(0, q.shape[0], block)]
    Ssk = np.zeros((M, K))
    for q, a, b in blocks:
        Ssk += np.asarray(q[a:b], dtype=np.float64).sum(0)
    R, diag, off = np.zeros((N, M, M)), np.zeros((N, M)), 0
    for q, a, b in blocks:
        x = np.asarray(q[a:b], dtype=np.float64)
        R[off:off + b - a] = np.einsum("gmk,nk->gmn", x, Ssk)
        diag[off:off + b - a] = (x ** 2).sum(2)
        off += b - a
    out = {"R": R, "diag_sk": diag, "S_sk_norm2": (Ssk ** 2).sum(1)}
    for name, m in (("pair_G", 0), ("pair_turn", 1 + UNITS.index("turn"))):
        X = np.concatenate([np.asarray(q[:, m, :], dtype=np.float64) for q in parts])
        out[name] = X @ X.T
        del X
    return out


def load(run_dir):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text())
    recs = [json.loads(l) for l in (run_dir / "groups.jsonl").read_text().splitlines()]
    N, M, K = len(recs), len(NAMES), meta["K"]
    assert meta["vec_names"] == NAMES
    if (run_dir / "sketch.f32").exists():
        assert (run_dir / "sketch.f32").stat().st_size == N * M * K * 4, (N, M, K)
        sk = open_sketch(run_dir, N, M, K)
        SS, ns = exact_SS([run_dir / "sums.pt"])
        assert ns == [N], (ns, N)
        kern = kernels([sk])
    else:  # compact statistics only (release): stats.npz written by a previous full analysis
        z = np.load(run_dir / "stats.npz")
        SS, sk = z["SS"], None
        kern = {k: z[k] for k in ("R", "pair_G", "pair_turn", "diag_sk", "S_sk_norm2")}
    gram = np.array([r["gram"] for r in recs])  # exact per-group <X_g, Y_g>, (N, M, M)
    return meta, recs, (sk, kern), SS, gram


def load_pooled(run_dirs):
    """Several runs at the same theta on independent pools of the same distribution: concatenate
    groups. <S_X,S_Y> of the pooled sums is computed exactly from each run's sums."""
    metas = [json.loads((Path(d) / "run.json").read_text()) for d in run_dirs]
    assert len({str(m["theta"]).split("/")[-1] for m in metas}) == 1, "pooling needs the same theta"
    assert len({m["mode"] for m in metas}) == 1, "pooling needs the same mode"
    recs_by = [[json.loads(l) for l in (Path(d) / "groups.jsonl").read_text().splitlines()] for d in run_dirs]
    assert all((Path(d) / "sketch.f32").exists() for d in run_dirs), "pooling needs the sketch files"
    sks = [open_sketch(d, len(rs), len(NAMES), m["K"]) for d, rs, m in zip(run_dirs, recs_by, metas)]
    SS, ns = exact_SS([Path(d) / "sums.pt" for d in run_dirs])
    assert ns == [len(rs) for rs in recs_by], ns
    meta = dict(metas[0], pool="+".join(m["pool"] for m in metas))
    recs = [r for rs in recs_by for r in rs]
    gram = np.array([r["gram"] for r in recs])
    return meta, recs, (sks, kernels(sks)), SS, gram


def u_stats(SS, D, N):
    """SS: <S_X,S_Y>; D: sum_g <X_g,Y_g>. Returns U (M,M) and trS (M,)."""
    U = (SS - D) / (N * (N - 1))
    tr = (np.diag(D) - np.diag(SS) / N) / (N - 1)
    return U, tr


def derived(U, tr):
    """Scale-free quantities from U and trS (index 0 = G)."""
    out = {}
    uG, trG = U[0, 0], tr[0]
    for i, r in enumerate(UNITS, start=1):
        th = U[i, i] / trG
        out[r] = {
            "theta": th,                                   # 1/n*
            "beta2": U[i, i] / uG,                         # |b|^2 / |mu|^2
            "kappa": U[i, 0] / uG,                         # component of b along mu, in units of mu
            "cos_b_mu": U[i, 0] / math.sqrt(abs(U[i, i] * uG)) if U[i, i] > 0 and uG > 0 else float("nan"),
            "trD_over_trG": tr[i] / trG,                   # sigma_Delta^2 / sigma_G^2
            "n_cross": tr[i] / U[i, i] if U[i, i] > 0 else float("inf"),  # |b|^2 = tr Cov(Delta)/n
            # expected steps of 8 groups until the accumulated difference (bias + its variance) equals
            # accumulated noise: (n* - n_x)/8 (THEORY 10.4; E4's T_c)
            "Tc_at_8": (trG - tr[i]) / (8 * U[i, i]) if U[i, i] > 0 else float("inf"),
            # inverse, which is linear in U and has a usable jackknife SE
            "inv_Tc_at_8": 8 * U[i, i] / (trG - tr[i]) if trG != tr[i] else float("nan"),
            # EXPLORATORY (added after the protocol, before any confirmatory result): the part of b
            # orthogonal to mu changes the direction of the update; the part along mu only rescales
            # it. |b_perp|^2 / tr Sigma_G = 1 / n*_perp
            "theta_perp": (U[i, i] - U[i, 0] ** 2 / uG) / trG if uG > 0 else float("nan"),
        }
    # boundary placement beyond length distribution: |b_turn - b_perm|^2
    t, p = 1 + UNITS.index("turn"), 1 + UNITS.index("perm")
    out["turn_minus_perm_sq_over_turn_sq"] = (U[t, t] + U[p, p] - 2 * U[t, p]) / U[t, t] if U[t, t] != 0 else float("nan")
    out["turn_minus_perm_theta"] = (U[t, t] + U[p, p] - 2 * U[t, p]) / trG
    out["snr_G"] = uG / trG  # |mu|^2 / tr Sigma_G = 1 / (gradient noise scale in groups)
    out["raw"] = {"U_turn": U[t, t], "tr_turn": tr[t], "tr_G": trG}  # for cross-pool prediction SEs
    return out


def flatten(d, prefix=""):
    f = {}
    for k, v in d.items():
        if isinstance(v, dict):
            f.update(flatten(v, prefix + k + "."))
        else:
            f[prefix + k] = v
    return f


def jackknife(kern, SS, gram, N):
    """Delete-one-group jackknife of every derived quantity. Row sums <X_g, S_Y> come from the
    sketch (unbiased); <S_X,S_Y> and <X_g,Y_g> are exact."""
    R = kern["R"]  # <X_g, S_Y>, (N, M, M)
    D = gram.sum(0)
    full = flatten(derived(*u_stats(SS, D, N)))
    keys = list(full)
    pv = {k: [] for k in keys}
    for g in range(N):
        SSg = SS - R[g] - R[g].T + gram[g]
        Dg = D - gram[g]
        vals = flatten(derived(*u_stats(SSg, Dg, N - 1)))
        for k in keys:
            pv[k].append(vals[k])
    se = {}
    for k in keys:
        x = np.array(pv[k], dtype=float)
        if not np.all(np.isfinite(x)):
            se[k] = float("nan")
            continue
        se[k] = float(math.sqrt((N - 1) / N * ((x - x.mean()) ** 2).sum()))
    # influence: largest single-group share of the jackknife variance for theta_turn
    x = np.array(pv["turn.theta"])
    infl = (x - x.mean()) ** 2
    return full, se, float(infl.max() / infl.sum()) if infl.sum() > 0 else float("nan")


def sketch_check(kern, SS, gram):
    """Sketch fidelity: sketched vs exact |S_X|^2 and per-group |X_g|^2."""
    out = {}
    for i, n in enumerate(NAMES):
        tot = float(kern["S_sk_norm2"][i]) / SS[i, i] - 1 if SS[i, i] > 0 else float("nan")
        diag = kern["diag_sk"][:, i]
        ex = gram[:, i, i]
        ok = ex > 0
        out[n] = {"S_rel_err": tot,
                  "diag_rel_err_median_abs": float(np.median(np.abs(diag[ok] / ex[ok] - 1))) if ok.any() else float("nan")}
    return out


def direct(kern, gram, N, seed=0, unit="turn"):
    """Direct observation on ONE fixed random partition into disjoint batches of n groups.
    Batches are paired (2i, 2i+1); each batch is in one pair, so pairs are independent.
    For each n: mean |Delta_B|^2, mean <Delta_B, Delta_B'> (between-batch cross-product), and
    mean |g_B - g_B'|^2 / 2 (= tr Sigma_G / n in expectation), each with its SE over pairs."""
    i = 1 + UNITS.index(unit)
    order = np.random.default_rng(seed).permutation(N)
    assert unit == "turn"
    Gx = kern["pair_turn"].copy()  # sketched Gram of Delta
    Gg = kern["pair_G"].copy()
    np.fill_diagonal(Gx, gram[:, i, i])  # exact diagonals
    np.fill_diagonal(Gg, gram[:, 0, 0])
    rows = []
    n = 1
    while 2 * n <= N:
        nb = N // n
        npairs = nb // 2
        B = [order[j * n:(j + 1) * n] for j in range(2 * npairs)]
        d2, cr, nz = [], [], []
        for p in range(npairs):
            a, b = B[2 * p], B[2 * p + 1]
            daa = Gx[np.ix_(a, a)].sum() / n ** 2
            dbb = Gx[np.ix_(b, b)].sum() / n ** 2
            dab = Gx[np.ix_(a, b)].sum() / n ** 2
            gaa = Gg[np.ix_(a, a)].sum() / n ** 2
            gbb = Gg[np.ix_(b, b)].sum() / n ** 2
            gab = Gg[np.ix_(a, b)].sum() / n ** 2
            d2.append((daa + dbb) / 2)
            cr.append(dab)
            nz.append((gaa + gbb - 2 * gab) / 2)
        se = lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else float("nan")
        rows.append({"n": n, "pairs": npairs, "D2": float(np.mean(d2)), "D2_se": se(d2), "cross": float(np.mean(cr)),
                     "cross_se": se(cr), "noise2": float(np.mean(nz)), "noise2_se": se(nz),
                     "rho2_obs": float(np.mean(d2) / np.mean(nz)) if np.mean(nz) > 0 else float("nan")})
        n *= 2
    return rows


def sign_flip_calibration(kern, SS, gram, N, draws=200, seed=1):
    """Null check of the jackknife interval: flip the sign of each group's Delta^turn at random
    (mean zero by construction) and record how often |U/SE| > 1.96. Uses sketched cross terms
    for S under flips (S_flip = sum s_g Delta_g; its exact norm is not available)."""
    i = 1 + UNITS.index("turn")
    rng = np.random.default_rng(seed)
    d = gram[:, i, i]
    Gx = kern["pair_turn"].copy()
    np.fill_diagonal(Gx, d)
    hits = 0
    zs = []
    for _ in range(draws):
        s = rng.choice([-1.0, 1.0], N)
        K = Gx * np.outer(s, s)
        tot, D = K.sum(), d.sum()
        U = (tot - D) / (N * (N - 1))
        rs = K.sum(1)
        pv = [((tot - 2 * rs[g] + d[g]) - (D - d[g])) / ((N - 1) * (N - 2)) for g in range(N)]
        pv = np.array(pv)
        se = math.sqrt((N - 1) / N * ((pv - pv.mean()) ** 2).sum())
        z = U / se
        zs.append(z)
        hits += abs(z) > Z95
    return {"draws": draws, "frac_abs_z_gt_1.96": hits / draws, "z_mean": float(np.mean(zs)), "z_sd": float(np.std(zs))}


def ci(v, se):
    return [v - Z95 * se, v + Z95 * se]


def nstar_interval(th, se):
    lo, hi = th - Z95 * se, th + Z95 * se
    return [1 / hi if hi > 0 else float("inf"), 1 / lo if lo > 0 else float("inf")]


def analyze(run_dir, predict_from=None):
    meta, recs, (sk, kern), SS, gram = load_pooled(run_dir) if isinstance(run_dir, (list, tuple)) else load(run_dir)
    N = len(recs)
    full, se, infl = jackknife(kern, SS, gram, N)
    U, tr = u_stats(SS, gram.sum(0), N)
    informative = sum(1 for r in recs if any(a != 0 for a in r["A"]))
    tok = sum(r["n_tok"] for r in recs)
    clip_ep = sum(r["zeroed"]["episode"]["all"] * r["n_tok"] for r in recs) / tok
    nzt = [(r["zeroed"]["episode"]["A_nonzero"], r["n_tok"]) for r in recs if r["zeroed"]["episode"]["A_nonzero"] is not None]
    clip_ep_nz = sum(a * w for a, w in nzt) / sum(w for _, w in nzt)
    clip_turn = sum(r["zeroed"]["turn"]["all"] * r["n_tok"] for r in recs) / tok
    res = {"run": str(run_dir), "pool": meta["pool"], "mode": meta["mode"], "theta": meta["theta"], "N_groups": N,
           "informative_groups": informative, "clip_episode_all": clip_ep, "clip_episode_A_nonzero": clip_ep_nz,
           "clip_turn_all": clip_turn, "in_band": 0.05 <= clip_ep <= 0.30,
           "gate_recon_credit_bitwise_equal_all": all(r["recon_credit_bitwise_equal"] for r in recs),
           "recon_credit_bitwise_equal_groups": sum(1 for r in recs if r["recon_credit_bitwise_equal"]),
           "recon_credit_rel_diff_max": max(r.get("recon_credit_rel_diff", 0.0) for r in recs),
           "gate_recon_credit_rel_diff_le_1e-5": max(r.get("recon_credit_rel_diff", 0.0) for r in recs) <= 1e-5,
           "recon_param_rel_diff": [r["recon_param_rel_diff"] for r in recs if "recon_param_rel_diff" in r],
           "sketch_check": sketch_check(kern, SS, gram), "jackknife_max_influence_share_theta_turn": infl,
           "U": U.tolist(), "trS": tr.tolist(), "estimates": full, "se": se, "units": {}}
    for r in UNITS:
        th, s = full[f"{r}.theta"], se[f"{r}.theta"]
        z = th / s if s > 0 else float("nan")
        lo_ns, hi_ns = nstar_interval(th, s)
        if hi_ns <= PROD_N:
            cls = "within production batch sizes (n* <= 512 groups)"
        elif lo_ns > PROD_N:
            cls = "beyond production batch sizes (n* > 512 groups)"
        else:
            cls = "unresolved"
        res["units"][r] = {
            "theta": th, "theta_se": s, "z": z, "systematic_part_detected": bool(z > 1.6449),
            "n_star": 1 / th if th > 0 else float("inf"), "n_star_ci": [lo_ns, hi_ns], "classification": cls,
            "n_star_informative": (1 / th) * informative / N if th > 0 else float("inf"),
            "beta2": full[f"{r}.beta2"], "beta2_ci": ci(full[f"{r}.beta2"], se[f"{r}.beta2"]),
            "kappa": full[f"{r}.kappa"], "kappa_ci": ci(full[f"{r}.kappa"], se[f"{r}.kappa"]),
            "cos_b_mu": full[f"{r}.cos_b_mu"],
            "trD_over_trG": full[f"{r}.trD_over_trG"],
            "rho_at": {str(n): math.sqrt(max(n * th + full[f"{r}.trD_over_trG"], 0)) for n in (8, 64, 512)},
            # exploratory, not preregistered: n* of the component of b orthogonal to mu
            "exploratory_theta_perp": full[f"{r}.theta_perp"], "exploratory_theta_perp_se": se[f"{r}.theta_perp"],
            "exploratory_n_star_perp": 1 / full[f"{r}.theta_perp"] if full[f"{r}.theta_perp"] > 0 else float("inf"),
            "exploratory_n_star_perp_ci": nstar_interval(full[f"{r}.theta_perp"], se[f"{r}.theta_perp"]),
        }
    t = res["units"]["turn"]
    iv, isv = full["turn.inv_Tc_at_8"], se["turn.inv_Tc_at_8"]
    lo_i, hi_i = iv - Z95 * isv, iv + Z95 * isv
    tc_ci = [1 / hi_i if hi_i > 0 else float("inf"), 1 / lo_i if lo_i > 0 else float("inf")]
    t["Tc_at_8"] = full["turn.Tc_at_8"]
    t["Tc_at_8_ci"] = tc_ci
    # E4's prediction: T_c(8 groups) in 15-26 steps (THEORY 10.4)
    res["E4_prediction_Tc_15_26"] = "consistent" if (tc_ci[0] <= E4_TC[1] and tc_ci[1] >= E4_TC[0]) else "fails"
    res["boundary"] = {"turn_minus_perm_sq_over_turn_sq": full["turn_minus_perm_sq_over_turn_sq"],
                       "se": se["turn_minus_perm_sq_over_turn_sq"],
                       "turn_minus_perm_theta": full["turn_minus_perm_theta"], "turn_minus_perm_theta_se": se["turn_minus_perm_theta"]}
    res["direct_turn"] = direct(kern, gram, N)
    res["sign_flip_null"] = sign_flip_calibration(kern, SS, gram, N)
    res["_compact"] = {"SS": SS, **kern}  # written to stats.npz by the CLI, removed from the JSON
    if isinstance(run_dir, (list, tuple)):  # the CLI writes these into the pooled directory, so it
        res["_pooled"] = (dict(meta, pooled_from=[str(d) for d in run_dir], groups=N), recs)  # reruns compactly
    if predict_from:
        _, rp, (_, kernp), SSp, gramp = load(predict_from)
        fp, sep, _ = jackknife(kernp, SSp, gramp, len(rp))
        u, su = fp["raw.U_turn"], sep["raw.U_turn"]
        tt, st = fp["raw.tr_turn"], sep["raw.tr_turn"]
        tg, sg = fp["raw.tr_G"], sep["raw.tr_G"]
        pred = []
        for row in res["direct_turn"]:
            n = row["n"]
            pD2, pD2_se = u + tt / n, math.sqrt(su ** 2 + (st / n) ** 2)   # conservative: ignores their covariance
            pN2, pN2_se = tg / n, sg / n
            def within(obs, obs_se, pr, pr_se):
                if obs_se != obs_se:
                    return None
                return bool(abs(obs - pr) <= 2 * math.sqrt(obs_se ** 2 + pr_se ** 2))
            pred.append({"n": n, "pairs": row["pairs"],
                         "pred_D2": pD2, "pred_D2_se": pD2_se, "obs_D2": row["D2"], "obs_D2_se": row["D2_se"],
                         "D2_within_2se": within(row["D2"], row["D2_se"], pD2, pD2_se),
                         "pred_cross": u, "pred_cross_se": su, "obs_cross": row["cross"], "obs_cross_se": row["cross_se"],
                         "cross_within_2se": within(row["cross"], row["cross_se"], u, su),
                         "pred_noise2": pN2, "pred_noise2_se": pN2_se, "obs_noise2": row["noise2"], "obs_noise2_se": row["noise2_se"],
                         "noise2_within_2se": within(row["noise2"], row["noise2_se"], pN2, pN2_se)})
        checks = [r[k] for r in pred for k in ("D2_within_2se", "cross_within_2se", "noise2_within_2se") if r[k] is not None]
        res["cross_pool_prediction"] = {"from": str(predict_from), "rows": pred, "checks": len(checks),
                                        "failures": sum(1 for c in checks if not c)}
    return res


def fmt(x, d=3):
    if x is None:
        return "–"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "∞" if x == float("inf") else "nan"
    if isinstance(x, (int,)):
        return str(x)
    a = abs(x)
    return f"{x:.{d}g}" if a and (a < 1e-3 or a >= 1e4) else f"{x:.{d}f}"


def report(res):
    r = res["run"]  # a pooled run is the str() of a list of run dirs
    name = " + ".join(Path(x.strip(" '\"")).name for x in r.strip("[]").split(",")) if r.startswith("[") else Path(r).name
    L = [f"## {name}  (pool {res['pool']}, {res['mode']}, {res['N_groups']} groups, "
         f"{res['informative_groups']} informative)",
         f"- episode-unit clip fraction (all tokens / A≠0 tokens): {fmt(res['clip_episode_all'])} / "
         f"{fmt(res['clip_episode_A_nonzero'])}; turn-unit: {fmt(res['clip_turn_all'])}; "
         f"in band [0.05, 0.30]: {res['in_band']}",
         f"- gate, correction credit bitwise equal to episode credit at every group: {res['gate_recon_credit_bitwise_equal_all']}; "
         f"fp parameter-gradient rel. diff (separate VJPs): {', '.join(fmt(x, 2) for x in res['recon_param_rel_diff'])}",
         f"- sketch check (sketched/exact − 1 for |S|²): " + ", ".join(f"{k} {fmt(v['S_rel_err'], 2)}" for k, v in res["sketch_check"].items()),
         f"- largest single-group share of jackknife variance (θ_turn): {fmt(res['jackknife_max_influence_share_theta_turn'])}",
         f"- sign-flip null (|z|>1.96 should be ~5%): {fmt(res['sign_flip_null']['frac_abs_z_gt_1.96'])} "
         f"(z mean {fmt(res['sign_flip_null']['z_mean'], 2)}, sd {fmt(res['sign_flip_null']['z_sd'], 2)})",
         "", "| unit | θ = 1/n* | z | n* (95% CI), groups | class | β² = |b|²/|μ|² | κ (along μ) | cos(b, μ) | σ²_Δ/σ²_G | ρ at n = 8 / 64 / 512 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r, u in res["units"].items():
        L.append(f"| {r} | {fmt(u['theta'])} ± {fmt(u['theta_se'])} | {fmt(u['z'], 2)} | {fmt(u['n_star'])} "
                 f"[{fmt(u['n_star_ci'][0])}, {fmt(u['n_star_ci'][1])}] | {u['classification']} | {fmt(u['beta2'])} | "
                 f"{fmt(u['kappa'])} | {fmt(u['cos_b_mu'], 2)} | {fmt(u['trD_over_trG'])} | "
                 + " / ".join(fmt(u['rho_at'][k], 2) for k in ('8', '64', '512')) + " |")
    b = res["boundary"]
    tu = res["units"]["turn"]
    L += ["", f"- exploratory (not preregistered): component of b_turn orthogonal to μ, "
              f"n*_⊥ = {fmt(tu['exploratory_n_star_perp'])} [{fmt(tu['exploratory_n_star_perp_ci'][0])}, "
              f"{fmt(tu['exploratory_n_star_perp_ci'][1])}] groups (the part along μ only rescales the step)"]
    L += ["", f"- |b_turn − b_perm|² / |b_turn|² = {fmt(b['turn_minus_perm_sq_over_turn_sq'])} ± {fmt(b['se'])} "
              f"(boundary placement beyond the length distribution)",
          f"- E4's accumulation prediction (T_c at n = 8 groups in 15–26 steps; T_c = (n* − n_×)/n): "
          f"T_c(8) = {fmt(res['units']['turn']['Tc_at_8'])} "
          f"[{fmt(res['units']['turn']['Tc_at_8_ci'][0])}, {fmt(res['units']['turn']['Tc_at_8_ci'][1])}] → "
          f"**{res['E4_prediction_Tc_15_26']}**",
          "", "Direct observation, turn unit, one fixed partition into disjoint batches (pairs independent):", "",
          "| n | pairs | mean |Δ_B|² | mean ⟨Δ_B, Δ_B'⟩ | mean |g_B − g_B'|²/2 | ρ²_obs |", "|---|---|---|---|---|---|"]
    for row in res["direct_turn"]:
        L.append(f"| {row['n']} | {row['pairs']} | {fmt(row['D2'])} ± {fmt(row['D2_se'])} | {fmt(row['cross'])} ± "
                 f"{fmt(row['cross_se'])} | {fmt(row['noise2'])} ± {fmt(row['noise2_se'])} | {fmt(row['rho2_obs'])} |")
    if "cross_pool_prediction" in res:
        L += ["", f"Cross-pool prediction from {Path(res['cross_pool_prediction']['from']).name}:", "",
              "| n | predicted |Δ_B|² | observed | within 2 SE | predicted cross | observed cross | within 2 SE |",
              "|---|---|---|---|---|---|---|"]
        for p in res["cross_pool_prediction"]["rows"]:
            L.append(f"| {p['n']} | {fmt(p['pred_D2'])} | {fmt(p['obs_D2'])} ± {fmt(p['obs_D2_se'])} | {p['D2_within_2se']} | "
                     f"{fmt(p['pred_cross'])} | {fmt(p['obs_cross'])} ± {fmt(p['obs_cross_se'])} | {p['cross_within_2se']} |")
    return "\n".join(L)


if __name__ == "__main__":
    args = sys.argv[1:]
    pf = None
    if "--predict-from" in args:
        k = args.index("--predict-from")
        pf = args[k + 1]
        args = args[:k] + args[k + 2:]
    out = []
    for rd in args:
        if "+" in rd and not Path(rd).is_dir():  # pooled runs: dirA+dirB -> runs/pooled_<tagA>+<tagB>/
            parts = rd.split("+")
            res = analyze(parts, pf)
            od = Path(parts[0]).parent / ("pooled_" + "+".join(Path(x).name for x in parts))
            od.mkdir(exist_ok=True)
        else:
            res = analyze(rd, pf)
            od = Path(rd)
        compact = res.pop("_compact")
        np.savez_compressed(od / "stats.npz", **compact)
        if "_pooled" in res:  # groups and metadata of the pooled run: the directory reruns like any run
            pmeta, precs = res.pop("_pooled")
            (od / "run.json").write_text(json.dumps(pmeta, indent=1, default=str))
            (od / "groups.jsonl").write_text("".join(json.dumps(r) + "\n" for r in precs))
        (od / "analysis.json").write_text(json.dumps(res, indent=1, default=float))
        md = report(res)
        (od / "ANALYSIS.md").write_text(md + "\n")
        out.append(md)
    print("\n\n".join(out))
