"""Apply PROTOCOL.md's preregistered rules (gates, H1-H6, controls, flags) to the analysis.json files.

    .venv/bin/python experiments/e7_batch_scaling/evaluate_protocol.py      -> runs/PROTOCOL_VERDICTS.{json,md}

Read-only: it recomputes nothing, it only reads the numbers analyze_e7.py wrote and applies the
thresholds exactly as worded in PROTOCOL.md (committed b1c4f76). Written and committed before any
confirmatory analysis existed, so the mapping from numbers to verdicts is fixed in advance.
A run that does not exist yet is reported as "not run".
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "runs"
Z95, Z_ONE_SIDED = 1.959964, 1.6449
PRIMARY = ["confA_mid", "confB_mid"]
POOLED = "pooled_confA_mid+confB_mid"
SECONDARY = ["confA_high", "confA_low", "confC_mid"]
UNITS = ["turn", "perm", "random", "fixed16", "token"]


def load(tag):
    p = RUNS / tag / "analysis.json"
    return json.loads(p.read_text()) if p.exists() else None


def gates_and_flags(a):
    """Gates 2 and 4 and the two flags, per run. Gates 1 and 3 are run-independent (below)."""
    sk = {k: v["S_rel_err"] for k, v in a["sketch_check"].items()}
    sf = a["sign_flip_null"]["frac_abs_z_gt_1.96"]
    return {"gate2_recon_credit_rel_diff_max": a["recon_credit_rel_diff_max"],
            "gate2_pass": a["recon_credit_rel_diff_max"] <= 1e-5,
            "gate2_bitwise_equal_groups": a["recon_credit_bitwise_equal_groups"],
            "gate4_sketch_S_rel_err_max_abs": max(abs(v) for v in sk.values()),
            "gate4_pass": all(abs(v) <= 0.05 for v in sk.values()),
            "flag_fragile_jackknife": a["jackknife_max_influence_share_theta_turn"] > 0.5,
            "jackknife_max_influence_share": a["jackknife_max_influence_share_theta_turn"],
            "flag_sign_flip_rate_outside_0_0.10": not (0.0 <= sf <= 0.10), "sign_flip_rate": sf,
            "clip_episode_all": a["clip_episode_all"], "out_of_band": not a["in_band"]}


def gate1_gate3():
    out = {}
    rows = [json.loads(l) for l in open(RUNS / "gate_theta0_warm" / "groups.jsonl")]
    worst_sq, worst_dc = 0.0, 0.0
    for r in rows:
        G = r["gram"][0][0]
        for i, u in enumerate(UNITS, start=1):
            worst_sq = max(worst_sq, r["gram"][i][i] / G if G > 0 else 0.0)
            worst_dc = max(worst_dc, r["D_c"][u])
    out["gate1_run"] = "runs/gate_theta0_warm"
    out["gate1_max_delta_sq_over_G_sq"], out["gate1_max_D_c"] = worst_sq, worst_dc
    out["gate1_pass"] = worst_sq <= 1e-9 and worst_dc <= 1e-6
    d = json.loads((RUNS / "gate_decomp.json").read_text())
    out["gate3_episode"], out["gate3_turn"] = d["episode_rel_diff_joint_vs_mean_of_groups"], d["turn_rel_diff_joint_vs_mean_of_groups"]
    out["gate3_pass"] = max(out["gate3_episode"], out["gate3_turn"]) <= 1e-4
    return out


def unit_summary(a, u="turn"):
    t = a["units"][u]
    return {"theta": t["theta"], "theta_se": t["theta_se"], "z": t["z"], "detected": t["z"] > Z_ONE_SIDED,
            "n_star": t["n_star"], "n_star_ci": t["n_star_ci"], "classification": t["classification"]}


def h5(a):
    b = a["boundary"]
    r, rse = b["turn_minus_perm_sq_over_turn_sq"], b["se"]
    th, thse = b["turn_minus_perm_theta"], b["turn_minus_perm_theta_se"]
    lo_th, r_lo, r_hi = th - Z95 * thse, r - Z95 * rse, r + Z95 * rse
    if lo_th > 0 and r >= 0.25:
        v = "semantic placement contributes"
    elif r_hi < 0.25:
        v = "explained by segment lengths"
    else:
        v = "unresolved"
    return {"verdict": v, "ratio": r, "ratio_ci": [r_lo, r_hi], "diff_over_trG": th, "diff_over_trG_ci": [lo_th, th + Z95 * thse],
            "theta_random": a["units"]["random"]["theta"], "theta_fixed16": a["units"]["fixed16"]["theta"],
            "theta_turn": a["units"]["turn"]["theta"]}


def evaluate():
    V = {"protocol": "experiments/e7_batch_scaling/PROTOCOL.md (commit b1c4f76)", "runs_dir": str(RUNS)}
    V["gates_run_independent"] = gate1_gate3()
    runs = {tag: load(tag) for tag in PRIMARY + [POOLED] + SECONDARY}
    V["not_run"] = [k for k, a in runs.items() if a is None]
    V["per_run"] = {}
    for tag, a in runs.items():
        if a is None:
            continue
        V["per_run"][tag] = {"gates_flags": gates_and_flags(a), "turn": unit_summary(a),
                             "token_control_detected": a["units"]["token"]["z"] > Z_ONE_SIDED,
                             "token_control_ok": (a["units"]["token"]["z"] > Z_ONE_SIDED) or not (a["units"]["turn"]["z"] > Z_ONE_SIDED),
                             "Tc_at_8": a["units"]["turn"]["Tc_at_8"], "Tc_at_8_ci": a["units"]["turn"]["Tc_at_8_ci"],
                             "E4_prediction": a["E4_prediction_Tc_15_26"]}
    A, B, P = runs["confA_mid"], runs["confB_mid"], runs[POOLED]
    H = {}
    if A and B:
        d = [unit_summary(A)["detected"], unit_summary(B)["detected"]]
        H["H1"] = "confirmed" if all(d) else ("not confirmed" if not any(d) else "mixed")
        h3 = {}
        for tag, a in (("confB->confA", A), ("confA->confB", B)):
            cp = a.get("cross_pool_prediction")
            h3[tag] = None if cp is None else {"checks": cp["checks"], "failures": cp["failures"],
                                                "fail_frac": cp["failures"] / cp["checks"] if cp["checks"] else None}
        if any(x is None or x["fail_frac"] is None for x in h3.values()):
            verdict = "not evaluable (a cross-pool prediction is missing)"
        else:
            verdict = "validated" if all(x["fail_frac"] <= 0.10 for x in h3.values()) else "not validated"
        H["H3"] = {"verdict": verdict, **h3}
    if P:
        t = unit_summary(P)
        H["H2"] = {"verdict": t["classification"], "n_star": t["n_star"], "n_star_ci": t["n_star_ci"],
                   "per_pool": {k: unit_summary(runs[k])["classification"] for k in PRIMARY if runs[k]}}
        H["H4"] = {"verdict": P["E4_prediction_Tc_15_26"], "Tc_at_8": P["units"]["turn"]["Tc_at_8"],
                   "Tc_at_8_ci": P["units"]["turn"]["Tc_at_8_ci"], "E4_band": [15, 26]}
        H["H5"] = h5(P)
        t = P["units"]["turn"]
        H["H6"] = {"kappa": t["kappa"], "kappa_ci": t["kappa_ci"], "cos_b_mu": t["cos_b_mu"], "beta2": t["beta2"],
                   "beta2_ci": t["beta2_ci"], "trD_over_trG": t["trD_over_trG"]}
    V["hypotheses"] = H
    V["secondary"] = {k: {"H1_detected": unit_summary(runs[k])["detected"], "H2_classification": unit_summary(runs[k])["classification"],
                          "n_star": runs[k]["units"]["turn"]["n_star"], "n_star_ci": runs[k]["units"]["turn"]["n_star_ci"],
                          "clip_episode_all": runs[k]["clip_episode_all"]} for k in SECONDARY if runs[k]}
    gi = V["gates_run_independent"]
    V["all_gates_pass"] = gi["gate1_pass"] and gi["gate3_pass"] and all(
        r["gates_flags"]["gate2_pass"] and r["gates_flags"]["gate4_pass"] for r in V["per_run"].values())
    return V


def g(x):
    return "–" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))


def md(V):
    L = ["# E7 verdicts under the preregistered protocol", "",
         f"Generated by `evaluate_protocol.py` from the analysis.json files; rules from {V['protocol']}.", ""]
    gi = V["gates_run_independent"]
    L += [f"**All gates pass: {V['all_gates_pass']}.** Gate 1 (θ₀, {gi['gate1_run']}): max ‖Δ‖²/‖G‖² {g(gi['gate1_max_delta_sq_over_G_sq'])}, "
          f"max D_c {g(gi['gate1_max_D_c'])} → {gi['gate1_pass']}. Gate 3 (decomposition): {g(gi['gate3_episode'])} / {g(gi['gate3_turn'])} → {gi['gate3_pass']}.", "",
          "| run | clip | gate 2 max rel | gate 4 max | jackknife share | sign-flip rate | turn z | n* [95%] | class | token ctrl | T_c(8) [95%] |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for tag, r in V["per_run"].items():
        f, t = r["gates_flags"], r["turn"]
        L.append(f"| {tag} | {g(f['clip_episode_all'])}{' (out of band)' if f['out_of_band'] else ''} | {g(f['gate2_recon_credit_rel_diff_max'])} | "
                 f"{g(f['gate4_sketch_S_rel_err_max_abs'])} | {g(f['jackknife_max_influence_share'])} | {g(f['sign_flip_rate'])} | {g(t['z'])} | "
                 f"{g(t['n_star'])} [{g(t['n_star_ci'][0])}, {g(t['n_star_ci'][1])}] | {t['classification']} | {r['token_control_ok']} | "
                 f"{g(r['Tc_at_8'])} [{g(r['Tc_at_8_ci'][0])}, {g(r['Tc_at_8_ci'][1])}] |")
    L += ["", "## Hypotheses (primary: mid drift, confA and confB)", ""]
    H = V["hypotheses"]
    for k in ["H1", "H2", "H3", "H4", "H5", "H6"]:
        if k not in H:
            L.append(f"- **{k}:** not evaluable yet (runs missing).")
            continue
        h = H[k]
        if k == "H1":
            L.append(f"- **H1 (systematic part exists, turn):** {h}")
        elif k == "H2":
            L.append(f"- **H2 (where n* is, pooled):** {h['verdict']}; n* = {g(h['n_star'])} [{g(h['n_star_ci'][0])}, {g(h['n_star_ci'][1])}] groups; per pool: {h['per_pool']}")
        elif k == "H3":
            L.append(f"- **H3 (cross-pool prediction):** {h['verdict']}; confB→confA {h['confB->confA']}; confA→confB {h['confA->confB']}")
        elif k == "H4":
            L.append(f"- **H4 (E4's 15–26 steps):** {h['verdict']}; T_c(8) = {g(h['Tc_at_8'])} [{g(h['Tc_at_8_ci'][0])}, {g(h['Tc_at_8_ci'][1])}]")
        elif k == "H5":
            L.append(f"- **H5 (boundary placement):** {h['verdict']}; ‖b_turn−b_perm‖²/‖b_turn‖² = {g(h['ratio'])} [{g(h['ratio_ci'][0])}, {g(h['ratio_ci'][1])}]; "
                     f"/tr Σ_G lower limit {g(h['diff_over_trG_ci'][0])}; θ turn/random/fixed16 = {g(h['theta_turn'])}/{g(h['theta_random'])}/{g(h['theta_fixed16'])}")
        else:
            L.append(f"- **H6 (descriptive):** κ = {g(h['kappa'])} [{g(h['kappa_ci'][0])}, {g(h['kappa_ci'][1])}], cos(b, μ) = {g(h['cos_b_mu'])}, "
                     f"β² = {g(h['beta2'])}, tr Σ_Δ/tr Σ_G = {g(h['trD_over_trG'])}")
    if V["secondary"]:
        L += ["", "## Secondary (descriptive)", ""] + [f"- {k}: detected {s['H1_detected']}; {s['H2_classification']}; n* = {g(s['n_star'])} "
                                                       f"[{g(s['n_star_ci'][0])}, {g(s['n_star_ci'][1])}]; clip {g(s['clip_episode_all'])}"
                                                       for k, s in V["secondary"].items()]
    if V["not_run"]:
        L += ["", f"Not run (yet): {', '.join(V['not_run'])}."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    V = evaluate()
    (RUNS / "PROTOCOL_VERDICTS.json").write_text(json.dumps(V, indent=1, default=str))
    (RUNS / "PROTOCOL_VERDICTS.md").write_text(md(V))
    print(md(V))
