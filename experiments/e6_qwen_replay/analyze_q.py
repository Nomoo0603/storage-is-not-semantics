"""E6 analysis, written before any E6 result existed (PROTOCOL.md: gates, predictions, decision rules).

    .venv/bin/python experiments/e6_qwen_replay/analyze_q.py

Reads results/equiv.json, results/traj_lr*.json, results/measure_lr*.json, results/arrays/*.pt and
data/full.jsonl. Writes results/E6_RESULTS.md and results/summary.json. If a gate fails, the
gate table is written and every other section is withheld (PROTOCOL: "failure means a bug").

Clarification of P4 (fixed here, before results): the four comparisons are
  (1) clip mismatch among A != 0 tokens (turn vs episode, recompute): lr 1e-5 > lr 1e-6 at k = 3;
  (2) D_c(turn): lr 1e-5 > lr 1e-6 at k = 3;
  (3) at lr 1e-6, both quantities non-decreasing over k = 1, 2, 3;
  (4) the same at lr 1e-5.
P4 holds if all four hold; "3 of 4" is reported as partial.
"""
from __future__ import annotations

import json
import os
import statistics as st
from pathlib import Path

import warnings

import torch
from scipy.stats import ConstantInputWarning, spearmanr

warnings.simplefilter("ignore", ConstantInputWarning)  # constant inputs give NaN, reported as "–"

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("E6_RES", HERE / "results"))
DATA = Path(os.environ.get("E6_DATA", HERE / "data" / "full.jsonl"))
LRS = (1e-6, 1e-5)
GSPO_REPS = ("turn", "random", "fixed16", "token", "recon")
BAND = (0.05, 0.30)


def tag(lr):
    return f"lr{lr:g}"


def fmt(x, d=4):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{d}g}" if (abs(x) < 1e-3 or abs(x) >= 1e4) and x != 0 else f"{x:.{d}f}"
    return str(x)


def load():
    M = {lr: json.loads((RES / f"measure_{tag(lr)}.json").read_text()) for lr in LRS if (RES / f"measure_{tag(lr)}.json").exists()}
    T = {lr: json.loads((RES / f"traj_{tag(lr)}.json").read_text()) for lr in LRS if (RES / f"traj_{tag(lr)}.json").exists()}
    E = json.loads((RES / "equiv.json").read_text()) if (RES / "equiv.json").exists() else None
    return M, T, E


# Amendment 2 (PROTOCOL.md, 2026-12-17 ~18:40, before any pass-1 or pass-2 output): the
# parameter-space part of G2 was D_turn <= 1e-5; the real-model fp32 floor at delta == 0 is
# 2.6e-5 (smoke/determinism_real.py). Credit-space parts unchanged.
G2_DTURN = 1e-3


def gates(M, E):
    rows = []
    rows.append(("G1 prefix-shared forward = full forward", E is not None and bool(E["pass"]),
                 f"max abs Δ log p {fmt(E['logp_max_abs_diff'])}, grad rel {fmt(E['grad_rel_diff'])}" if E else "missing"))
    for lr, m in M.items():
        p0 = m["points"][0]
        assert p0["k"] == 0
        worst_dc = max(p0["per"]["recompute"][r]["D_c"] for r in GSPO_REPS)
        worst_mm = max(p0["per"]["recompute"][r]["clip_mismatch"] for r in GSPO_REPS)
        dt = p0["param_recompute"]["D_turn"]
        ok = worst_dc <= 1e-5 and worst_mm == 0 and dt <= G2_DTURN
        rows.append((f"G2 k=0 identity ({tag(lr)})", ok, f"max D_c {fmt(worst_dc)}, max mismatch {worst_mm}, D_turn {fmt(dt)} (bounds: D_c ≤ 1e-5, mismatch 0, D_turn ≤ {G2_DTURN:g} per amendment 2)"))
        rc = max(p["per"][mo]["recon"]["D_c"] for p in m["points"] for mo in ("recompute", "rollout"))
        rows.append((f"G3 recon = episode ({tag(lr)})", rc <= 1e-5, f"max D_c {fmt(rc)}"))
        reps = [p["param_recompute"].get("replication_g_ep_norm_rel") for p in m["points"] if p["param_recompute"].get("replication_g_ep_norm_rel") is not None]
        rows.append((f"G4 pass-1 = pass-2 ‖g_ep‖ ({tag(lr)})", bool(reps) and max(reps) <= 1e-5, f"max rel {fmt(max(reps)) if reps else 'none'} over {len(reps)} points"))
    return rows


def data_summary():
    eps = [json.loads(l) for l in DATA.read_text().splitlines()]
    nt = [len(e["turns"]) for e in eps]
    ntok = [sum(len(t["response"]) for t in e["turns"]) for e in eps]
    capped = sum(1 for e in eps for t in e["turns"] if len(t["response"]) >= 48)
    guess_line = sum(1 for e in eps for t in e["turns"] if t["guess"] is not None)
    groups = {}
    for e in eps:
        groups.setdefault(e["group"], []).append(e["reward"])
    mixed = sum(1 for g in groups.values() if 0 < sum(g) < len(g))
    return {"episodes": len(eps), "success_rate": sum(e["reward"] for e in eps) / len(eps),
            "turns_mean": st.mean(nt), "turns_hist": {n: nt.count(n) for n in sorted(set(nt))},
            "response_tokens_mean": st.mean(ntok), "turns_total": sum(nt), "turns_capped_48": capped,
            "turns_with_parsed_guess": guess_line, "groups": len(groups), "groups_mixed_reward": mixed,
            "sampler": eps[0].get("sampler")}


def per_episode(lr, k, mode):
    p = RES / "arrays" / f"{tag(lr)}_k{k}.pt"
    if not p.exists():
        return None
    a = torch.load(p, weights_only=False)
    c0, c1 = a["credits"][f"episode|{mode}"], a["credits"][f"turn|{mode}"]
    B = int(a["ep"].max()) + 1
    num = torch.zeros(B, dtype=torch.float64).index_add(0, a["ep"], ((c1 - c0) ** 2).double())
    den = torch.zeros(B, dtype=torch.float64).index_add(0, a["ep"], (c0 ** 2).double())
    keep = den > 0
    rel = torch.zeros(B, dtype=torch.float64)
    rel[keep] = (num[keep] / den[keep]).sqrt()
    nt, A = a["n_turns"].double(), a["A"].double()
    row = {"lr": lr, "k": k, "mode": mode, "n_unrestricted": int(keep.sum())}
    r = spearmanr(nt[keep].numpy(), rel[keep].numpy()).statistic if int(keep.sum()) > 2 else None
    row["unrestricted_rho"] = None if r is None or r != r else float(r)  # NaN (constant input) -> None
    for name, sel in (("pos", keep & (nt >= 2) & (A > 0)), ("neg", keep & (nt >= 2) & (A < 0))):
        n = int(sel.sum())
        row[f"n_{name}"] = n
        r = spearmanr(nt[sel].numpy(), rel[sel].numpy()).statistic if n > 2 else None
        row[f"rho_{name}"] = None if r is None or r != r else float(r)
    row["median_rel"] = float(rel[keep].median()) if int(keep.sum()) else None
    return row


def main():
    M, T, E = load()
    G = gates(M, E)
    gate_ok = all(ok for _, ok, _ in G) and len(M) == len(LRS)
    L = ["# E6 results: Qwen2.5-0.5B-Instruct storage-unit replay", "",
         "Generated by `analyze_q.py` from the committed outputs. Decision rules: PROTOCOL.md (fixed before any run).", "",
         "## Gates", "", "| gate | pass | value |", "|---|---|---|"]
    L += [f"| {n} | {'yes' if ok else '**NO**'} | {v} |" for n, ok, v in G]
    summary = {"gates_pass": gate_ok, "gates": [{"name": n, "pass": ok, "value": v} for n, ok, v in G]}
    if not gate_ok:
        L += ["", "**A gate failed or a condition is missing. Everything else is withheld (PROTOCOL).**"]
        (RES / "E6_RESULTS.md").write_text("\n".join(L) + "\n")
        (RES / "summary.json").write_text(json.dumps(summary, indent=1))
        print("\n".join(L))
        return

    D = data_summary()
    summary["data"] = D
    L += ["", "## Data", "",
          f"{D['episodes']} episodes in {D['groups']} groups ({D['groups_mixed_reward']} groups with mixed rewards, so A ≠ 0); "
          f"success rate {D['success_rate']:.3f}; mean turns {D['turns_mean']:.2f} {D['turns_hist']}; mean response tokens per "
          f"episode {D['response_tokens_mean']:.1f}; turns at the 48-token cap {D['turns_capped_48']}/{D['turns_total']}. Sampler: {D['sampler']}."]

    # ---- primary decision and parameter-space table
    L += ["", "## Parameter space (recompute): storage-induced gradient difference vs minibatch noise", "",
          "D = ‖g_turn − g_ep‖/‖g_ep‖; N_mb = minibatch noise of g_ep (same normalisation); C = cos(g_turn, g_ep). D below about 1e-4 is at the fp32 floor and cannot be told from 0 (PROTOCOL amendment 2: 2.6e-5 at δ ≡ 0 on 8 episodes).", "",
          "| lr | k | D | N_mb | D / N_mb | class | C | episode zeroed (all / A≠0) | in band [0.05, 0.30] |", "|---|---|---|---|---|---|---|---|---|"]
    prim = {}
    for lr in LRS:
        for p in M[lr]["points"]:
            pr, ep = p["param_recompute"], p["per"]["recompute"]["episode"]
            Dv, N = pr["D_turn"], pr["noise_N_mb"]
            cls = None if N is None else ("material" if Dv >= N else ("negligible" if Dv < 0.1 * N else "sub-noise"))
            z, zA = ep["zeroed"], ep.get("zeroed_A_nonzero")
            band = BAND[0] <= (zA if zA is not None else z) <= BAND[1]
            L.append(f"| {lr:g} | {p['k']} | {fmt(Dv)} | {fmt(N)} | {fmt(Dv / N if N else None)} | {cls if p['k'] > 0 else '(k=0: identity)'} | "
                     f"{fmt(pr['C_turn'], 6)} | {fmt(z, 3)} / {fmt(zA, 3)} | {'yes' if band else 'no'} |")
            if p["k"] == 3:
                prim[lr] = {"D": Dv, "N_mb": N, "class": cls, "episode_zeroed": z, "episode_zeroed_A_nonzero": zA, "in_band": band, "C": pr["C_turn"]}
    summary["primary"] = {f"{lr:g}": v for lr, v in prim.items()}
    L += ["", "**Primary decision (k = 3):** " + "; ".join(
        f"lr {lr:g}: D = {fmt(v['D'])} vs N_mb = {fmt(v['N_mb'])} → **{v['class']}** (episode zeroed among A≠0 = {fmt(v['episode_zeroed_A_nonzero'], 3)}, "
        f"{'inside' if v['in_band'] else 'outside'} the realism band)" for lr, v in prim.items()) + "."]

    # ---- credit space
    L += ["", "## Credit space (per-token credit ∂L/∂log π), both old-modes", "",
          "D_c = ‖c_R − c_ep‖/‖c_ep‖; mismatch = fraction of A≠0 tokens whose clip decision differs from the episode unit.", "",
          "| lr | k | old | ep. zeroed (A≠0) | turn D_c | turn mismatch | random D_c | fixed16 D_c | token D_c | recon D_c | ppo_token D_c | δ std | δ ICC(turn) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lr in LRS:
        for p in M[lr]["points"]:
            for mo in ("recompute", "rollout"):
                q = p["per"][mo]
                L.append(f"| {lr:g} | {p['k']} | {mo} | {fmt(q['episode'].get('zeroed_A_nonzero'), 3)} | {fmt(q['turn']['D_c'])} | "
                         f"{fmt(q['turn']['clip_mismatch_A_nonzero'], 3)} | {fmt(q['random']['D_c'])} | {fmt(q['fixed16']['D_c'])} | "
                         f"{fmt(q['token']['D_c'])} | {fmt(q['recon']['D_c'])} | {fmt(q['ppo_token']['D_c'])} | "
                         f"{fmt(q['drift'].get('tok_std'))} | {fmt(q['drift'].get('icc_turn'), 3)} |")

    # ---- P3, P4, P5
    mm = {lr: {p["k"]: p["per"]["recompute"]["turn"]["clip_mismatch_A_nonzero"] for p in M[lr]["points"]} for lr in LRS}
    dc = {lr: {p["k"]: p["per"]["recompute"]["turn"]["D_c"] for p in M[lr]["points"]} for lr in LRS}
    p3 = all(mm[lr][k] > 0 for lr in LRS for k in (1, 2, 3))
    c1 = mm[1e-5][3] > mm[1e-6][3]
    c2 = dc[1e-5][3] > dc[1e-6][3]
    mono = lambda d: all(d[k + 1] >= d[k] for k in (1, 2))  # noqa: E731
    c3 = mono(mm[1e-6]) and mono(dc[1e-6])
    c4 = mono(mm[1e-5]) and mono(dc[1e-5])
    n4 = sum((c1, c2, c3, c4))
    r0 = {lr: M[lr]["points"][0]["per"]["rollout"] for lr in LRS}
    p5 = {f"{lr:g}": {"episode_zeroed": r0[lr]["episode"]["zeroed"], "episode_zeroed_A_nonzero": r0[lr]["episode"].get("zeroed_A_nonzero"),
                      "turn_mismatch_A_nonzero": r0[lr]["turn"]["clip_mismatch_A_nonzero"], "turn_D_c": r0[lr]["turn"]["D_c"]} for lr in LRS}
    summary["P3"] = p3
    summary["P4"] = {"comparisons": [c1, c2, c3, c4], "holds": n4 == 4, "partial": n4 == 3}
    summary["P5_rollout_k0"] = p5
    L += ["", "## Predictions", "",
          f"- **P3** (turn vs episode clip mismatch among A≠0 tokens > 0 at every k ≥ 1, recompute): **{'holds' if p3 else 'does not hold'}** "
          f"({', '.join(f'lr {lr:g}: ' + '/'.join(fmt(mm[lr][k], 3) for k in (1, 2, 3)) for lr in LRS)}).",
          f"- **P4** (four comparisons: mismatch lr↑ at k=3 {c1}; D_c lr↑ at k=3 {c2}; monotone in k at 1e-6 {c3}; at 1e-5 {c4}): "
          f"**{'holds' if n4 == 4 else ('partial (3 of 4)' if n4 == 3 else f'does not hold ({n4} of 4)')}**.",
          "- **P5** (rollout mode at k = 0; bf16 sampler vs fp32 trainer, no prior): " + "; ".join(
              f"lr {k_}: episode zeroed {fmt(v['episode_zeroed'], 3)} (A≠0: {fmt(v['episode_zeroed_A_nonzero'], 3)}), turn mismatch {fmt(v['turn_mismatch_A_nonzero'], 3)}, turn D_c {fmt(v['turn_D_c'])}"
              for k_, v in p5.items()) + "." + (" **Zeroed fraction above 0.30: at GSPO's ε, training–inference mismatch alone dominates the clip in bypass mode on this model.**"
                                                  if any((v["episode_zeroed_A_nonzero"] or v["episode_zeroed"]) > 0.30 for v in p5.values()) else "")]

    # ---- behaviour screen
    L += ["", "## Behaviour screen (screening, not inference)", "",
          "ratio = (Δ·u)/(g_ep·u), Δ = g_turn − g_ep: the change storage makes to the update's first-order effect on the behaviour, relative to the intended update's.", "",
          "| u | lr | k | ratio | cos(Δ, u) | cos(g_ep, u) |", "|---|---|---|---|---|---|"]
    beh = {}
    for u in ("u_succ", "u_short"):
        vals = []
        for lr in LRS:
            for p in M[lr]["points"]:
                if p["k"] == 0:
                    continue
                b = p["param_recompute"][u]
                r = None if b is None else b["ratio"]
                vals.append(r)
                L.append(f"| {u} | {lr:g} | {p['k']} | {fmt(r)} | {fmt(None if b is None else b['cos_delta'])} | {fmt(None if b is None else b['cos_g_ep'])} |")
        v = [x for x in vals if x is not None]
        sys_ = len(v) == 6 and (all(x > 0 for x in v) or all(x < 0 for x in v)) and sum(abs(x) >= 0.05 for x in v) >= 4
        beh[u] = {"ratios": vals, "systematic": sys_}
    summary["behaviour"] = beh
    L += [""] + [f"- **{u}:** {'systematic preference (all 6 same sign, ≥ 4 with |ratio| ≥ 0.05)' if b['systematic'] else 'no evidence of a systematic behavioural preference at this scale'}."
                 for u, b in beh.items()]
    L += ["- The 6 values per direction come from one rollout batch (pseudo-replication)."]

    # ---- per-episode
    rows = [r for lr in LRS for k in range(4) for mo in ("recompute", "rollout") if not (mo == "recompute" and k == 0)
            for r in [per_episode(lr, k, mo)] if r is not None]
    summary["per_episode"] = rows
    L += ["", "## Per-episode credit discrepancy vs number of turns (descriptive)", "",
          "| lr | k | old | n (≥2 turns, A>0) | ρ_s A>0 | n (≥2 turns, A<0) | ρ_s A<0 | unrestricted ρ_s (confounded) | median rel. disc. |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['lr']:g} | {r['k']} | {r['mode']} | {r['n_pos']} | {fmt(r['rho_pos'], 3)} | {r['n_neg']} | {fmt(r['rho_neg'], 3)} | "
                 f"{fmt(r['unrestricted_rho'], 3)} | {fmt(r['median_rel'])} |")

    # ---- trajectory sanity
    L += ["", "## Pass-1 trajectory (episode-GSPO updates)", "", "| lr | k | ‖g_ep‖ | pre-clip norm | episode zeroed | loss |", "|---|---|---|---|---|---|"]
    for lr in LRS:
        for s in T[lr]["steps"]:
            L.append(f"| {lr:g} | {s['k']} | {fmt(s['g_ep_norm'])} | {fmt(s['clip_grad_norm_pre'])} | {fmt(s['episode_zeroed'], 3)} | {fmt(s['loss'])} |")
    (RES / "E6_RESULTS.md").write_text("\n".join(L) + "\n")
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print("\n".join(L))


if __name__ == "__main__":
    main()
