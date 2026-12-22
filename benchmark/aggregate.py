"""Aggregate benchmark results against the pre-registered kill criteria (BET.md).

    python -m benchmark.aggregate [--rules 3] [--rules 4 ...]

Reads benchmark/results/<bug>_<side>_v<R>.json and control-*_v<R>.json. Writes
benchmark/RESULTS.md (a generated section per rules version) and benchmark/results/summary.json.

Counting rule (fixed here, after the data; it is the natural reading of K-C, but disclosed):
- An arm **detects** a bug if some oracle fails on >= 1 pre-fix trial and on 0 post-fix
  trials (a *discriminating* oracle).
- An oracle that fails on any post-fix trial, or on a negative control, is a **false
  positive** unless traced to a genuine remaining bug. None has been so traced, so all count.
- The shrunk size is the pre-fix first detection's shrunk counterexample, reported only when
  that first detection's oracle is discriminating.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
ARMS = ("A0", "A1", "A2", "A3", "A3on")
BUGS = ["slime-2457", "transformers-ga", "slime-2247", "skyrl-1353", "skyrl-1507", "prime-2562",
        "openrlhf-gspo", "verl-5366"]
# Flags on negative controls traced to the *code* (not to a declaration): not oracle false
# positives under K-C's wording ("not traced to a genuine remaining bug"). Each needs a
# finding file with the trace. Anything not listed here counts as a false positive.
TRACED = {"control:nemo-rl:grpo-nokl/no-loo": "R10 traced to NeMo RL's one-pass float32 group std "
          "(nemo_rl/algorithms/utils.py:235-242 @ecdd5930); findings/007; known class (#4158, #5092)"}
# Every false positive the method raised in this session, including runs superseded by a
# correction, so the generated tables (which show only the latest run per version) hide none.
FP_LEDGER = [
    ("FP #1", "skyrl-1353 post", "v1", "R07 58/60 (A3)", "declaration: R07 claimed with a KL-loss term", "v2 rule; v4 calibration"),
    ("FP #2", "prime-2562 post", "v2", "R11 41/60 (A3)", "declaration: R11 claimed with a (log-ratio)^2 KL term", "v3 rule; v4 calibration"),
    ("FP #3", "verl-5366 post", "v3", "R07 1/60 (A3)", "declaration: R07 claimed for GRPO with adv_eps != 0", "v4 calibration"),
    ("FP #4", "prime-rl control", "v3", "R11 11/60 (A3)", "my control declaration: documented solved-all threshold (docs/algorithms.md:378) removed R10 but not R11", "hand correction only; v4 cannot see it"),
    ("harness", "transformers-ga pre", "v3", "ref 11/60 (A1)", "SUT glue: leaf decoder invalid for log-prob >= 0 at sigma 0.3", "SUT domain restriction (glue, both sides)"),
]
NOT_BUILT = {"nemo-rl-3882": "duplicate-prompt groups: axis not in the generator",
             "trl-6024": "pure per-step rescaling: recorded as `scale`, never a detection"}


# Held-out set (benchmark/HELDOUT.md): screened and run after rules v4 was frozen (4333f71).
# (bug, fixed side): df78645 uses the later fix c5bebd1 as pre-registered (kill rule clause (a)).
HELD_OUT = [("openrlhf-df78645", "later"), ("slime-1372", "post"), ("verl-5417", "post"), ("skyrl-1296", "post")]
HELD_NOT_BUILT = {"trl-4454": "GFPO filtering inside the generation method; not buildable as a hybrid SUT"}


def held_out(rv):
    """Held-out rows under the same counting rule. Shrunk sizes come from the post hoc validity
    check (shrink_validity.jsonl): a differential-shrink size replaces an invalid one."""
    valid = {}
    vp = RES / "shrink_validity.jsonl"
    if vp.exists():
        for line in vp.read_text().splitlines():
            d = json.loads(line)
            valid[(d["bug"], d["arm"])] = d
    rows = {}
    for bug, fixed in HELD_OUT:
        pre, post = load(bug, "pre", rv), load(bug, fixed, rv)
        if pre is None or post is None:
            continue
        r = {"fixed_side": fixed, "commit_pre": pre["commit"], "commit_fixed": post["commit"],
             "calibration_dropped": sorted((pre.get("calibration") or {}).get("dropped", {})),
             "arms": {arm: arm_outcome(pre, post, arm) for arm in ARMS}}
        for arm in ARMS:
            f, v = r["arms"][arm].get("first"), valid.get((bug, arm))
            if f and v:
                f["shrunk_valid"] = v["valid_counterexample"]
                if not v["valid_counterexample"] and v.get("differential_shrunk"):
                    f["shrunk_tokens_frozen"] = f["shrunk_tokens"]
                    f["shrunk_tokens"] = v["differential_shrunk"]["tokens"]
        rows[bug] = r
    n = len(rows) + len(HELD_NOT_BUILT)
    det = {arm: sorted(b for b, r in rows.items() if r["arms"][arm]["state"] == "detected") for arm in ARMS}
    fp = {arm: sorted(b for b, r in rows.items() if r["arms"][arm].get("false_positive")) for arm in ARMS}
    return {"rows": rows, "not_built": HELD_NOT_BUILT, "detected": det, "n_included": n,
            "fp_on_fixed_side": fp}


def load(bug, side, rv):
    p = RES / f"{bug}_{side}_v{rv}.json"
    return json.loads(p.read_text()) if p.exists() else None


def arm_outcome(pre, post, arm):
    a, b = pre["arms"][arm], post["arms"][arm]
    if a.get("note"):
        return {"state": "no-oracle"}
    pre_fail = {o: v["fail"] for o, v in a["by_oracle"].items() if v["fail"]}
    post_fail = {o: v["fail"] for o, v in b["by_oracle"].items() if v["fail"]}
    disc = {o: n for o, n in pre_fail.items() if o not in post_fail}
    out = {"pre_fail": pre_fail, "post_fail": post_fail, "discriminating": disc,
           "pre_trials_flagged": a["detections"], "post_trials_flagged": b["detections"],
           "trials": a["trials"], "errors": a["errors"] + b["errors"]}
    out["state"] = "detected" if disc else "missed"
    out["false_positive"] = bool(post_fail)
    f, s = a.get("first"), a.get("shrunk")
    if disc and f and f["oracle"] in disc and s:
        out["first"] = {"oracle": f["oracle"], "sigma": f["sigma"], "shrunk_tokens": s["tokens"],
                        "shrunk_episodes": s["episodes"], "shrunk_sigma": s["sigma"]}
    return out


def controls(rv):
    out = {}
    for p in sorted(RES.glob(f"control-*_v{rv}.json")):
        r = json.loads(p.read_text())
        out[r["sut"]] = {a: {"flagged": x["detections"], "trials": x["trials"],
                             "fail": {o: v["fail"] for o, v in x["by_oracle"].items() if v["fail"]}}
                         for a, x in r["arms"].items()}
    return out


def summarise(rv):
    rows, missing = {}, []
    for bug in BUGS:
        pre, post = load(bug, "pre", rv), load(bug, "post", rv)
        if pre is None or post is None:
            missing.append(bug)
            continue
        rows[bug] = {"commit_pre": pre["commit"], "commit_post": post["commit"],
                     "reference": pre.get("meta", {}).get("reference", "pre-freeze"),
                     "calibration_dropped": sorted((pre.get("calibration") or {}).get("dropped", {})),
                     "arms": {arm: arm_outcome(pre, post, arm) for arm in ARMS}}
    ctrl = controls(rv)
    built = len(rows)
    det = {arm: sorted(b for b, r in rows.items() if r["arms"][arm]["state"] == "detected") for arm in ARMS}
    fp_bugs = {arm: sorted(b for b, r in rows.items() if r["arms"][arm].get("false_positive")) for arm in ARMS}
    fp_ctrl = {arm: sorted(c for c, x in ctrl.items() if arm in x and x[arm]["flagged"] and c not in TRACED)
               for arm in ARMS}
    traced_ctrl = {arm: sorted(c for c, x in ctrl.items() if arm in x and x[arm]["flagged"] and c in TRACED)
                   for arm in ARMS}
    sizes = [r["arms"]["A3"]["first"]["shrunk_tokens"] for r in rows.values()
             if r["arms"]["A3"].get("first")]
    a3, a1, a3on = set(det["A3"]), set(det["A1"]), set(det["A3on"])
    denom_all = built + len(NOT_BUILT)
    k = {
        "K-A (<5 bugs built)": {"built": built, "triggered": built < 5},
        "K-B (A1 detects all of A3's, or all but one)": {
            "A3_only": sorted(a3 - a1), "triggered": len(a3 - a1) <= 1},
        "K-C (A3 < 60% or any unexplained FP)": {
            "A3_rate_built": f"{len(a3)}/{built}", "A3_rate_incl_not_built": f"{len(a3)}/{denom_all}",
            "fp_on_post_fix": fp_bugs["A3"], "fp_on_controls": fp_ctrl["A3"],
            "control_flags_traced_to_code": traced_ctrl["A3"],
            "triggered": (len(a3) / denom_all < 0.6) or bool(fp_bugs["A3"]) or bool(fp_ctrl["A3"])},
        "K-D (>=80% of A3 detections also on-policy)": {
            "also_A3on": f"{len(a3 & a3on)}/{len(a3)}",
            "triggered": bool(a3) and len(a3 & a3on) / len(a3) >= 0.8},
    }
    success = {
        "A3 >= 80%": f"{len(a3)}/{built} built; {len(a3)}/{denom_all} incl. not built",
        "0 unexplained FP": not (fp_bugs["A3"] or fp_ctrl["A3"]),
        "median shrunk <= 8 tokens": (statistics.median(sizes) if sizes else None),
        "A1 misses >= 2 that A3 catches": len(a3 - a1),
    }
    out = {"rules_version": rv, "missing": missing, "rows": rows, "not_built": NOT_BUILT, "controls": ctrl,
           "detected": det, "fp_bugs": fp_bugs, "fp_controls": fp_ctrl, "shrunk_tokens_A3": sizes,
           "kill": k, "success": success}
    if rv >= 4:
        out["held_out"] = held_out(rv)
    return out


def cell(o):
    if o["state"] == "no-oracle":
        return "–"
    s = "**caught**" if o["state"] == "detected" else "miss"
    if o["state"] == "detected":
        top = (o.get("first") or {}).get("oracle") or max(o["discriminating"], key=o["discriminating"].get)
        s += f" {top} {o['discriminating'][top]}/{o['trials']}"
        if o.get("first"):
            s += f", {o['first']['shrunk_tokens']} tok"
    if o.get("false_positive"):
        s += " · FP " + ",".join(f"{k}:{v}" for k, v in o["post_fail"].items())
    return s


def markdown(S):
    rv = S["rules_version"]
    L = [f"## Rules v{rv}", ""]
    if S["missing"]:
        L += [f"Missing results (not yet run): {', '.join(S['missing'])}", ""]
    L += ["| bug | " + " | ".join(ARMS) + " |", "|---|" + "---|" * len(ARMS)]
    for b, r in S["rows"].items():
        L.append(f"| {b} | " + " | ".join(cell(r["arms"][a]) for a in ARMS) + " |")
    for b, why in S["not_built"].items():
        L.append(f"| {b} (not built) | " + " | ".join("miss*" for _ in ARMS) + " |")
    L += ["", "Cells: `caught <oracle> <pre-fix trials flagged>/60, <shrunk tokens>`; "
          "`FP <oracle>:<post-fix trials flagged>`; `–` = arm has no applicable oracle; "
          "`miss*` = qualifying bug not built (see SCREENING.md), counted as a miss.", ""]
    if S["controls"]:
        L += ["Negative controls (current code, believed correct):", ""]
        for c, x in S["controls"].items():
            L.append(f"- {c}: " + ", ".join(f"{a} {v['flagged']}/{v['trials']}" + (f" {v['fail']}" if v['fail'] else "")
                                             for a, v in x.items()))
        L.append("")
    H = S.get("held_out")
    if H:
        L += ["### Held-out (pre-registered after v4 was frozen; benchmark/HELDOUT.md)", "",
              "| bug | fixed side | " + " | ".join(ARMS) + " |", "|---|---|" + "---|" * len(ARMS)]
        for b, r in H["rows"].items():
            L.append(f"| {b} | {r['fixed_side']} | " + " | ".join(cell(r["arms"][a]) for a in ARMS) + " |")
        for b in H["not_built"]:
            L.append(f"| {b} (not built) | – | " + " | ".join("miss*" for _ in ARMS) + " |")
        L += ["", "Held-out detections: " + ", ".join(f"{a} {len(H['detected'][a])}/{H['n_included']}" for a in ARMS)
              + ". Unexplained flags on the fixed side: "
              + (", ".join(f"{a}: {v}" for a, v in H["fp_on_fixed_side"].items() if v) or "none") + ".", ""]
    L += ["Kill criteria (BET.md):", ""]
    for name, v in S["kill"].items():
        L.append(f"- **{name}: {'TRIGGERED' if v['triggered'] else 'not triggered'}** — "
                 + "; ".join(f"{k}={v2}" for k, v2 in v.items() if k != "triggered"))
    L += ["", "Success bar: " + "; ".join(f"{k}: {v}" for k, v in S["success"].items()), ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, action="append")
    a = ap.parse_args()
    versions = a.rules or [3, 4]
    summ = {v: summarise(v) for v in versions}
    (RES / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    head = ["# Benchmark results (generated by `python -m benchmark.aggregate`; do not edit)", "",
            "Raw per-trial data: `benchmark/results/*.json`. Narrative and false-positive analysis:",
            "`benchmark/LOG.md`. Screening and deviations: `benchmark/SCREENING.md`.", "",
            "Counting rule" + __doc__.split("Counting rule")[1], ""]
    led = ["## Every false positive raised this session (the tables below show only the latest run)", "",
           "| id | where | rules | flag | cause | removed by |", "|---|---|---|---|---|---|"]
    led += [f"| {a} | {b} | {c} | {d} | {e} | {f} |" for a, b, c, d, e, f in FP_LEDGER]
    led += ["", "Control flags traced to the code (not counted as false positives under K-C):", ""]
    led += [f"- {k}: {v}" for k, v in TRACED.items()]
    led += ["", "**Read the v4 section as retrospective.** v4 was written after all 8 bugs were read, and the "
            "FP #4 and harness corrections were made after seeing their flags. Its pre-registered held-out "
            "test is the \"Held-out\" subsection of Rules v4 below (benchmark/HELDOUT.md): A3 3/5, "
            "no unexplained flag on any fixed side. That is one small test, not a general validation.", ""]
    body = "\n".join(led) + "\n" + "\n".join(markdown(summ[v]) for v in versions)
    (HERE / "RESULTS.md").write_text("\n".join(head) + body)
    print(body)


if __name__ == "__main__":
    main()
