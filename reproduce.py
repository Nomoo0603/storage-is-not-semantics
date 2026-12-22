"""One command: the mechanism, the fix, and every committed E7/E8 analysis recomputed from committed files.

    .venv/bin/python reproduce.py          (CPU, torch + numpy; about two minutes; no model download)

1. Mechanism (minimal_repro.py, < 1 s): GSPO's gradient depends on how one episode is stored,
   on-policy it does not, and the episode statistic restores it.
2. Fix in verl's real code (correction/, pytest: loss, PPO loss entry point, episode-id
   producer). Needs the patched verl worktree next to the repository
   (scripts/setup_correction.sh); skipped with a note if absent.
3. E7 (batch scaling at fixed theta) and E8 (online): every committed analysis is recomputed from
   its compact per-group / per-iteration statistics (stats.npz plus groups.jsonl or log.jsonl)
   in a scratch directory and compared, field by field, with the committed analysis.json (the
   recon arm's three parameter-state fields need the uncommitted 650 MB states and are listed as
   not recomputable), as is the exploratory runs/exploratory_prefix.json. Then the preregistered
   verdicts (evaluate_protocol.py, run on the committed analyses only) and the paper's E7/E8
   tables (paper/make_e7_tables.py) are regenerated and compared with the committed files.
   Only runs in the committed tree (HEAD) count: a local or staged run is ignored.

Steps 1-3 need no gradients and no model. Producing the statistics themselves takes the GPU-free
but hours-long passes in experiments/e7_batch_scaling (chain_conf.sh) and experiments/e8_online.
Exit status 0 iff every step that ran matched. A step or test that was skipped is reported as
SKIPPED, never as ok. E3/E4/E6/T1 are not recomputed here (see EXPERIMENTS.md for their commands).
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
E7 = ROOT / "experiments" / "e7_batch_scaling"
E8 = ROOT / "experiments" / "e8_online"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, **kw)


try:
    IN_GIT = run(["git", "rev-parse", "--git-dir"]).returncode == 0
except FileNotFoundError:  # no git binary
    IN_GIT = False


def committed(p):
    """True if p is in the committed tree (HEAD), or, outside git as in the release tarball, if it
    exists. Staged or untracked local runs do not count."""
    if not p.exists():
        return False
    if not IN_GIT:
        return True
    rel = p.resolve().relative_to(ROOT.resolve()).as_posix()
    return run(["git", "cat-file", "-e", f"HEAD:{rel}"]).returncode == 0


def max_rel_diff(a, b, keys):
    """Largest relative difference over the numbers under the given top-level keys (absolute if the
    committed value is 0; non-finite values must match exactly)."""
    worst = 0.0

    def walk(x, y):
        nonlocal worst
        if isinstance(x, dict) and isinstance(y, dict):
            for k in x:
                if k in y:
                    walk(x[k], y[k])
        elif isinstance(x, list) and isinstance(y, list):
            for u, v in zip(x, y):
                walk(u, v)
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if math.isfinite(x) and x != 0:
                worst = max(worst, abs(x - y) / abs(x))
            elif x == 0:
                worst = max(worst, abs(y))
            elif not (x == y or (math.isnan(x) and math.isnan(y))):  # inf or nan must match exactly
                worst = math.inf
    for k in keys:
        if k in a and k in b:
            walk(a[k], b[k])
    return worst


def step1():
    print("== 1. Mechanism: minimal_repro.py")
    r = run([PY, "minimal_repro.py"])
    print("\n".join("   " + l for l in r.stdout.strip().splitlines()[-12:]))
    return r.returncode == 0


def step2():
    print("== 2. The correction in verl's real code: correction/ (pytest)")
    import os
    wt = Path(os.environ.get("VERL_PATCHED", ROOT.parent / "fw_hist" / "verl-correction"))
    if not wt.is_dir():
        print(f"   SKIPPED: no patched verl worktree at {wt} (make it with scripts/setup.sh and scripts/setup_correction.sh)")
        return "SKIPPED"
    r = run([PY, "-m", "pytest", "-q", "-rs", "correction/"])
    lines = r.stdout.strip().splitlines() or ["(no output)"]
    print("   " + lines[-1])
    for l in lines:
        if l.startswith("SKIPPED"):
            print("   " + l)
    if r.returncode != 0:
        return "FAILED"
    return "SKIPPED (some tests)" if "skipped" in lines[-1] else "ok"


def recompute(run_dir, script, files, extra=(), others=()):
    """Copy a committed run (and any run it reads: `others` = [(run_dir, files, flag)]) to a temp dir,
    re-run its analysis there, and return the new analysis.json. Committed files are never written."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / run_dir.name
        tmp.mkdir()
        for f in files:
            shutil.copy(run_dir / f, tmp / f)
        args = list(extra)
        for od, ofiles, flag in others:
            ot = Path(td) / ("other_" + od.name)
            ot.mkdir()
            for f in ofiles:
                shutil.copy(od / f, ot / f)
            args += [flag, str(ot)]
        r = run([PY, str(script), str(tmp), *args])
        if r.returncode != 0:
            return None, r.stderr[-600:]
        return json.loads((tmp / "analysis.json").read_text()), None


def compare(ref, new):
    """Max relative difference over every number in the committed analysis, and the top-level keys
    the recomputation could not produce."""
    return max_rel_diff(ref, new, list(ref)), [k for k in ref if k not in new]


def step3():
    ok = True
    print("== 3a. E7: every committed run recomputed from stats.npz + groups.jsonl (all fields)")
    e7_files = ["stats.npz", "groups.jsonl", "run.json"]
    pair = {"confA_mid": "confB_mid", "confB_mid": "confA_mid"}  # the cross-pool prediction (H3)
    for d in sorted(p.parent for p in (E7 / "runs").glob("*/analysis.json") if committed(p)):
        if not (d / "stats.npz").exists():
            continue
        ref = json.loads((d / "analysis.json").read_text())
        others = [(E7 / "runs" / pair[d.name], e7_files, "--predict-from")] if d.name in pair else []
        new, err = recompute(d, E7 / "analyze_e7.py", e7_files, others=others)
        if new is None:
            print(f"   {d.name}: FAILED to recompute\n{err}")
            ok = False
            continue
        dev, missing = compare(ref, new)
        t = new["units"]["turn"]
        ci = lambda v: f"[{v[0]:.3g}, {v[1]:.3g}]"
        print(f"   {d.name:28s} N={new['N_groups']:4d} clip {new['clip_episode_all']:.3f}  turn: n* {t['n_star']:.3g} "
              f"{ci(t['n_star_ci'])} groups, z {t['z']:.1f}, T_c(8) {t['Tc_at_8']:.3g} {ci(t['Tc_at_8_ci'])}; "
              f"max rel. diff vs committed {dev:.1e}" + (f"; NOT RECOMPUTED: {missing}" if missing else ""))
        ok &= dev < 1e-9 and not missing
    print("== 3b. E8: every committed run recomputed from stats.npz + log.jsonl (all fields)")
    e7_ref = E7 / "runs" / "pooled_confA_mid+confB_mid" / "analysis.json"
    for d in sorted(p.parent for p in (E8 / "runs").glob("*/analysis.json") if committed(p)):
        if not (d / "stats.npz").exists():
            continue
        ref = json.loads((d / "analysis.json").read_text())
        files = ["stats.npz", "log.jsonl"] + (["run.json"] if (d / "run.json").exists() else [])
        extra = ["--e7", str(e7_ref)] if "e7_fixed_theta" in ref else []
        others = [(E8 / "runs" / "episode", ["log.jsonl"], "--recon-vs")] if "recon_vs_episode" in ref else []
        new, err = recompute(d, E8 / "analyze_e8.py", files, extra=extra, others=others)
        if new is None:
            print(f"   {d.name}: FAILED to recompute\n{err}")
            ok = False
            continue
        dev, missing = compare(ref, new)
        print(f"   {d.name:14s} T={new['iterations']:3d} U_Delta {new['U_delta']:.3g} ± {new['U_delta_se']:.2g} "
              f"(z {new['z_delta']:.2f}); T* {new['T_star_steps']:.3g}; T_cross {new['T_cross_steps']:.3g} "
              f"[{new['T_cross_ci'][0]:.3g}, {new['T_cross_ci'][1]:.3g}]; max rel. diff vs committed {dev:.1e}"
              + (f"; NOT RECOMPUTED: {missing}" if missing else ""))
        if "recon_vs_episode" in ref:
            st = [k for k in ref["recon_vs_episode"] if k not in new.get("recon_vs_episode", {})]
            if st:
                print(f"   {'':14s} not recomputable from committed files (parameter states are not committed): {', '.join(st)}")
        ok &= dev < 1e-9 and not missing
    prefix_json = E8 / "runs" / "exploratory_prefix.json"
    if committed(prefix_json):
        ref = json.loads(prefix_json.read_text())["results"]
        devs = []
        for rr in ref:
            r = run([PY, str(E8 / "exploratory_prefix.py"), rr["run"], str(rr["first_T"])])
            if r.returncode != 0:
                print(f"   exploratory prefix {rr['run']} T={rr['first_T']}: FAILED\n{r.stderr[-600:]}")
                ok = False
                continue
            devs.append(max_rel_diff(rr, json.loads(r.stdout), list(rr)))
        print(f"   exploratory_prefix.json ({len(ref)} cases, exploratory): max rel. diff vs committed "
              f"{max(devs) if devs else float('nan'):.1e}")
        ok &= bool(devs) and max(devs) < 1e-9
    print("== 3c. Preregistered verdicts and paper tables regenerated from the committed analyses")
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td) / "runs"
        for p in (E7 / "runs").glob("*/analysis.json"):
            if committed(p):
                (runs / p.parent.name).mkdir(parents=True)
                shutil.copy(p, runs / p.parent.name / "analysis.json")
        for f in ("gate_decomp.json", "gate_theta0_warm/groups.jsonl"):  # inputs of gates 1 and 3
            (runs / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(E7 / "runs" / f, runs / f)
        r = run([PY, str(E7 / "evaluate_protocol.py"), str(runs)])
        if r.returncode != 0:
            print("   evaluate_protocol.py failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
        ref = json.loads((E7 / "runs" / "PROTOCOL_VERDICTS.json").read_text())
        new = json.loads((runs / "PROTOCOL_VERDICTS.json").read_text()) if r.returncode == 0 else {}
        drop = lambda v: {k: x for k, x in v.items() if k != "runs_dir"}
        same = r.returncode == 0 and drop(ref) == drop(new)
        print(f"   PROTOCOL_VERDICTS.json: {'identical' if same else 'DIFFERS'} (all_gates_pass {new.get('all_gates_pass')}, "
              f"H1 {new.get('hypotheses', {}).get('H1')}, H4 {new.get('hypotheses', {}).get('H4', {}).get('verdict')})")
        ok &= same
        tex = Path(td) / "e7_tables.tex"
        r = run([PY, "paper/make_e7_tables.py", str(tex)])
        same = r.returncode == 0 and tex.read_text() == (ROOT / "paper" / "e7_tables.tex").read_text()
        print(f"   paper/e7_tables.tex: {'identical' if same else 'DIFFERS'}")
        ok &= same
    return ok


if __name__ == "__main__":
    status = lambda v: v if isinstance(v, str) else ("ok" if v else "FAILED")
    results = {k: status(v) for k, v in {"mechanism": step1(), "verl correction": step2(),
                                          "E7/E8 recomputation": step3()}.items()}
    print("== summary: " + ", ".join(f"{k}: {v}" for k, v in results.items()))
    sys.exit(1 if "FAILED" in results.values() else 0)
