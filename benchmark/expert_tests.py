"""The "five simple expert tests" arm (benchmark/LIMITATIONS.md, "What would change the conclusion").

    python -m benchmark.expert_tests            # every bug, both sides, own subprocess each
    python -m benchmark.expert_tests --table    # aggregate results/expert/*.json

Written and committed BEFORE it was run on any bug (2026-12-17). The question: do five
invariance tests of the kind a framework maintainer writes (one fixed hand-sized batch, no
declared objective, no reference implementation, no random search, no shrinking) detect the
same historical bugs as the harness (arms A1/A3 in RESULTS.md)? If they do, the contribution
is those five tests, not the harness.

The tests, applied to every SUT where the runtime supports the layout (``sut.supports``):
  X1 micro-batch invariance   credit(canonical) == credit(micro_batch_size=1)
  X2 DP invariance            credit(canonical) == credit(dp_size=2)
  X3 move the cut             credit(split at 1/3) == credit(split at 2/3)   (multirow SUTs only;
                              cf. verl #8984's test: compares two segmentations, not to a joined row)
  X4 scalar loss equality     L equal across canonical, mb=1, dp=2, padded, split (if multirow)
  X5 padding-width invariance credit(canonical) == credit(each row right-padded by 7 masked slots)

Equality is strict (relative max-abs error <= RTOL = 1e-5, as torch.testing.assert_close would
apply it): unlike the harness, a pure positive rescaling FAILS here. That is what a plain
equality test does, and it is the main structural difference from the harness's oracle.

Fixed batch, chosen before running: 2 groups x 4 rollouts, lengths 2..6, binary rewards, 30%
tool (masked) tokens, seed 20261217, all within the SUT's declared generator domain (a
maintainer writes tests inside the function's documented domain; the domain constraints are the
same glue restrictions the harness uses). Two variants are reported:
  X-on   the five tests at the on-policy point only (sigma = 0), what most suites do;
  X-off  the same five tests at sigma = 0 and at one off-policy point (sigma = 0.3, seed 2).
Counting rule: the same as RESULTS.md. A test detects a bug if it fails on the pre-fix side and
passes on the post-fix side; a test that fails on the post-fix side is a false positive.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results" / "expert"
BUGS = ["slime_2457", "transformers_ga", "slime_2247", "skyrl_1353", "skyrl_1507", "prime_2562",
        "openrlhf_gspo", "verl_5366",  # built set (RESULTS.md)
        "slime_1372", "openrlhf_df78645", "skyrl_1296", "verl_5417"]  # held-out set (HELDOUT.md)
SEED = 20261217
# Comparison side per bug: the harness's held-out protocol pre-registered `later` (c5bebd1,
# OpenRLHF #1249) as the fixed side for df78645, because df78645 itself left the micro-batch
# defect in place (HELDOUT.md, Verdict). The same rule is applied to this arm (added after the
# first run showed X1 failing on df78645's `post`; disclosed in EXPERIMENTS.md).
FIXED_SIDE = {"openrlhf_df78645": "later"}


def _split_at(b, frac):
    """Every episode row cut into 2 rows at round(T * frac) (clamped to [1, T-1])."""
    from unitprobe.batch import Row
    nb = b.clone()
    out = []
    for r in b.rows:
        T = r.T
        if T < 2:
            out.append(copy.deepcopy(r))
            continue
        c = min(max(round(T * frac), 1), T - 1)
        for s, (lo, hi) in enumerate(((0, c), (c, T))):
            out.append(Row(tok=r.tok[lo:hi].clone(), mask=r.mask[lo:hi].clone(),
                           logp_old=r.logp_old[lo:hi].clone(), logp_ref=r.logp_ref[lo:hi].clone(),
                           logp_rollout=r.logp_rollout[lo:hi].clone(), reward=r.reward,
                           episode=r.episode, group=r.group, seg=s, nseg=2))
    nb.rows = out
    return nb


def _fixed_batch(sut):
    from unitprobe.batch import make_batch
    d = sut.domain
    kinds = d.get("reward_kinds", ("binary", "continuous"))
    tools = d.get("tool_fracs", (0.0, 0.3))
    gs = min(max(4, d.get("min_group", 2)), d.get("max_group", 4))
    return make_batch(n_groups=min(2, d.get("max_groups", 3)), group_size=gs,
                      len_range=(2, min(6, d.get("max_len", 6))), seed=SEED,
                      reward_kind="binary" if "binary" in kinds else kinds[0],
                      tool_frac=0.3 if 0.3 in tools else tools[0])


def _strict(c1, c2):
    from unitprobe.runner import compare
    r = compare(c1, c2, "equal")
    return {"ok": bool(r["ok"]), "err": r.get("err"), "scale_only": bool(r.get("scale_only")),
            "k": r.get("k")}


def run_tests(sut, point):
    from unitprobe.batch import credit, leaves
    from unitprobe.relations import REGISTRY
    canon = {"dp_size": 1, "micro_batch_size": None}
    b = _fixed_batch(sut)
    res = {}

    def cr(batch, rt):
        why = sut.supports(rt)
        if why:
            raise NotImplementedError(f"N/A: {why}")
        return credit(lambda bb, lps: sut.loss(bb, lps, rt), batch, point)

    def guarded(name, fn):
        try:
            res[name] = fn()
        except NotImplementedError as e:
            res[name] = {"status": "na", "detail": str(e)[:200]}
        except Exception as e:  # noqa: BLE001
            res[name] = {"status": "error", "detail": f"{type(e).__name__}: {str(e)[:200]}"}

    c0 = {}
    guarded("_canonical", lambda: c0.update(cr(b, canon)) or {"status": "ok"})
    if res["_canonical"].get("status") != "ok":
        return {k: res["_canonical"] for k in ("X1", "X2", "X3", "X4", "X5")}

    def st(r):
        return dict(r, status="pass" if r["ok"] else "fail")

    guarded("X1", lambda: st(_strict(c0, cr(b, dict(canon, micro_batch_size=1)))))
    guarded("X2", lambda: st(_strict(c0, cr(b, dict(canon, dp_size=2)))))
    if sut.multirow:
        guarded("X3", lambda: st(_strict(cr(_split_at(b, 1 / 3), canon), cr(_split_at(b, 2 / 3), canon))))
    else:
        res["X3"] = {"status": "na", "detail": "SUT is not multirow"}
    bpad, _ = REGISTRY["R04"].transform(b, dict(canon))
    guarded("X5", lambda: st(_strict(c0, cr(bpad, canon))))

    def scalar():
        L0 = c0["__loss__"]
        layouts = {"mb1": (b, dict(canon, micro_batch_size=1)), "dp2": (b, dict(canon, dp_size=2)),
                   "pad": (bpad, canon)}
        if sut.multirow:
            layouts["split"] = (_split_at(b, 1 / 2), canon)
        errs, na = {}, []
        for k, (bb, rt) in layouts.items():
            if sut.supports(rt):
                na.append(k)
                continue
            lps = leaves(bb, point)
            L = float(sut.loss(bb, lps, rt).detach())
            errs[k] = abs(L - L0) / max(abs(L0), 1e-12)
        ok = all(v <= 1e-5 for v in errs.values())
        return {"status": "pass" if ok else "fail", "ok": ok, "rel_err": errs, "na": na, "L0": L0}

    guarded("X4", scalar)
    res.pop("_canonical")
    return res


def child(mod_name, side):
    sys.path.insert(0, str(ROOT))
    from benchmark.common import export_commit
    from unitprobe.batch import OFF_CLIP, ON_POLICY
    mod = importlib.import_module(f"benchmark.bugs.{mod_name}")
    meta = mod.META
    if hasattr(mod, "resolve_root"):
        root, full = mod.resolve_root(side)
    else:
        root = export_commit(meta["repo"], meta[side], getattr(mod, "EXPORT_PATHS", ()))
        full = (root / ".exported").read_text().strip()
    sut = mod.make_sut(root, side)
    out = {"bug": meta["id"], "side": side, "commit": full, "multirow": sut.multirow,
           "points": {"on": run_tests(sut, ON_POLICY), "off": run_tests(sut, OFF_CLIP)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{meta['id']}_{side}.json").write_text(json.dumps(out, indent=1, default=str))
    summ = {p: {k: v["status"] for k, v in r.items()} for p, r in out["points"].items()}
    print(f"[{meta['id']} {side} {full[:10]}] {summ}", flush=True)


LIVE = [("slime", "gspo"), ("slime", "gspo-wideclip"), ("skyrl", "gspo/token_mean"),
        ("skyrl", "gspo/sequence_mean"), ("skyrl", "gspo-wideclip/token_mean")]


def live_child(i):
    """EXPLORATORY (added after the preregistered bug comparison above): the same five tests on
    current GSPO code of the frameworks whose adapters accept one episode as several rows, at
    the pinned commits in frameworks.lock. Purpose: show which test can see the ratio-unit
    behaviour (THEORY.md Prop. 3 predicts X3 passes on-policy and can fail off-policy)."""
    sys.path.insert(0, str(ROOT))
    from unitprobe.adapters import get as get_adapter
    from unitprobe.batch import OFF_CLIP, OFF_POLICY, ON_POLICY
    from unitprobe.difftest import SUT
    fw, mode_name = LIVE[i]
    A = get_adapter(fw)
    A.ensure_loaded()
    mode = A.modes[mode_name]
    sut = SUT(f"{fw}:{mode_name}", lambda b, l, rt, A=A, m=mode: A.loss(m, b, l, rt), None, (),
              multirow=bool(A.native_multirow), supports=A.supports)
    out = {"sut": sut.name, "commit": A.commit,
           "points": {"on": run_tests(sut, ON_POLICY), "off0.05": run_tests(sut, OFF_POLICY),
                      "off0.3": run_tests(sut, OFF_CLIP)}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"live_{fw}_{mode_name.replace('/', '_')}.json").write_text(json.dumps(out, indent=1, default=str))
    summ = {p: {k: v["status"] for k, v in r.items()} for p, r in out["points"].items()}
    print(f"[live {sut.name} {A.commit[:10]}] {summ}", flush=True)


def table():
    rows = []
    det = {"X-on": 0, "X-off": 0}
    fp = {"X-on": [], "X-off": []}
    for m in BUGS:
        mod = importlib.import_module(f"benchmark.bugs.{m}")
        bid = mod.META["id"]
        try:
            pre = json.loads((OUT / f"{bid}_pre.json").read_text())["points"]
            post = json.loads((OUT / f"{bid}_{FIXED_SIDE.get(m, 'post')}.json").read_text())["points"]
        except FileNotFoundError:
            rows.append(f"| {bid} | not run | not run |")
            continue
        cells = []
        for arm, pts in (("X-on", ("on",)), ("X-off", ("on", "off"))):
            hits, fps = [], []
            for t in ("X1", "X2", "X3", "X4", "X5"):
                f_pre = any(pre[p][t]["status"] == "fail" for p in pts)
                f_post = any(post[p][t]["status"] == "fail" for p in pts)
                if f_post:
                    fps.append(t)
                elif f_pre:
                    sc = all(pre[p][t].get("scale_only") for p in pts if pre[p][t]["status"] == "fail")
                    hits.append(t + (" (scale)" if sc else ""))
            if hits:
                det[arm] += 1
            fp[arm] += [f"{bid}:{t}" for t in fps]
            cells.append(("**caught** " + ", ".join(hits) if hits else "miss") + (f" · FP {','.join(fps)}" if fps else ""))
        rows.append(f"| {bid} | {cells[0]} | {cells[1]} |")
    hdr = ["| bug | X-on (5 tests, on-policy) | X-off (5 tests, on + one off-policy point) |", "|---|---|---|"]
    return "\n".join(hdr + rows) + f"\n\nDetected: X-on {det['X-on']}/12, X-off {det['X-off']}/12. " \
        f"False positives (fail on the post-fix side): X-on {fp['X-on'] or 'none'}; X-off {fp['X-off'] or 'none'}.\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--_child", nargs=2)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--_live_child", type=int)
    a = ap.parse_args()
    if a._live_child is not None:
        return live_child(a._live_child)
    if a.live:
        for i in range(len(LIVE)):
            subprocess.run([sys.executable, "-m", "benchmark.expert_tests", "--_live_child", str(i)], cwd=ROOT,
                           env=dict(os.environ, PYTHONPATH=str(ROOT)))
        return
    if a._child:
        return child(*a._child)
    if a.table:
        sys.path.insert(0, str(ROOT))
        t = table()
        print(t)
        (OUT / "TABLE.md").write_text(t)
        return
    for m in BUGS:
        for s in ("pre", "post") + (("later",) if m in FIXED_SIDE else ()):
            p = subprocess.run([sys.executable, "-m", "benchmark.expert_tests", "--_child", m, s], cwd=ROOT,
                               env=dict(os.environ, PYTHONPATH=str(ROOT)))
            if p.returncode:
                print(f"[{m} {s}] FAILED rc={p.returncode}", flush=True)


if __name__ == "__main__":
    main()
