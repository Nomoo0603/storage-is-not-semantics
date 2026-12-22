"""POST HOC analysis (written 2026-12-15, after slime-1372's shrunk counterexample turned out to
fail at the post-fix commit too). It does not change the frozen method.

Question: is each reported shrunk counterexample a counterexample of *the bug*? That is, does
the shrunk batch still fail at the pre-fix side and pass at the fixed side? The frozen
shrinker (difftest.shrink) only keeps "this oracle still fails". When the SUT has a second
defect, it can walk from the bug onto that defect.

For each bug the A3 shrink is replayed exactly: the same first-detection trial, seed 0 and
the same shrinker on the pre side. The stored description is checked to match, then the
shrunk batch is re-checked on the fixed side (``post``, or ``later`` where HELDOUT.md uses
one).

    python -m benchmark.shrink_validity <bug_module> [--fixed post|later] [--arm A3]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def _sut(mod, side):
    from benchmark.common import export_commit
    if hasattr(mod, "resolve_root"):
        root, _ = mod.resolve_root(side)
    else:
        root = export_commit(mod.META["repo"], mod.META[side], getattr(mod, "EXPORT_PATHS", ()))
    return mod.make_sut(root, side)


def main():
    from benchmark.common import RULES_VERSION
    from unitprobe.difftest import ARMS, check, describe, random_trial, shrink

    ap = argparse.ArgumentParser()
    ap.add_argument("bug")
    ap.add_argument("--fixed", default="post")
    ap.add_argument("--arm", default="A3")
    ap.add_argument("--differential", action="store_true",
                    help="also run a differential shrink: accept a candidate only if the oracle fails at "
                         "pre AND passes (or is scale) at the fixed side")
    ap.add_argument("--phase", choices=("both", "pre", "fixed"), default="both",
                    help="two-process mode for SUTs that cannot share a process (transformers-ga)")
    ap.add_argument("--state", default=None, help="pickle file passed between --phase pre and --phase fixed")
    a = ap.parse_args()
    mod = importlib.import_module(f"benchmark.bugs.{a.bug}")
    if a.phase != "both":
        return _two_phase(a, mod)
    bid = mod.META["id"]
    stored = json.load(open(HERE / "results" / f"{bid}_pre_v{RULES_VERSION}.json"))["arms"][a.arm]
    if not stored.get("first"):
        print(json.dumps({"bug": bid, "arm": a.arm, "note": "no detection"}))
        return
    t, oid = stored["first"]["trial"], stored["first"]["oracle"]
    pre, fixed = _sut(mod, "pre"), _sut(mod, a.fixed)
    b, point = random_trial(t, ARMS[a.arm], pre, 0)
    orig_fixed = check(oid, fixed, b, point)
    sb, sp, steps = shrink(oid, pre, b, point, "fail")
    d = describe(sb, sp)
    same = all(d[k] == stored["shrunk"][k] for k in ("row_lens", "masks", "rewards", "tokens"))
    pre_s, fixed_s = check(oid, pre, sb, sp), check(oid, fixed, sb, sp)
    out = {
        "bug": bid, "arm": a.arm, "trial": t, "oracle": oid, "fixed_side": a.fixed,
        "original_trial_on_fixed": orig_fixed["status"],
        "replay_matches_stored_shrunk": same, "shrunk_tokens": d["tokens"],
        "shrunk_pre": pre_s["status"], "shrunk_pre_err": pre_s.get("err"),
        "shrunk_fixed": fixed_s["status"], "shrunk_fixed_err": fixed_s.get("err"),
        "valid_counterexample": pre_s["status"] == "fail" and fixed_s["status"] in ("pass", "scale"),
    }
    if a.differential:
        from unitprobe.difftest import _candidates

        def ok(bb, pp):
            return check(oid, pre, bb, pp)["status"] == "fail" and \
                check(oid, fixed, bb, pp)["status"] in ("pass", "scale")

        db, dp_, steps2, improved = b, point, 0, ok(b, point)
        while improved and steps2 < 400:
            improved = False
            for nb, np_ in _candidates(db, dp_, pre):
                steps2 += 1
                if ok(nb, np_):
                    db, dp_, improved = nb, np_, True
                    break
        dd = describe(db, dp_)
        out["differential_shrunk"] = dict(dd, steps=steps2, pre_err=check(oid, pre, db, dp_).get("err"),
                                          fixed=check(oid, fixed, db, dp_)["status"])
    print(json.dumps(out))
    res = HERE / "results" / "shrink_validity.jsonl"
    with open(res, "a") as f:
        f.write(json.dumps(out) + "\n")


def _two_phase(a, mod):
    import pickle

    from benchmark.common import RULES_VERSION
    from unitprobe.difftest import ARMS, check, describe, random_trial, shrink
    bid = mod.META["id"]
    if a.phase == "pre":
        stored = json.load(open(HERE / "results" / f"{bid}_pre_v{RULES_VERSION}.json"))["arms"][a.arm]
        t, oid = stored["first"]["trial"], stored["first"]["oracle"]
        pre = _sut(mod, "pre")
        b, point = random_trial(t, ARMS[a.arm], pre, 0)
        sb, sp, steps = shrink(oid, pre, b, point, "fail")
        d = describe(sb, sp)
        st = dict(t=t, oid=oid, b=b, point=point, sb=sb, sp=sp, d=d,
                  same=all(d[k] == stored["shrunk"][k] for k in ("row_lens", "masks", "rewards", "tokens")),
                  pre=check(oid, pre, sb, sp))
        pickle.dump(st, open(a.state, "wb"))
        print(json.dumps({"phase": "pre", "same": st["same"], "pre": st["pre"]["status"]}))
        return
    st = pickle.load(open(a.state, "rb"))
    fixed = _sut(mod, a.fixed)
    fx, orig = check(st["oid"], fixed, st["sb"], st["sp"]), check(st["oid"], fixed, st["b"], st["point"])
    out = {"bug": bid, "arm": a.arm, "trial": st["t"], "oracle": st["oid"], "fixed_side": a.fixed,
           "original_trial_on_fixed": orig["status"], "replay_matches_stored_shrunk": st["same"],
           "shrunk_tokens": st["d"]["tokens"], "shrunk_pre": st["pre"]["status"],
           "shrunk_pre_err": st["pre"].get("err"), "shrunk_fixed": fx["status"],
           "shrunk_fixed_err": fx.get("err"),
           "valid_counterexample": st["pre"]["status"] == "fail" and fx["status"] in ("pass", "scale")}
    print(json.dumps(out))
    with open(HERE / "results" / "shrink_validity.jsonl", "a") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
