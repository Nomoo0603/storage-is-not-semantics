"""Run the frozen difftest arms on one benchmark bug at its pre- and post-fix commits.

    python -m benchmark.run <bug_module> [--trials 60] [--side pre|post|both]

Each side runs in its own subprocess (fresh module cache per commit). Raw JSON goes to
benchmark/results/<id>_<side>.json; one summary line per side is printed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _one(mod_name: str, side: str, trials: int):
    sys.path.insert(0, str(ROOT))
    from benchmark.common import export_commit
    from unitprobe.difftest import dump, run_sut, summary_line

    mod = importlib.import_module(f"benchmark.bugs.{mod_name}")
    meta = mod.META
    sha = meta["pre"] if side == "pre" else meta["post"]
    if hasattr(mod, "resolve_root"):
        root, full = mod.resolve_root(side)
    else:
        root = export_commit(meta["repo"], sha, getattr(mod, "EXPORT_PATHS", ()))
        full = (root / ".exported").read_text().strip()
    sut = mod.make_sut(root, side)
    from benchmark.common import RULES_VERSION, calibrate
    cal = None
    if RULES_VERSION >= 4:
        kept, cal = calibrate(sut)
        sut.applies = kept
    res = run_sut(sut, n_trials=trials)
    if cal is not None:
        res["calibration"] = cal
    res.update(bug=meta["id"], side=side, commit=full, meta=meta, applies=list(sut.applies),
               reference=sut.reference)
    from benchmark.common import RULES_VERSION
    res["rules_version"] = RULES_VERSION
    out = HERE / "results" / f"{meta['id']}_{side}_v{RULES_VERSION}.json"
    dump(res, out)
    print(f"[{side} {full[:10]}] " + summary_line(res), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bug")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--side", default="both")
    ap.add_argument("--_child", action="store_true")
    a = ap.parse_args()
    if a._child:
        _one(a.bug, a.side, a.trials)
        return
    sides = ("pre", "post") if a.side == "both" else (a.side,)
    for s in sides:
        cmd = [sys.executable, "-m", "benchmark.run", a.bug, "--trials", str(a.trials), "--side", s, "--_child"]
        p = subprocess.run(cmd, cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(ROOT)))
        if p.returncode:
            print(f"[{s}] FAILED rc={p.returncode}")


if __name__ == "__main__":
    main()
