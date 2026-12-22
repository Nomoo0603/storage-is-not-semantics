"""Negative controls for K-C (BET.md): current framework code that session 1 found clean.

    python -m benchmark.controls            # rules version from UNITPROBE_RULES (default 3)

Each control is one session-1 adapter mode at its pinned commit (frameworks.lock), wrapped as
a SUT. No reference oracle is used, because I cannot vouch for every detail of these
objectives (eps, std convention). So A0/A1 have no oracle, and the controls test only what
K-C needs: whether the *relations* raise flags on code believed correct.

Each control declares a **structural** spec: estimator, aggregation, KL yes/no. That spec
feeds ``declare`` (v1-v3) and ``calibrate`` (v4). Declarations that are not mechanical are
written next to each control, with their source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from benchmark.common import RULES_VERSION, calibrate, declare  # noqa: E402
from unitprobe.difftest import SUT, dump, run_arm  # noqa: E402

CONTROLS = [
    # (adapter module, class, mode, structural spec, contiguous_groups, removed-by-documentation)
    ("skyrl", "SkyRLAdapter", "grpo/token_mean",
     dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", agg="token_mean"), False, {}),
    ("skyrl", "SkyRLAdapter", "rloo/token_mean",
     dict(adv="rloo", pg="ppo_clip", agg="token_mean"), False, {}),
    ("prime_rl", "PrimeRLAdapter", "grpo/ipo/token (default)",
     # no std (session-1 R09 `sss`); IPO loss is not in spec.py, so ppo_clip is a structural
     # proxy used only to calibrate which relations hold.
     dict(adv="dr_grpo", pg="ppo_clip", agg="token_mean"), False,
     {"R10": "documented: groups whose rewards are all >= 1 are dropped as solved "
             "(prime-rl docs/algorithms.md:378), so a reward shift is not an invariance",
      # POST HOC (false positive #4, benchmark/LOG.md entry 12): the same threshold makes
      # reward scaling cross the solved-all boundary; I removed R10 for it and missed R11.
      "R11": "documented, same threshold (docs/algorithms.md:378): reward x4 can make a "
             "group solved-all, which drops it"}),
    ("nemo_rl", "NemoRLAdapter", "grpo-nokl/no-loo",
     dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", agg="token_mean"), False, {}),
    ("nemo_rl", "NemoRLAdapter", "dr-grpo (no std)",
     dict(adv="dr_grpo", pg="ppo_clip", agg="token_mean"), False, {}),
]


def main():
    """Each control runs in its own subprocess: the adapters stub ``ray`` etc. differently."""
    import os
    import subprocess
    if len(sys.argv) > 1:
        return one(int(sys.argv[1]))
    for i in range(len(CONTROLS)):
        subprocess.run([sys.executable, "-m", "benchmark.controls", str(i)], cwd=HERE.parent,
                       env=dict(os.environ, PYTHONPATH=str(HERE.parent)))


def one(i):
    import importlib
    out = []
    for modname, cls, mode_name, spec, contig, removed in CONTROLS[i:i + 1]:
        A = getattr(importlib.import_module(f"unitprobe.adapters.{modname}"), cls)()
        A.ensure_loaded()
        mode = A.modes[mode_name]
        multirow = bool(A.native_multirow)
        applies = tuple(o for o in declare(spec, multirow=multirow, contiguous_groups=contig) if o not in removed)
        sut = SUT(f"control:{A.name}:{mode_name}", lambda b, l, rt, A=A, m=mode: A.loss(m, b, l, rt), None,
                  applies, multirow=multirow, supports=A.supports)
        cal = None
        if RULES_VERSION >= 4:
            sut.applies, cal = calibrate(sut, spec=spec)
        res = {"sut": sut.name, "commit": A.commit, "spec": spec, "removed_by_documentation": removed,
               "applies": list(sut.applies), "rules_version": RULES_VERSION, "calibration": cal,
               "arms": {a: run_arm(sut, a) for a in ("A2", "A3", "A3on")}}
        slug = f"{A.name}-{mode_name}".replace("/", "_").replace(" ", "").replace("(", "").replace(")", "")
        dump(res, HERE / "results" / f"control-{slug}_v{RULES_VERSION}.json")
        line = "  ".join(f"{a}:{x['detections']}/{x['trials']}" + (f"({x['first']['oracle']},σ{x['first']['sigma']})" if x.get("first") else "")
                         for a, x in res["arms"].items())
        print(f"[{A.commit[:10]}] {sut.name:45s} {line}", flush=True)
        out.append(res)


if __name__ == "__main__":
    main()
