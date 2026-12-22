"""Exercise analyze_e8 --recon-vs (the correction's end-to-end criteria) on synthetic runs.

  .venv/bin/python experiments/e8_online/test_recon_vs_synthetic.py      (exit 0 iff PASS)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_e8 as A  # noqa: E402
from test_analysis_e8_synthetic import make  # noqa: E402


def main():
    ok = True
    with tempfile.TemporaryDirectory() as td:
        ep, rc = Path(td) / "episode", Path(td) / "recon"
        make(ep, 5, 2000, 512, b_norm=0.25, noise=0.8, seed=1)
        make(rc, 3, 2000, 512, b_norm=0.25, noise=0.8, seed=2)
        sd = {"w": torch.randn(50, 20), "b": torch.randn(20)}
        for d, eps_, sha in ((ep, 0.0, ["a", "b", "c", "d", "e"]), (rc, 1e-7, ["a", "b", "x"])):
            log = [json.loads(l) for l in (d / "log.jsonl").read_text().splitlines()]
            for t, r in enumerate(log):
                r.update({"rollout_sha1": sha[t], "param_fingerprint": 1.0 + eps_ * t})
                if d == rc:
                    r.update({"recon_credit_rel_diff_max": 6e-7, "verl_episode_stat_max_abs_diff": 5e-11})
            (d / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
            torch.save({k: v + eps_ for k, v in sd.items()}, d / "state_it3.pt")
        r = A.recon_vs_episode(rc, ep)
        print(json.dumps(r, indent=1, default=str))
        ok &= r["iterations_compared"] == 3 and r["rollouts_identical"] == [True, True, False]
        ok &= 0 < r["state_it3_rel_l2_diff"] < 1e-5 and r["state_it3_bitwise_equal"] is False
        ok &= r["recon_credit_rel_diff_max"] == 6e-7
        # the CLI path the chain uses
        out = subprocess.run([sys.executable, str(HERE / "analyze_e8.py"), str(rc), "--recon-vs", str(ep)],
                             capture_output=True, text=True)
        print(out.stdout[-1200:], out.stderr[-1500:])
        ok &= out.returncode == 0 and "correction end to end" in out.stdout
        ok &= "recon_vs_episode" in json.loads((rc / "analysis.json").read_text())
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
