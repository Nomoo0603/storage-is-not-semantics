"""EXPLORATORY (not preregistered; written after the E8 results were read).

The turn arm ran 16 iterations and the episode arm 32, so their U_Delta cover different
horizons. This recomputes the preregistered estimator (analyze_e8.u_and_jack, unchanged) on the
first T iterations of an arm. |sum_{t<T} Delta_t|^2 is exact: the run logs the fp64 norm of the
running sum at every iteration (acc_delta_norm). The jackknife uses the sketched Gram as in the
primary analysis.

    .venv/bin/python experiments/e8_online/exploratory_prefix.py experiments/e8_online/runs/episode 16
    .venv/bin/python experiments/e8_online/exploratory_prefix.py --write   # the committed runs/exploratory_prefix.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from analyze_e8 import u_and_jack  # noqa: E402


def prefix(run_dir, T):
    # stats.npz (written by analyze_e8.load) holds the same sketched Gram and exact |sum|^2;
    # read it rather than the 1 GB sums.pt
    run_dir = Path(run_dir)
    log = [json.loads(l) for l in (run_dir / "log.jsonl").read_text().splitlines()]
    z = np.load(run_dir / "stats.npz")
    gram, S2 = z["gram"], {"delta": float(z["S2_delta"]), "xi": float(z["S2_xi"])}
    assert T <= len(log), (T, len(log))
    # check: the logged running-sum norm at the last iteration equals the exact |sum|^2 from sums.pt
    full = (log[-1]["acc_delta_norm"] ** 2, S2["delta"])
    assert abs(full[0] - full[1]) <= 1e-9 * full[1], full
    lg = log[:T]
    nD = np.array([r["delta_norm"] ** 2 for r in lg])
    nX = np.array([r["xi_norm"] ** 2 for r in lg])
    UD, seD, _ = u_and_jack(nD, lg[-1]["acc_delta_norm"] ** 2, gram[:T, :T, 0])
    UX, seX, _ = u_and_jack(nX, lg[-1]["acc_xi_norm"] ** 2, gram[:T, :T, 1])
    V = float(nX.mean())
    return {"run": str(run_dir), "first_T": T, "U_delta": UD, "U_delta_se": seD, "z_delta": UD / seD,
            "U_xi": UX, "U_xi_se": seX, "V_noise_per_step": V, "mean_delta2_per_step": float(nD.mean()),
            "T_star_steps": V / UD if UD > 0 else float("inf"),
            "check_full_sum_logged_vs_exact": list(full)}


CASES = [("experiments/e8_online/runs/episode", 16), ("experiments/e8_online/runs/episode", 32),
         ("experiments/e8_online/runs/turn", 16)]
NOTE = ("EXPLORATORY, not preregistered; computed after the E8 results were read. "
        "Regenerate: .venv/bin/python experiments/e8_online/exploratory_prefix.py --write")

if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:  # regenerate runs/exploratory_prefix.json (run from the repository root)
        out = Path(__file__).parent / "runs" / "exploratory_prefix.json"
        out.write_text(json.dumps({"_note": NOTE, "results": [prefix(r, T) for r, T in CASES]}, indent=1) + "\n")
        print(out.read_text())
    else:
        print(json.dumps(prefix(sys.argv[1], int(sys.argv[2])), indent=1))
