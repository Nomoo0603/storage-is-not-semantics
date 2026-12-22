"""Synthetic check of analyze_e8.py: known b and noise -> U_Delta, U_xi, T*, T_cross, and the compact path.

  .venv/bin/python experiments/e8_online/test_analysis_e8_synthetic.py      (exit 0 iff PASS)
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "e7_batch_scaling"))
import analyze_e8 as A  # noqa: E402
import e7  # noqa: E402


def make(dirp, T, d, k, b_norm, noise, seed):
    rng = np.random.default_rng(seed)
    b = rng.normal(size=d)
    b *= b_norm / np.linalg.norm(b)
    sk = e7.Sketch(d, k, seed=seed + 1)
    S = {"delta": torch.zeros(d), "xi": torch.zeros(d)}
    log, rows = [], []
    for t in range(T):
        delta = torch.tensor(b + rng.normal(size=d) * noise / np.sqrt(d), dtype=torch.float32)
        xi = torch.tensor(rng.normal(size=d) * 1.0 / np.sqrt(d), dtype=torch.float32)  # E|xi|^2 = 1
        g = torch.tensor(rng.normal(size=d), dtype=torch.float32)
        S["delta"] += delta
        S["xi"] += xi
        log.append({"iter": t, "arm": "episode", "reward_mean": 0.2, "clip_episode": 0.2, "clip_turn": 0.25,
                    "delta_norm": float(delta.double().norm()), "xi_norm": float(xi.double().norm()),
                    "acc_delta_norm": float(S["delta"].double().norm()), "acc_xi_norm": float(S["xi"].double().norm())})
        rows.append(torch.stack([sk(delta), sk(xi), sk(g)]).numpy())
    dirp.mkdir(parents=True)
    (dirp / "log.jsonl").write_text("\n".join(json.dumps(r) for r in log) + "\n")
    np.stack(rows).astype(np.float32).tofile(dirp / "sketch.f32")
    torch.save(S, dirp / "sums.pt")
    return b_norm ** 2


def main():
    ok = True
    T, d, k = 40, 20000, 4096
    cover = cover_x = 0
    noise = 0.8
    with tempfile.TemporaryDirectory() as td:
        for rep in range(6):
            p = Path(td) / f"r{rep}"
            b2 = make(p, T, d, k, b_norm=0.25, noise=noise, seed=10 + rep)
            res = A.analyze(p)
            cover += abs(res["U_delta"] - b2) <= 1.96 * res["U_delta_se"]
            tx_true = 1 + (1.0 - b2 - noise ** 2) / b2  # V = 1, m = |b|^2 + noise^2
            cover_x += res["T_cross_ci"][0] <= tx_true <= res["T_cross_ci"][1]
            ok &= res["xi_control_ok"] is not None
            if rep == 0:
                print(A.report(res))
                print(f"true |b|^2 {b2:.4f}; true T* = 1/|b|^2 = {1 / b2:.1f}; true T_cross = {tx_true:.2f}")
                (p / "sketch.f32").unlink()
                res2 = A.analyze(p)
                same = (abs(res2["U_delta"] - res["U_delta"]) < 1e-12 and abs(res2["U_delta_se"] - res["U_delta_se"]) < 1e-12
                        and abs(res2["T_cross_steps"] - res["T_cross_steps"]) < 1e-9)
                print("compact stats reproduce:", same)
                ok &= same
        print("coverage of |b|^2:", cover, "/ 6; coverage of T_cross:", cover_x, "/ 6")
        ok &= cover >= 4 and cover_x >= 4
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
