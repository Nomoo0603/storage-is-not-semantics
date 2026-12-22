"""Synthetic check of analyze_e7.py: known b, mu, covariances -> estimates and interval coverage.

  .venv/bin/python experiments/e7_batch_scaling/test_analysis_synthetic.py
Writes nothing outside a temporary directory. Exit code 0 iff every check passes.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_e7 as A  # noqa: E402
import e7  # noqa: E402


def make_run(d, N, k, b_scale, seed, low_rank=20, noise_seed=None):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=d)
    mu /= np.linalg.norm(mu)
    bs = {}
    for j, u in enumerate(A.UNITS):
        v = rng.normal(size=d)
        bs[u] = b_scale[j] * v / np.linalg.norm(v)
    basis = rng.normal(size=(low_rank, d)) / math.sqrt(d)
    sk = e7.Sketch(d, k, seed=seed + 1)
    if noise_seed is not None:  # same mu, b, basis; independent groups (an independent pool)
        rng = np.random.default_rng(noise_seed)
    recs, sks = [], []
    S = {n: torch.zeros(d) for n in A.NAMES}
    for g in range(N):
        # heavy-ish tails: low-rank common noise with t-distributed weights + isotropic noise
        common = (rng.standard_t(5, size=low_rank) @ basis) * 0.3
        vecs = [mu + common + rng.normal(size=d) * 0.02]
        for u in A.UNITS:
            vecs.append(bs[u] + 0.5 * common + rng.normal(size=d) * 0.02)
        vt = [torch.tensor(v, dtype=torch.float32) for v in vecs]
        gram = [[float(torch.dot(a.double(), b.double())) for b in vt] for a in vt]
        for n, v in zip(A.NAMES, vt):
            S[n] += v
        sks.append(torch.stack([sk(v) for v in vt]).numpy())
        recs.append({"i": g, "A": [1.0, -1.0], "n_tok": 10, "gram": gram, "recon_credit_bitwise_equal": True,
                     "zeroed": {u: {"all": 0.1, "A_nonzero": 0.1} for u in ["episode"] + A.UNITS}})
    S["n"] = N
    return mu, bs, recs, np.stack(sks).astype(np.float32), S


def write(dirp, recs, sks, S, k, d):
    dirp.mkdir(parents=True, exist_ok=True)
    (dirp / "groups.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    sks.tofile(dirp / "sketch.f32")
    torch.save(S, dirp / "sums.pt")
    (dirp / "run.json").write_text(json.dumps({"pool": "synthetic", "mode": "full", "theta": None, "K": k,
                                               "vec_names": A.NAMES, "units": A.UNITS, "n_params": d}))


def main():
    d, N, k = 20000, 160, 4096
    b_scale = [0.3, 0.25, 0.0, 0.1, 1.0]  # turn, perm, random (b = 0), fixed16, token
    ok = True
    covered = {u: 0 for u in A.UNITS}
    detect_ok = True
    reps = 6
    with tempfile.TemporaryDirectory() as td:
        for rep in range(reps):
            mu, bs, recs, sks, S = make_run(d, N, k, b_scale, seed=100 + rep)
            p = Path(td) / f"r{rep}"
            write(p, recs, sks, S, k, d)
            res = A.analyze(p)
            # truth: tr Sigma_G estimated from a large independent draw
            for u in A.UNITS:
                true_b2 = float(bs[u] @ bs[u])
                est, se = res["U"][1 + A.UNITS.index(u)][1 + A.UNITS.index(u)], res["se"][f"{u}.theta"] * res["trS"][0]
                if abs(est - true_b2) <= 1.96 * se:
                    covered[u] += 1
            det = {u: res["units"][u]["systematic_part_detected"] for u in A.UNITS}
            detect_ok &= det["turn"] and det["token"] and det["perm"]
            if rep == 0:
                # the compact statistics (stats.npz) reproduce the analysis without the sketch file
                np.savez_compressed(p / "stats.npz", **res["_compact"])
                (p / "sketch.f32").unlink()
                res2 = A.analyze(p)
                close = lambda a, b: a == b or (a != a and b != b) or abs(a - b) <= 1e-9 * (1 + abs(a))
                bad = [k for k in res["estimates"]
                       if not (close(res["estimates"][k], res2["estimates"][k]) and close(res["se"][k], res2["se"][k]))]
                bad += [k for k in ("direct_turn", "sign_flip_null", "sketch_check") if json.dumps(res[k], default=float) != json.dumps(res2[k], default=float)]
                same = not bad
                if bad:
                    print("compact mismatch:", bad[:5])
                print("compact stats reproduce estimates and SEs:", same)
                ok &= same
                print(A.report(res))
                sf = res["sign_flip_null"]["frac_abs_z_gt_1.96"]
                print("sign-flip null rate:", sf)
                ok &= 0.0 <= sf <= 0.12
                print("sketch check:", {kk: round(v["S_rel_err"], 4) for kk, v in res["sketch_check"].items()})
                ok &= all(abs(v["S_rel_err"]) < 0.05 for v in res["sketch_check"].values())
        # independent pools of one distribution: cross-pool prediction and pooled analysis
        _, bsA, rA, kA, SA = make_run(d, N, k, b_scale, seed=500, noise_seed=501)
        _, _, rB, kB, SB = make_run(d, N, k, b_scale, seed=500, noise_seed=502)
        pa, pb = Path(td) / "A", Path(td) / "B"
        write(pa, rA, kA, SA, k, d)
        write(pb, rB, kB, SB, k, d)
        cp = A.analyze(pb, predict_from=pa)["cross_pool_prediction"]
        print("cross-pool prediction checks:", cp["checks"], "failures:", cp["failures"])
        ok &= cp["failures"] <= 1
        pooled = A.analyze([pa, pb])
        tb = float(bsA["turn"] @ bsA["turn"])
        est = pooled["U"][1][1]
        se = pooled["se"]["turn.theta"] * pooled["trS"][0]
        print(f"pooled N={pooled['N_groups']}: U_turn {est:.4f} vs true {tb:.4f} (se {se:.4f})")
        ok &= pooled["N_groups"] == 2 * N and abs(est - tb) <= 2.5 * se
        # the CLI's pooled directory reruns from its own compact files (stats.npz, groups, run.json)
        import subprocess
        cli = [sys.executable, str(HERE / "analyze_e7.py")]
        r1 = subprocess.run(cli + [f"{pa}+{pb}"], capture_output=True, text=True)
        od = Path(td) / "pooled_A+B"
        a1 = json.loads((od / "analysis.json").read_text())
        r2 = subprocess.run(cli + [str(od)], capture_output=True, text=True)
        a2 = json.loads((od / "analysis.json").read_text())
        same_pooled = (r1.returncode == 0 and r2.returncode == 0 and a1["N_groups"] == a2["N_groups"] == 2 * N
                       and json.dumps(a1["units"], default=float) == json.dumps(a2["units"], default=float)
                       and json.dumps(a1["direct_turn"], default=float) == json.dumps(a2["direct_turn"], default=float))
        print("pooled directory reruns compactly with identical results:", same_pooled, r1.stderr[-300:], r2.stderr[-300:])
        ok &= same_pooled
    print("coverage of |b|^2 by 95% jackknife intervals over", reps, "replicates:", covered)
    ok &= all(c >= reps - 2 for c in covered.values())
    ok &= detect_ok
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
