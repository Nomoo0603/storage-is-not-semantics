"""Measure slime's distributed_masked_whiten (real function, extracted at a pinned commit) on
float32 inputs of known spread. Truth = float64 two-pass whitening with the same Bessel
correction and epsilon. Companion to findings/007 (NeMo RL, the same one-pass formula).

    python experiments/slime_whiten/measure.py <slime_root> > experiments/slime_whiten/raw.txt
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unitprobe.loader import extract_functions  # noqa: E402


class _Dist:
    ProcessGroup = object

    @staticmethod
    def all_reduce(t, group=None, op=None):
        return None


root = Path(sys.argv[1])
ns = {"torch": torch, "dist": _Dist}
extract_functions(root / "slime/utils/distributed_utils.py", ["distributed_masked_whiten"], ns)
W = ns["distributed_masked_whiten"]


def truth(v64):
    n = v64.numel()
    mu = v64.mean()
    var = ((v64 - mu) ** 2).sum() / (n - 1)
    return (v64 - mu) / torch.sqrt(var + 1e-8)


print(f"# slime root: {root}")
print("# case            n      s/m     trials  nan_frac  median_rel_err  p99_rel_err  (rel err = max|w - truth| / max|truth|)")
g = torch.Generator().manual_seed(0)
for n in (64, 1024, 16384):
    for sm in (1e-1, 1e-2, 1e-3, 3e-4, 1e-4):
        errs, nans = [], 0
        for _ in range(200):
            m = 0.5 + torch.rand((), generator=g).item()
            v = (m + sm * m * torch.randn(n, generator=g, dtype=torch.float64)).to(torch.float32)
            w = W(v, torch.ones(n, dtype=torch.float32), process_group=None, shift_mean=True)
            t = truth(v.double())
            if not torch.isfinite(w).all():
                nans += 1
                continue
            errs.append(float((w.double() - t).abs().max() / t.abs().max()))
        e = torch.tensor(errs) if errs else torch.tensor([float("nan")])
        print(f"near-equal   {n:6d}  {sm:7.0e}  {200:6d}  {nans/200:8.3f}  {e.median():14.3e}  {e.quantile(0.99) if len(errs)>1 else e[0]:11.3e}")
for n in (64, 1000, 4096, 16384):
    for c in (0.1, 0.3, 0.7, 1.0, 0.25):
        v = torch.full((n,), c, dtype=torch.float32)
        w = W(v, torch.ones(n, dtype=torch.float32), process_group=None, shift_mean=True)
        print(f"constant     {n:6d}  c={c:<5}  nonfinite={int((~torch.isfinite(w)).sum())}/{n}  max|w|={float(w.abs().max()) if torch.isfinite(w).all() else float('nan'):.3e}")
