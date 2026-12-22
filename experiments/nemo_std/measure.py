"""How wrong is NeMo RL's GRPO std in float32, as a function of a group's spread / mean?

    python experiments/nemo_std/measure.py  > experiments/nemo_std/raw.txt

Real code: ``nemo_rl/algorithms/utils.py::calculate_baseline_and_std_per_prompt`` at the
pinned commit (frameworks.lock), source unchanged, called with float32 rewards as the
trainer builds them (``torch.tensor(list_of_python_floats)``, experience/rollouts.py).
Truth: float64 two-pass sample std (correction=1) of the *same float32 reward values*, so
only the formula's arithmetic is measured, not the reward rounding.
Draws: per (mean m, spread s, group size G), 2000 groups with rewards m + s * N(0, 1), seed 0.
Reported: median and 99th-percentile relative std error; fraction where std came out 0
(negative variance -> sqrt -> NaN -> nan_to_num(0)), which the advantage code then leaves
unnormalised (normalize_mask = std > 0).
"""
import subprocess
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unitprobe.loader import FW_DIR, extract_functions  # noqa: E402

root = FW_DIR / "nemo-rl"
sha = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
ns = extract_functions(root / "nemo_rl/algorithms/utils.py", ["calculate_baseline_and_std_per_prompt"],
                       {"torch": torch, "Optional": __import__("typing").Optional})
f = ns["calculate_baseline_and_std_per_prompt"]
print(f"nemo-rl {sha}  nemo_rl/algorithms/utils.py::calculate_baseline_and_std_per_prompt  torch {torch.__version__}")
g = torch.Generator().manual_seed(0)
N = 2000
print(f"{'G':>3} {'loo':>4} {'mean':>7} {'spread':>8} {'s/|m|':>8} {'med rel err':>12} {'p99 rel err':>12} {'std==0':>7}")
for G in (8, 16):
    for loo in (False, True):
        for m in (0.5, 3.0, 10.0):
            for s in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
                r64 = m + s * torch.randn(N, G, generator=g, dtype=torch.float64)
                r32 = r64.to(torch.float32)
                prompts = torch.arange(N).repeat_interleave(G).reshape(-1, 1)
                rewards = r32.reshape(-1)
                _, std, triv = f(prompts, rewards, torch.ones_like(rewards), leave_one_out_baseline=loo)
                std = std.reshape(N, G).to(torch.float64)
                x = r32.to(torch.float64)
                if loo:  # truth: leave-one-out sample std per row
                    tru = torch.stack([torch.cat([x[:, :j], x[:, j + 1:]], 1).std(1, correction=1) for j in range(G)], 1)
                else:
                    tru = x.std(1, correction=1, keepdim=True).expand(N, G)
                rel = ((std - tru).abs() / tru).reshape(-1)
                zero = (std == 0).double().mean().item()
                print(f"{G:>3} {str(loo):>4} {m:>7.2f} {s:>8.0e} {s / m:>8.1e} {rel.median().item():>12.2e} "
                      f"{rel.quantile(0.99).item():>12.2e} {zero:>7.3f}")
