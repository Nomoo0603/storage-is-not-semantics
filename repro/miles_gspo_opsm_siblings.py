"""miles: GSPO's sequence ratio and OPSM's sequence KL are computed per *sample*, and a
multi-turn agentic rollout can be stored as several sibling samples.

Loads the real functions from miles @ the pinned commit by AST extraction (no retyping):
  miles/backends/training_utils/loss/hub/math_utils.py: compute_gspo_kl, compute_opsm_mask
Stubs: none (both functions only need torch and an args object with `opsm_delta`).

One rollout, 6 response tokens from two turns.  Old policy log-probs 0; the current policy
moved only on turn 2 (log-prob -0.4 on its three tokens).  Same tokens, same numbers,
stored two ways: as one sample, or as two siblings sharing one rollout_id.
"""
import sys
from argparse import Namespace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unitprobe.loader import FW_DIR, extract_functions, git_head  # noqa: E402

MILES = FW_DIR / "miles"
SRC = MILES / "miles/backends/training_utils/loss/hub/math_utils.py"
ns = {"torch": torch, "Namespace": Namespace}
extract_functions(SRC, ["compute_gspo_kl", "compute_opsm_mask"], ns)
compute_gspo_kl, compute_opsm_mask = ns["compute_gspo_kl"], ns["compute_opsm_mask"]

old = torch.zeros(6)
new = torch.tensor([0.0, 0.0, 0.0, -0.4, -0.4, -0.4])
mask = torch.ones(6)
adv = torch.full((6,), -1.0)  # a failed rollout (negative advantage)
args = Namespace(opsm_delta=0.3)


def run(split):
    parts = lambda t: list(torch.split(t, split))
    kl = compute_gspo_kl(parts(new), parts(old), parts(new), parts(mask))
    keep, _ = compute_opsm_mask(args, parts(new), parts(old), parts(adv), parts(mask))
    return torch.exp(-kl), keep


print(f"miles @ {git_head(MILES)[:8]}  {SRC.relative_to(MILES)}")
for name, split in [("one sample   [6]  ", [6]), ("two siblings [3,3]", [3, 3])]:
    ratio, keep = run(split)
    print(f"{name}  GSPO ratio per token {[round(x, 4) for x in ratio.tolist()]}"
          f"   OPSM keep (delta=0.3, A<0) {keep.int().tolist()}")
