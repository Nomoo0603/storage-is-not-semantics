"""Baseline result, reproduced on slime's real code (pinned commit in frameworks.lock).

    .venv/bin/python repro.py

Claim: slime computes GSPO's sequence ratio and OPSM's sequence KL per *segment* (training
sample), while it normalises rewards and loss weights per *rollout*.  On-policy (old == new) the
gradient is identical either way, so on-policy gradient tests cannot see it; off-policy it is not.
Known issue class: SkyRL#1278, yeto#602.

Part 1: slime/utils/ppo_utils.py compute_gspo_kl and compute_opsm_mask (AST-extracted, no stubs):
         the same 6 tokens stored as one sample vs as two segments of one rollout.
Part 2: the harness cell slime / gspo / R15 (split each rollout into 2 rows) on the full
         rewards -> advantages -> loss -> reduction path, on-policy vs off-policy.
"""
import sys
from argparse import Namespace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from unitprobe.adapters import get  # noqa: E402
from unitprobe.batch import OFF_POLICY, ON_POLICY  # noqa: E402
from unitprobe.loader import extract_functions, git_head  # noqa: E402
from unitprobe.relations import REGISTRY  # noqa: E402
from unitprobe.runner import RTOL, run_cell  # noqa: E402

from unitprobe.loader import FW_DIR  # noqa: E402

SLIME = FW_DIR / "slime"
SRC = SLIME / "slime/utils/ppo_utils.py"

ns = {"torch": torch, "Namespace": Namespace}
extract_functions(SRC, ["compute_gspo_kl", "compute_opsm_mask"], ns)
old = torch.zeros(6)
new = torch.tensor([0.0, 0.0, 0.0, -0.4, -0.4, -0.4])  # policy moved on turn 2 only
mask, adv = torch.ones(6), torch.full((6,), -1.0)
print(f"slime @ {git_head(SLIME)[:8]}  {SRC.relative_to(SLIME)}")
print("Part 1: same tokens and log-probs; only the storage differs")
for name, split in [("one sample   [6]  ", [6]), ("two segments [3,3]", [3, 3])]:
    parts = lambda t: list(torch.split(t, split))
    ratio = torch.exp(-ns["compute_gspo_kl"](parts(new), parts(old), parts(new), parts(mask)))
    keep, _ = ns["compute_opsm_mask"](Namespace(opsm_delta=0.3), parts(new), parts(old), parts(adv), parts(mask))
    print(f"  {name}  GSPO ratio {[round(x, 4) for x in ratio.tolist()]}  OPSM keep (delta 0.3, A<0) "
          f"{keep.int().tolist()}")

print(f"Part 2: full slime loss path, relation R15 ({REGISTRY['R15'].name}); tolerance {RTOL:g} rel.")
ad = get("slime")
ad.ensure_loaded()
for point in (ON_POLICY, OFF_POLICY):
    c = run_cell(ad, ad.modes["gspo"], REGISTRY["R15"], point)
    print(f"  gspo  R15  {point.name:3s}  status={c.status:5s} max|c'-c|/max|c| = {c.err:.3g}")
