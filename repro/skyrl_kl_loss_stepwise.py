"""SkyRL step-wise training: the KL loss (use_kl_loss, on by default) is a mean over *rows*
(steps), so an episode's KL weight depends on how many steps it was cut into.

Real code (pinned SkyRL commit), nothing retyped:
  - worker.py PolicyWorkerBase._forward_backward_micro, the `if self.cfg.algorithm.use_kl_loss:`
    block, AST-extracted and exec'd as is
  - ppo_utils.compute_approx_kl, torch_utils.masked_mean, loss_normalization.MinibatchLossNormalization
    .from_batch on a real TrainingInputBatch
Stubs: the heavy optional imports listed in unitprobe/adapters/skyrl.py (HEAVY); `ray` emulated.

One optimizer step, two episodes, 4 response tokens each.  Episode A is one step [4 tokens];
episode B is two steps [1 token, 3 tokens].  Every token has the same log-ratio to the reference,
so each token's KL gradient is proportional to the weight the reduction gives it.
"""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unitprobe.adapters.skyrl import SkyRLAdapter  # noqa: E402
from unitprobe.loader import extract_block, git_head  # noqa: E402

ad = SkyRLAdapter()
ad.load()
worker = ad.root / "skyrl/backends/skyrl_train/workers/worker.py"
code, lo, hi = extract_block(worker, "PolicyWorkerBase._forward_backward_micro",
                             "if self.cfg.algorithm.use_kl_loss:",
                             "kl_loss_term = kl_loss * self.cfg.algorithm.kl_loss_coef")

rows = [("A", [1, 1, 1, 1]), ("B step 1", [1, 0, 0, 0]), ("B step 2", [1, 1, 1, 0])]
loss_mask = torch.tensor([m for _, m in rows], dtype=torch.float64)
data = ad.tb.TrainingInputBatch({
    "sequences": torch.zeros(3, 4, dtype=torch.int64),
    "attention_mask": loss_mask.to(torch.int64),
    "response_mask": loss_mask,
    "loss_mask": loss_mask,
})
norm = ad.ln.MinibatchLossNormalization.from_batch(data)

logp = torch.full((3, 4), -1.0, dtype=torch.float64, requires_grad=True)
ns = {
    "torch": torch, "compute_approx_kl": ad.pu.compute_approx_kl, "masked_mean": ad.tu.masked_mean,
    "self": NS(cfg=NS(algorithm=NS(use_kl_loss=True, kl_estimator_type="k3", kl_loss_coef=1.0))),
    "action_log_probs": logp, "base_action_log_probs": torch.full((3, 4), -1.2, dtype=torch.float64),
    "loss_mask": loss_mask, "loss_normalization": norm,
    "experience": NS(real_sample_mask=torch.ones(3, dtype=torch.bool)),
}
exec(code, ns)
ns["kl_loss_term"].backward()
g = (logp.grad * loss_mask)
unit = g[0, 0].item()  # weight of one token of episode A

print(f"SkyRL @ {git_head(ad.root)[:8]}  {worker.relative_to(ad.root)}:{lo}-{hi}")
print(f"num_sequences counted by MinibatchLossNormalization: {norm.num_sequences:g} (rows)")
print("KL-gradient weight per token, relative to a token of episode A:")
for i, (name, m) in enumerate(rows):
    print(f"  {name:9s} {[round(x / unit, 3) for x, k in zip(g[i].tolist(), m) if k]}")
tot = lambda r: sum((g[i] * loss_mask[i]).sum().item() for i in r) / unit
print(f"total KL weight: episode A {tot([0]):.3f}, episode B {tot([1, 2]):.3f}   (episode-weighted objective: equal)")
