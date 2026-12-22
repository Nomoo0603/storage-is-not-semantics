"""slime #2247: dual-clip PPO epsilon (``--eps-clip-c``) not forwarded to the policy loss.

Fix commit 78156c53 (2026-08-12). Pre-fix = its parent. Changed statement:
``slime/backends/megatron_utils/loss.py`` ``policy_loss_function``:
``pg_loss, pg_clipfrac = compute_policy_loss(ppo_kl, advantages, args.eps_clip, args.eps_clip_high)``.
The fix adds ``eps_clip_c=args.eps_clip_c``.

Intended objective: dual-clip PPO (Ye et al. 2020) with c = ``--eps-clip-c`` whenever that
flag is set. This is the flag's documented purpose; ``compute_policy_loss`` implements it at
both commits. Config used: eps_clip = eps_clip_high = 0.2, eps_clip_c = 3.0.

SUT (hybrid):
- **Real code at the commit:** the extracted statement above (AST, unchanged), plus
  ``slime.utils.ppo_utils.compute_policy_loss``.
- **Glue:** reference GRPO advantages broadcast to tokens, and a global token-mean of the
  per-token ``pg_loss``.
"""

from __future__ import annotations

from argparse import Namespace

import torch

from benchmark.common import declare
from unitprobe.batch import DTYPE
from unitprobe.difftest import SUT
from unitprobe.loader import extract_block, import_framework
from unitprobe.spec import DEFAULT, _episodes, advantages as ref_adv

META = dict(
    id="slime-2247", repo="slime", fix="78156c53", pre="78156c53^", post="78156c53",
    url="https://github.com/THUDM/slime/pull/2247",
    what="--eps-clip-c (dual clip) silently ignored by the policy loss",
    objective_source="flag semantics; compute_policy_loss(eps_clip_c=...) @78156c53^ and @78156c53",
    class_known_at_design="no", test_added_by_fix="tests/test_policy_loss.py (+54 lines)",
)
HEAVY = ("megatron", "ray", "sglang", "straw", "transformer_engine", "apex", "flash_attn", "wandb",
         "tensorboard", "httpx", "deep_ep", "aiohttp", "uvicorn", "fastapi", "requests", "pybase64",
         "pylatexenc", "omegaconf", "transformers")
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", clip_low=0.2, clip_high=0.2,
            dual_clip=3.0, agg="token_mean")


def make_sut(root, side):
    ppo = import_framework(root, "slime.utils.ppo_utils", stubs=HEAVY, clear_prefix="slime")
    code, lo, hi = extract_block(root / "slime/backends/megatron_utils/loss.py", "policy_loss_function",
                                 "compute_policy_loss(", "compute_policy_loss(")
    args = Namespace(eps_clip=0.2, eps_clip_high=0.2, eps_clip_c=3.0, advantage_estimator="grpo")

    def loss(batch, lps, runtime):
        A = ref_adv(_episodes(batch, lps), dict(DEFAULT, **SPEC))
        adv = torch.cat([torch.full((r.T,), A[r.episode], dtype=DTYPE) for r in batch.rows])
        old = torch.cat([r.logp_old for r in batch.rows])
        lp = torch.cat(list(lps))
        mask = torch.cat([r.mask for r in batch.rows])
        ns = dict(args=args, ppo_kl=old - lp, log_probs=lp, advantages=adv, torch=torch,
                  compute_policy_loss=ppo.compute_policy_loss,
                  compute_cispo_loss=getattr(ppo, "compute_cispo_loss", None))
        exec(code, ns)
        return (ns["pg_loss"] * mask).sum() / mask.sum().clamp(min=1)

    return SUT(f"slime-2247@{side}", loss, SPEC, declare(SPEC, multirow=True, contiguous_groups=False),
               multirow=True)
