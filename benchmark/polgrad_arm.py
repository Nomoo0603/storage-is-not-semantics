"""polgrad 0.2.1 itself (PyPI, Apache-2.0) on the historical bugs inside its stated scope.

    uv pip install --python .venv/bin/python --no-deps polgrad==0.2.1
    .venv/bin/python -m benchmark.polgrad_arm

polgrad's conformance API, ``polgrad.testing.assert_conforms(fn, reference)``, certifies a
loss callable ``fn(logprobs, old_logprobs, advantages[B], response_mask) -> scalar`` against
a reference config: loss value and d loss / d logprobs on seeded random batches (rtol 1e-9),
one call, one row per sequence. By its own docstring it certifies nothing about advantage
estimation, KL-in-reward shaping, data handling, batching, micro-batching or data
parallelism, and it strips as-loss KL terms. Scope of each of the 12 bugs, from each bug
module's docstring:

  in scope:   openrlhf-gspo (GSPO aggregation inside PolicyLoss), verl-5417 (agg_loss
              seq-mean-token-sum-norm at dp_size = 1)
  out of scope (reason): slime-2457 (advantage normalisation over segments), transformers-ga
              (gradient accumulation), slime-2247 (dual-clip c: polgrad's ClipConfig has no
              dual clip), skyrl-1353 (KL-as-loss gradient: stripped by assert_conforms),
              skyrl-1507 (advantage broadcast across steps), prime-2562 (DP normalisation),
              verl-5366 (DP scaling), slime-1372 (REINFORCE++ returns: advantage estimation),
              openrlhf-df78645 and skyrl-1296 (micro-batch aggregation)

The wrappers call the real function extracted at each commit, exactly as the bug modules do.
Advantages come from polgrad's batch (that is its interface), so no glue is involved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "results" / "polgrad"


def openrlhf_gspo(side):
    from benchmark.bugs.openrlhf_gspo import META
    from benchmark.common import export_commit
    from unitprobe.loader import extract_functions
    root = export_commit(META["repo"], META[side])
    ns = {"torch": torch, "nn": torch.nn, "Optional": Optional, "Tuple": __import__("typing").Tuple}
    extract_functions(root / "openrlhf/models/utils.py", ["masked_mean"], ns)
    extract_functions(root / "openrlhf/models/loss.py", ["PolicyLoss"], ns)
    # GSPO paper clip constants, as polgrad's "gspo" registry entry uses
    fn = ns["PolicyLoss"](clip_eps_low=3e-4, clip_eps_high=4e-4, dual_clip=None, policy_loss_type="gspo")

    def loss(logprobs, old_logprobs, advantages, response_mask, **_):
        m = response_mask.to(logprobs.dtype)
        out = fn(logprobs, old_logprobs, advantages[:, None] * m, action_mask=m)
        return out[0]

    return loss, "gspo", (root / ".exported").read_text().strip()


def verl_5417(side):
    from benchmark.bugs.verl_5417 import CLIP, EXPORT_PATHS, META
    from benchmark.common import export_commit
    from unitprobe.loader import extract_functions
    root = export_commit(META["repo"], META[side], EXPORT_PATHS)
    tf = extract_functions(root / "verl/utils/torch_functional.py", ["masked_sum"], {"torch": torch})
    ns = {"torch": torch, "Optional": Optional, "verl_F": SimpleNamespace(masked_sum=tf["masked_sum"])}
    extract_functions(root / "verl/trainer/ppo/core_algos.py", ["agg_loss"], ns)
    agg_loss = ns["agg_loss"]
    C = 16

    def loss(logprobs, old_logprobs, advantages, response_mask, **_):
        m = response_mask.to(logprobs.dtype)
        ratio = (logprobs - old_logprobs).exp()
        a = advantages[:, None]
        l = torch.maximum(-a * ratio, -a * ratio.clamp(1 - CLIP, 1 + CLIP))
        return agg_loss(loss_mat=l, loss_mask=m, loss_agg_mode="seq-mean-token-sum-norm", dp_size=1,
                        batch_num_tokens=int(m.sum()), global_batch_size=int(m.shape[0]), loss_scale_factor=C)

    from dataclasses import replace
    from polgrad import registry
    ref = replace(registry.get("dr_grpo").loss, norm_len=C)
    return loss, ref, (root / ".exported").read_text().strip()


def main():
    import polgrad
    from polgrad.testing import assert_conforms
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"polgrad": getattr(polgrad, "__version__", "?")}
    for name, make in (("openrlhf-gspo", openrlhf_gspo), ("verl-5417", verl_5417)):
        for side in ("pre", "post"):
            fn, ref, commit = make(side)
            try:
                rep = assert_conforms(fn, ref)
                r = {"status": "conforms", "report": str(rep)[:600]}
            except AssertionError as e:
                r = {"status": "deviates", "report": str(e)[:1500]}
            except Exception as e:  # noqa: BLE001
                r = {"status": "error", "report": f"{type(e).__name__}: {str(e)[:600]}"}
            r["commit"] = commit
            res[f"{name}:{side}"] = r
            print(f"[{name} {side} {commit[:10]}] {r['status']}", flush=True)
    (OUT / "polgrad_arm.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
