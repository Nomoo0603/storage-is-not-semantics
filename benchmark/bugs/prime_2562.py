"""prime-rl #2562: loss normalised by each DP rank's *local* loss-token count.

Fix commit 1d9ca9255 (2026-05-20). Pre-fix = its parent.
- Changed code: ``src/prime_rl/trainer/rl/train.py`` ``train``. ``loss_scale`` was the local
  loss-token count.
- The fix all-reduces it over dp_cp and undoes FSDP's per-rank average with
  ``param.grad.mul_(fsdp_gradient_divide_factor)``.

Intended objective (fix comment): "the final gradient is the true per-token mean over the
global batch", i.e. the default DPPO-Binary + Kimi KL loss, token-mean over the global batch.
- Defaults at the commit: dppo_mask_high = dppo_mask_low = 0.2, adv_tau = 1, kl_tau = 1e-3
  (packages/prime-rl-configs/.../trainer.py:404-413).
- **Reference added post hoc** (spec.py ``dppo_binary``, ``logratio_sq``), after reading this
  fix.

SUT (real code at the commit):
- ``trainer/rl/loss.py``: ``LossInputs``, ``LossOutputs``, ``_safe_mean``,
  ``compute_importance_ratio_and_mismatch_kl``, ``default_loss_fn`` and ``compute_loss``.
- The ``train.py`` loss_scale statements, from ``loss_scale = sum(`` to ``loss_scale = max(``.
- The post-backward grad-multiply block, where it exists at the commit.

Emulated:
- The ``{"rl": default_loss_fn}`` dispatch (setup_loss_fns' else-branch).
- ``dist.all_reduce(SUM)``, done as a two-pass sum over the emulated ranks.
- FSDP's average over dp ranks.
- Advantages from the reference (dr_grpo: reward minus group mean), which this fix does not
  touch.
"""
from __future__ import annotations

import dataclasses
import typing
from types import SimpleNamespace as NS

import torch

from benchmark.common import declare, ref_adv_rows
from unitprobe.adapters.base import chunks, contiguous_shards
from unitprobe.adapters.prime_rl import _TorchCPU
from unitprobe.difftest import SUT
from unitprobe.loader import extract_block, extract_functions, extract_statements

META = dict(
    id="prime-2562", repo="prime-rl", fix="1d9ca9255", pre="1d9ca9255^", post="1d9ca9255",
    url="https://github.com/PrimeIntellect-ai/prime-rl/pull/2562",
    what="per-rank loss-token denominator under data parallelism",
    objective_source="fix comment train.py @1d9ca9255; DefaultLossConfig defaults",
    class_known_at_design="yes (micro-batch/DP denominator class, R12-R14)",
    test_added_by_fix="none in the fix commit", reference="post hoc",
)
SPEC = dict(adv="dr_grpo", pg="dppo_binary", dppo_high=0.2, dppo_low=0.2, adv_tau=1.0, agg="token_mean",
            kl="logratio_sq", kl_coef=1e-3, kl_agg="token_mean")


def make_sut(root, side):
    from beartype import beartype as typechecker
    from jaxtyping import Bool, Float, Int, jaxtyped
    src = root / "src/prime_rl"
    tns = {"torch": torch, "Tensor": torch.Tensor, "dataclass": dataclasses.dataclass, "field": dataclasses.field,
           "Any": typing.Any, "Callable": typing.Callable, "typechecker": typechecker, "jaxtyped": jaxtyped,
           "Bool": Bool, "Float": Float, "Int": Int, "DefaultLossConfig": typing.Any, "LossConfig": typing.Any}
    extract_functions(src / "trainer/rl/loss.py", ["LossInputs", "LossOutputs", "LossFn", "_safe_mean",
                      "compute_importance_ratio_and_mismatch_kl", "default_loss_fn", "compute_loss"], tns)
    scale_code, *_ = extract_block(src / "trainer/rl/train.py", "train", "loss_scale = sum(", "loss_scale = max(")
    try:
        mul_code, *_ = extract_block(src / "trainer/rl/train.py", "train", "fsdp_gradient_divide_factor",
                                     "fsdp_gradient_divide_factor")
    except LookupError:
        mul_code = None
    cfg = NS(dppo_mask_high=0.2, dppo_mask_low=0.2, adv_tau=1.0, kl_tau=1e-3)
    loss_fns = {"rl": lambda inp: tns["default_loss_fn"](inp, cfg)}

    def loss(batch, lps, runtime):
        adv = ref_adv_rows(batch, lps, SPEC)
        dp = runtime.get("dp_size", 1)
        shards = [[chunks(sh, runtime.get("micro_batch_size"))] for sh in contiguous_shards(len(batch.rows), dp)]
        mbs_per_rank = [[{"loss_mask": torch.cat([batch.rows[i].mask.bool() for i in mb])} for mb in sh[0]]
                        for sh in shards]
        local = [sum(float(m["loss_mask"].sum()) for m in r) for r in mbs_per_rank]
        pd = NS(get_mesh=lambda name: NS(get_group=lambda: None), fsdp_gradient_divide_factor=dp)

        def all_reduce(t, op=None, group=None):
            t.fill_(int(sum(local)))
        total = 0.0
        for rank, sh in enumerate(shards):
            ns = {"micro_batches": mbs_per_rank[rank], "torch": _TorchCPU(), "dist": NS(all_reduce=all_reduce,
                  ReduceOp=NS(SUM="sum")), "parallel_dims": pd, "max": max, "sum": sum}
            exec(scale_code, ns)
            for mb in sh[0]:
                if not mb:
                    continue
                l, _ = tns["compute_loss"](
                    trainer_logprobs=[lps[i] for i in mb], inference_logprobs=[batch.rows[i].logp_old for i in mb],
                    teacher_logprobs=None, advantages=[adv[i] for i in mb],
                    loss_mask=[batch.rows[i].mask.bool() for i in mb], loss_fns=loss_fns,
                    loss_scale=ns["loss_scale"], training_mode="rl")
                total = total + l / dp  # FSDP reduce-scatter averages gradients over ranks
        mult = 1.0
        if mul_code is not None:
            p = NS(grad=torch.tensor(1.0, dtype=torch.float64))
            exec(mul_code, {"model": NS(parameters=lambda: [p]), "param": p, "parallel_dims": pd})
            mult = float(p.grad)
        return total * mult

    return SUT(f"prime-2562@{side}", loss, SPEC, declare(SPEC, multirow=True, contiguous_groups=False),
               multirow=True)
