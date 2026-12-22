"""TRL adapter (huggingface/trl, GRPOTrainer).

Real code exercised (unchanged source from the pinned checkout, extracted by AST because the
trainer cannot be constructed without a model/tokenizer/vLLM):
  * ``GRPOTrainer._compute_loss`` (whole method): IS level token/sequence, clipping,
    CISPO, OPSM (``get_off_policy_mask``), KL, loss_type normalisers grpo/bnpo/dr_grpo/
    dapo/cispo, gradient-accumulation scaling.
  * advantages: the statements of ``GRPOTrainer._generate_and_score_completions`` from
    ``if self.multi_objective_aggregation == "sum_then_normalize"`` through
    ``advantages = torch.nan_to_num(advantages, nan=0.0)`` (group/batch/none scaling),
    with ``trl.trainer.utils.nanstd`` imported.

STUBS / emulations:
  * ``self._get_per_token_logps_and_entropies`` -> (probe leaves padded [B,T], zeros, None).
  * ``self.accelerator``: gather/gather_for_metrics/reduce = identity, num_processes = dp,
    sync_gradients = True.  Metrics go to a dict.
  * Trainer loop: transformers Trainer.training_step does not rescale because
    ``GRPOTrainer.loss_is_scaled_for_ga = True`` (grpo_trainer.py:295; transformers
    5.27.1 trainer.py:2150-2160); DDP averages gradients over processes.
    ``current_gradient_accumulation_steps`` = ``steps_per_generation`` = micro-batches
    per rank; ``num_items_in_batch`` = global masked-token count of the generation batch
    (grpo_trainer.py:2775).
  * Data contract: TRL groups completions positionally (``view(-1, num_generations)``),
    so the adapter sorts rows by group; unequal group sizes -> N/A.
  * Tool tokens use TRL's native ``tool_mask`` input (``mask = completion_mask * tool_mask``).
"""

from __future__ import annotations

import collections
import math
import types

import torch

from ..batch import Batch
from ..loader import extract_method, extract_statements, import_framework, stub_modules
from .base import Adapter, Mode, chunks, contiguous_shards, pad_stack

GRPO = "trl/trainer/grpo_trainer.py"


class _Acc:
    def __init__(self, dp):
        self.num_processes = dp
        self.process_index = 0
        self.sync_gradients = True

    def gather(self, x):
        return x

    gather_for_metrics = gather

    def reduce(self, x, reduction="sum"):
        return x


class TRLAdapter(Adapter):
    name = "trl"
    repo_dir = "trl"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = False
    STUBS = (
        "_get_per_token_logps_and_entropies -> probe leaves",
        "accelerator gather/reduce identity; DDP average over processes",
        "rows sorted by group (TRL positional grouping contract)",
    )

    def __init__(self):
        super().__init__()
        M = Mode
        self.modes = {
            "dapo (default)": M("dapo (default)", dict(loss_type="dapo")),
            "grpo": M("grpo", dict(loss_type="grpo")),
            "bnpo": M("bnpo", dict(loss_type="bnpo")),
            "dr_grpo": M("dr_grpo", dict(loss_type="dr_grpo", scale_rewards="none")),
            "gspo (seq IS, grpo agg)": M("gspo (seq IS, grpo agg)",
                                         dict(loss_type="grpo", importance_sampling_level="sequence",
                                              epsilon=3e-4, epsilon_high=4e-4)),
            "cispo": M("cispo", dict(loss_type="cispo", epsilon_high=5.0)),
            "dapo+opsm": M("dapo+opsm", dict(loss_type="dapo", off_policy_mask_threshold=1e-4)),
            "dapo scale=batch": M("dapo scale=batch", dict(loss_type="dapo", scale_rewards="batch")),
            "dapo+kl": M("dapo+kl", dict(loss_type="dapo", beta=0.05)),
        }

    def load(self):
        stub_modules("vllm", "deepspeed", "liger_kernel", "peft", "wandb", "rich", "datasets", "jmespath")
        self.utils = import_framework(self.root, "trl.trainer.utils",
                                      stubs=("vllm", "deepspeed", "liger_kernel", "peft", "wandb", "rich",
                                             "datasets", "jmespath"), clear_prefix="trl")
        path = self.root / GRPO
        ns = {"torch": torch, "math": math, "nanstd": self.utils.nanstd, "nanmin": self.utils.nanmin,
              "nanmax": self.utils.nanmax}
        self._compute_loss, *_ = extract_method(path, "GRPOTrainer._compute_loss", ns)
        self._get_off_policy_mask, *_ = extract_method(path, "GRPOTrainer.get_off_policy_mask", ns)
        self._adv_code, self.adv_lo, self.adv_hi = extract_statements(
            path, "GRPOTrainer._generate_and_score_completions",
            'self.multi_objective_aggregation == "sum_then_normalize"',
            "advantages = torch.nan_to_num(advantages, nan=0.0)",
        )

    def _self(self, mode: Mode, dp: int, ga: int):
        c = mode.config
        args = types.SimpleNamespace(
            delta=None, use_bias_correction_kl=False, steps_per_generation=ga,
            entropy_coef=0.0, entropy_target=0.0,
        )
        s = types.SimpleNamespace(
            top_entropy_quantile=1.0, use_vllm=False, vllm_importance_sampling_correction=False,
            off_policy_mask_threshold=c.get("off_policy_mask_threshold"),
            importance_sampling_level=c.get("importance_sampling_level", "token"),
            beta=c.get("beta", 0.0), loss_type=c["loss_type"],
            epsilon_low=c.get("epsilon", 0.2), epsilon_high=c.get("epsilon_high", c.get("epsilon", 0.2)),
            args=args, model=types.SimpleNamespace(training=True),
            current_gradient_accumulation_steps=ga, max_completion_length=32,
            accelerator=_Acc(dp), aux_loss_enabled=False, _entropy_bonus_enabled=False,
            _metrics={"train": collections.defaultdict(list), "eval": collections.defaultdict(list)},
            multi_objective_aggregation="sum_then_normalize",
            reward_weights=torch.ones(1, dtype=torch.float64), reward_funcs=[None],
            scale_rewards=c.get("scale_rewards", "group"),
        )
        s.get_off_policy_mask = self._get_off_policy_mask
        return s

    def advantages(self, mode, rows, G) -> torch.Tensor:
        s = self._self(mode, 1, 1)
        ns = {
            "self": s, "torch": torch, "nanstd": self.utils.nanstd, "device": "cpu",
            "rewards_per_func": torch.tensor([[float(r.reward)] for r in rows], dtype=torch.float64),
            "num_generations": G,
        }
        ns["unscorable_mask"] = torch.isnan(ns["rewards_per_func"]).all(dim=1)
        exec(self._adv_code, ns)
        return ns["advantages"]

    def supports(self, runtime):
        return super().supports(runtime)

    def loss(self, mode: Mode, batch: Batch, lps, runtime: dict):
        order = sorted(range(len(batch.rows)), key=lambda i: (batch.groups().index(batch.rows[i].group), i))
        rows = [batch.rows[i] for i in order]
        lps = [lps[i] for i in order]
        sizes = collections.Counter(r.group for r in rows)
        if len(set(sizes.values())) != 1:
            raise NotImplementedError("N/A: TRL requires equal group sizes (positional grouping)")
        G = next(iter(sizes.values()))
        adv = self.advantages(mode, rows, G)
        dp = runtime.get("dp_size", 1)
        n = len(rows)
        if n % dp:
            raise NotImplementedError("N/A: batch not divisible by dp")
        shards = contiguous_shards(n, dp)
        mbs = runtime.get("micro_batch_size") or len(shards[0])
        ga = math.ceil(len(shards[0]) / mbs)
        W = max(r.T for r in rows)  # completions are padded across the generation batch
        num_items = sum(float(r.mask.sum()) for r in rows)
        total = 0.0
        for shard in shards:
            for mb in chunks(shard, mbs):
                s = self._self(mode, dp, ga)
                lp = pad_stack([lps[i] for i in mb], 0.0, W)
                s._get_per_token_logps_and_entropies = lambda *a, _lp=lp, **k: (_lp, torch.zeros_like(_lp).detach(), None)
                inputs = {
                    "prompt_ids": torch.ones(len(mb), 2, dtype=torch.long),
                    "prompt_mask": torch.ones(len(mb), 2, dtype=torch.long),
                    "completion_ids": torch.ones(len(mb), W, dtype=torch.long),
                    "completion_mask": pad_stack([torch.ones(rows[i].T) for i in mb], 0.0, W).long(),
                    "tool_mask": pad_stack([rows[i].mask.float() for i in mb], 0.0, W).long(),
                    "advantages": adv[mb],
                    "old_per_token_logps": pad_stack([rows[i].logp_old for i in mb], 0.0, W),
                    "ref_per_token_logps": pad_stack([rows[i].logp_ref for i in mb], 0.0, W),
                    "num_items_in_batch": torch.tensor(num_items, dtype=torch.float64),
                }
                L = self._compute_loss(s, None, inputs)
                total = total + L / dp  # DDP gradient average over processes
        return total
