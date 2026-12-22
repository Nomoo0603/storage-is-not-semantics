"""SkyRL adapter (skyrl-project/SkyRL, ``skyrl`` package, skyrl_train backend).

SkyRL has a *native* notion of one rollout spanning several rows: step-wise training
(``generator.step_wise_trajectories=True``), where every turn of a trajectory is its own
row and ``is_last_step`` marks the trajectory's final row.  The adapter always runs the
step-wise path; for a batch whose episodes are single rows it coincides with the default
path (``is_last_step`` all True, the estimator sees the same scores).

Real code path exercised (pinned checkout; unchanged source):
  * advantages: the body of ``RayPPOTrainer.compute_advantages_and_returns``
    (``skyrl/train/trainer.py``, statements from ``token_level_rewards = data["rewards"]``
    to ``data["advantages"] = advantages``; AST-extracted) on a real ``TrainingInputBatch``,
    which calls the real ``ppo_utils.compute_advantages_and_returns`` registry (GRPO, RLOO,
    ...) on the last step of each trajectory and broadcasts to every step.
  * per-prompt boundaries: ``skyrl.train.dataset.preprocess.compute_prompt_boundaries``
    (AST-extracted).
  * loss reduction: ``MinibatchLossNormalization.from_batch`` (imported) and
    ``RayPPOTrainer._normalize_advantages`` (AST-extracted) ->
    ``apply_loss_reduction_to_advantages_minibatch`` (imported).
  * policy loss: the registered loss (``PolicyLossRegistry.get(name)``; regular, gspo,
    cispo, dppo, ...) called with the arguments ``_forward_backward_micro`` passes
    (worker.py:1236-1243).
  * KL / entropy / DP correction: the RL branch of ``PolicyWorkerBase._forward_backward_micro``
    (worker.py, from ``with torch.set_grad_enabled(...)`` to ``unscaled_loss = ...``;
    AST-extracted), which multiplies by ``dp_size`` to undo DDP's gradient average.

STUBS / emulations:
  * ``ray``: emulated module with ``remote`` = identity decorator and ``is_initialized`` ->
    False (registries stay process-local); every other ``ray`` attribute is absent.
  * model forward: ``action_log_probs`` = the probe's leaves, right-padded with zeros;
    ``output["entropy"]`` = zeros (entropy bonus off in every mode).
  * ``attention_mask`` = ``response_mask`` (no prompt tokens); it only feeds
    ``num_model_tokens`` (MTP), unused here.
  * row order: rows are grouped contiguously by prompt (first-occurrence order of groups,
    then of episodes inside a group, then step index), the contract that
    ``compute_prompt_mini_batch_boundaries`` / ``compute_prompt_boundaries`` assert
    (preprocess.py:486-490); a permutation inside that contract is preserved.
  * one mini-batch per optimizer step (policy_mini_batch_size = train_batch_size).
  * DP: contiguous shards of the mini-batch, micro-batches of fixed row count; each
    micro-batch's ``loss`` (already x dp_size) back-propagated; DDP averages over ranks.
  * heavy imports (vllm, megatron, deepspeed, jax, skyrl_gym, ...) are loud stubs.
"""

from __future__ import annotations

import typing
from types import SimpleNamespace as NS

import numpy as np
import torch

from ..batch import Batch
from ..loader import emulate_module, extract_block, extract_functions, extract_method, extract_statements, import_framework
from .base import Adapter, Mode, chunks, contiguous_shards, pad_stack

HEAVY = (
    "vllm", "sglang", "megatron", "transformer_engine", "flash_attn", "liger_kernel", "peft", "wandb",
    "deepspeed", "datasets", "skyrl_gym", "jax", "flax", "cloudpickle", "tensorboard", "mlflow", "swanlab",
    "cloudpathlib",
)
MAX_SEQ_LEN = 32  # algorithm.max_seq_len for seq_mean_token_sum_norm (must be set explicitly)


class SkyRLAdapter(Adapter):
    name = "skyrl"
    repo_dir = "SkyRL"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = True
    STUBS = (
        "ray -> emulated (remote = identity, is_initialized = False)",
        "model forward -> probe leaves; entropy = 0",
        "attention_mask = response_mask (MTP-only field)",
        "rows grouped contiguously by prompt/trajectory/step (framework contract, preprocess.py:486-490)",
        "one mini-batch per step; DP = contiguous shards + DDP average",
    )

    def __init__(self):
        super().__init__()
        M = Mode
        nokl = dict(use_kl_loss=False)
        self.modes = {
            # SkyRL's own defaults: dppo + prompt_mean + Dr.GRPO advantages + k3 KL loss 0.001
            "default(dppo/prompt_mean+kl)": M("default(dppo/prompt_mean+kl)", dict()),
            "dppo/prompt_mean": M("dppo/prompt_mean", dict(**nokl)),
            "grpo/token_mean": M("grpo/token_mean", dict(policy_loss_type="regular", loss_reduction="token_mean",
                                                         grpo_norm_by_std=True, **nokl)),
            "grpo/sequence_mean": M("grpo/sequence_mean", dict(policy_loss_type="regular",
                                                               loss_reduction="sequence_mean",
                                                               grpo_norm_by_std=True, **nokl)),
            "dr-grpo/seq_mean_token_sum_norm": M(
                "dr-grpo/seq_mean_token_sum_norm",
                dict(policy_loss_type="regular", loss_reduction="seq_mean_token_sum_norm",
                     max_seq_len=MAX_SEQ_LEN, **nokl)),
            "grpo/token_mean_legacy": M("grpo/token_mean_legacy", dict(policy_loss_type="regular",
                                                                       loss_reduction="token_mean_legacy",
                                                                       grpo_norm_by_std=True, **nokl)),
            "gspo/sequence_mean": M("gspo/sequence_mean", dict(policy_loss_type="gspo", loss_reduction="sequence_mean",
                                                               eps_clip_low=3e-4, eps_clip_high=4e-4,
                                                               grpo_norm_by_std=True, **nokl)),
            "gspo/token_mean": M("gspo/token_mean", dict(policy_loss_type="gspo", loss_reduction="token_mean",
                                                         eps_clip_low=3e-4, eps_clip_high=4e-4,
                                                         grpo_norm_by_std=True, **nokl)),
            "gspo-wideclip/token_mean": M("gspo-wideclip/token_mean", dict(policy_loss_type="gspo",
                                                                           loss_reduction="token_mean",
                                                                           grpo_norm_by_std=True, **nokl)),
            "cispo/token_mean": M("cispo/token_mean", dict(policy_loss_type="cispo", loss_reduction="token_mean",
                                                           grpo_norm_by_std=True, **nokl)),
            "rloo/token_mean": M("rloo/token_mean", dict(advantage_estimator="rloo", policy_loss_type="regular",
                                                         loss_reduction="token_mean", **nokl)),
            "grpo/token_mean+kl": M("grpo/token_mean+kl", dict(policy_loss_type="regular", loss_reduction="token_mean",
                                                               grpo_norm_by_std=True, use_kl_loss=True,
                                                               kl_loss_coef=0.05)),
        }

    # ------------------------------------------------------------------ loading
    def load(self):
        emulate_module("ray", remote=lambda x: x, is_initialized=lambda: False)
        from loguru import logger

        logger.remove()  # SkyRL warns on every GSPO call with token_mean; keep matrix output readable
        self.pu = import_framework(self.root, "skyrl.backends.skyrl_train.utils.ppo_utils", stubs=HEAVY,
                                   clear_prefix="skyrl")
        self.ln = import_framework(self.root, "skyrl.backends.skyrl_train.utils.loss_normalization", stubs=HEAVY)
        self.tb = import_framework(self.root, "skyrl.backends.skyrl_train.training_batch", stubs=HEAVY)
        self.tu = import_framework(self.root, "skyrl.backends.skyrl_train.utils.torch_utils", stubs=HEAVY)
        self.C = import_framework(self.root, "skyrl.train.config", stubs=HEAVY)

        trainer = self.root / "skyrl/train/trainer.py"
        worker = self.root / "skyrl/backends/skyrl_train/workers/worker.py"
        prep = self.root / "skyrl/train/dataset/preprocess.py"

        ns = {"List": typing.List, "Tuple": typing.Tuple, "Optional": typing.Optional}
        extract_functions(prep, ["compute_prompt_boundaries"], ns)
        self.compute_prompt_boundaries = ns["compute_prompt_boundaries"]

        self.adv_code, *self.adv_lines = extract_statements(
            trainer, "RayPPOTrainer.compute_advantages_and_returns",
            'token_level_rewards = data["rewards"]', 'data["advantages"] = advantages')

        nns = {
            "torch": torch, "List": typing.List, "Tuple": typing.Tuple, "Optional": typing.Optional,
            "TrainingInputBatch": self.tb.TrainingInputBatch,
            "MinibatchLossNormalization": self.ln.MinibatchLossNormalization,
            "apply_loss_reduction_to_advantages_minibatch": self.pu.apply_loss_reduction_to_advantages_minibatch,
        }
        self.normalize_advantages, *self.norm_lines = extract_method(trainer, "RayPPOTrainer._normalize_advantages", nns)

        self.rl_code, *self.rl_lines = extract_block(
            worker, "PolicyWorkerBase._forward_backward_micro",
            "with torch.set_grad_enabled(self.cfg.algorithm.use_entropy_loss)",
            "unscaled_loss = loss / grad_sum_correction_factor")

    # ------------------------------------------------------------------ helpers
    def _algo(self, mode: Mode):
        kw = dict(mode.config)
        return self.C.AlgorithmConfig(**kw)

    @staticmethod
    def _order(batch: Batch) -> list[int]:
        rows = batch.rows
        g_first, e_first = {}, {}
        for i, r in enumerate(rows):
            g_first.setdefault(r.group, i)
            e_first.setdefault(r.episode, i)
        return sorted(range(len(rows)), key=lambda i: (g_first[rows[i].group], e_first[rows[i].episode], rows[i].seg))

    # ------------------------------------------------------------------ main
    def loss(self, mode: Mode, batch: Batch, lps, runtime: dict) -> torch.Tensor:
        algo = self._algo(mode)
        order = self._order(batch)
        rows = [batch.rows[i] for i in order]
        lps = [lps[i] for i in order]
        B = len(rows)
        W = max(r.T for r in rows)

        loss_mask = pad_stack([r.mask.to(torch.float64) for r in rows], width=W)
        response_mask = pad_stack([torch.ones(r.T, dtype=torch.float64) for r in rows], width=W)
        rewards = torch.zeros(B, W, dtype=torch.float64)
        for i, r in enumerate(rows):
            rewards[i, r.T - 1] = float(r.reward)
        old = pad_stack([r.logp_old for r in rows], width=W)
        ref = pad_stack([r.logp_ref for r in rows], width=W)
        rollout = pad_stack([r.logp_rollout for r in rows], width=W)

        TIB = self.tb.TrainingInputBatch
        data = TIB({
            "sequences": torch.zeros(B, W, dtype=torch.int64),
            "attention_mask": response_mask.to(torch.int64),
            "response_mask": response_mask,
            "loss_mask": loss_mask,
            "rewards": rewards,
            "values": None,
        })
        uids = [f"g{r.group}" for r in rows]
        data.metadata = {"uids": uids, "is_last_step": [r.seg == r.nseg - 1 for r in rows]}

        cfg = NS(
            generator=NS(step_wise_trajectories=True),
            trainer=NS(algorithm=algo, micro_train_batch_size_per_gpu=runtime.get("micro_batch_size") or B),
        )
        fake_self = NS(cfg=cfg)

        # advantages (trainer.py, unchanged statements)
        ns = {"self": fake_self, "data": data, "np": np, "torch": torch, "ppo_utils": self.pu}
        exec(self.adv_code, ns)

        # loss reduction folded into advantages (trainer.py _execute_training_step / _normalize_advantages)
        boundaries = [(0, B)]
        normalizations = [self.ln.MinibatchLossNormalization.from_batch(data[s:e]) for s, e in boundaries]
        data = self.normalize_advantages(fake_self, data, boundaries, normalizations,
                                         self.compute_prompt_boundaries(uids))
        adv = data["advantages"]
        normalization = normalizations[0]

        dp = runtime.get("dp_size", 1)
        policy_loss_fn = self.pu.PolicyLossRegistry.get(algo.policy_loss_type)
        wself = NS(cfg=NS(algorithm=algo), mesh_rank=NS(dp_size=dp))
        total = 0.0
        for shard in contiguous_shards(B, dp):
            for mb in chunks(shard, runtime.get("micro_batch_size")):
                if not mb:
                    continue
                idx = torch.tensor(mb)
                action_log_probs = pad_stack([lps[i] for i in mb], width=W)
                lm = loss_mask[idx]
                # worker.py:1236-1243
                policy_loss, _ = policy_loss_fn(action_log_probs, old[idx], adv[idx], config=algo, loss_mask=lm,
                                                rollout_logprobs=rollout[idx])
                ens = {
                    "self": wself, "torch": torch, "output": {"entropy": torch.zeros(len(mb), W + 1, dtype=torch.float64)},
                    "num_actions": W, "loss_mask": lm, "masked_mean": self.tu.masked_mean,
                    "loss_normalization": normalization, "compute_approx_kl": self.pu.compute_approx_kl,
                    "action_log_probs": action_log_probs, "base_action_log_probs": ref[idx],
                    "experience": NS(real_sample_mask=torch.ones(len(mb), dtype=torch.bool)),
                    "policy_loss": policy_loss,
                }
                exec(self.rl_code, ens)
                total = total + ens["loss"] / dp  # DDP all-reduce averages gradients over ranks
        return total
