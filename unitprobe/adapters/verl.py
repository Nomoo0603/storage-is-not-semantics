"""verl adapter (volcengine/verl, new-engine actor path; the legacy dp_actor was removed).

Real code path exercised (imported unmodified from the pinned checkout):
  * advantages: ``verl.trainer.ppo.core_algos.get_adv_estimator_fn(name)`` (GRPO, RLOO,
    REINFORCE++(-baseline), ...), called as the trainer calls it: outcome score at the last
    valid response token, ``index`` = prompt uid.
  * loss: ``verl.workers.utils.losses.ppo_loss`` (sets ``global_batch_info`` from
    ``dp_size``/``batch_num_tokens``/``global_batch_size``, converts nested -> padded with
    ``no_padding_2_padding``, dispatches to the registered policy loss -- vanilla, gspo,
    cispo, ... -- and ``agg_loss``; adds KL loss) with a real ``ActorConfig``.

STUBS / emulations:
  * model forward: ``model_output["log_probs"]`` is a nested tensor over prompt+response
    positions whose response slice is the probe's leaf tensor (prompt positions = 0);
    entropy = None (entropy_coeff = 0).
  * FSDP engine (``engine/fsdp/transformer_impl.py:682-700``): ``batch_num_tokens`` =
    all-reduced sum of ``loss_mask`` (= response_mask, trainer_base.py:1705/1840);
    ``dp_size``; micro-batches by ``chunk_tensordict`` of fixed size (static path); each
    micro-batch loss back-propagated as returned; FSDP all-reduce averages over DP.
  * trainer (``trainer/ppo/v1/trainer_base.py:1890``): ``global_batch_size`` =
    ppo_mini_batch_size * n = number of rows of the mini-batch (one mini-batch per step).
  * DP dispatch: contiguous equal chunks (DataProto chunk dispatch).
  * Heavy imports (ray, vllm, transformers, ...) are loud stubs.
"""

from __future__ import annotations

import numpy as np
import torch

from ..batch import Batch
from ..loader import import_framework
from .base import Adapter, Mode, chunks, contiguous_shards, pad_stack

HEAVY = (
    "ray", "vllm", "sglang", "megatron", "transformer_engine", "flash_attn", "liger_kernel", "peft",
    "wandb", "swanlab", "mlflow", "deepspeed", "apex", "torchdata", "datasets", "transformers",
    "accelerate", "qwen_vl_utils", "pylatexenc", "math_verify",
)
P = 2  # prompt length used for the nested layout (any value > 0)


class VerlAdapter(Adapter):
    name = "verl"
    repo_dir = "verl"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = False
    STUBS = (
        "model forward -> nested log_probs whose response slice is the probe leaf",
        "FSDP engine normalisers (batch_num_tokens, dp_size) + DP average emulated",
        "global_batch_size = rows in mini-batch (trainer_base.py:1890)",
    )

    def __init__(self):
        super().__init__()
        M = Mode
        self.modes = {
            "grpo/token-mean": M("grpo/token-mean", dict(adv="grpo", agg="token-mean")),
            "grpo/seq-mean-token-mean": M("grpo/seq-mean-token-mean", dict(adv="grpo", agg="seq-mean-token-mean")),
            "dr-grpo/seq-mean-token-sum-norm": M(
                "dr-grpo/seq-mean-token-sum-norm", dict(adv="grpo", norm_std=False, agg="seq-mean-token-sum-norm"),
                "Dr.GRPO recipe without loss_scale_factor (docstring: 'If None, uses loss_mask.shape[-1]')"),
            "dr-grpo/seq-mean-token-sum-norm+lsf": M(
                "dr-grpo/seq-mean-token-sum-norm+lsf",
                dict(adv="grpo", norm_std=False, agg="seq-mean-token-sum-norm", loss_scale_factor=16)),
            "gspo/seq-mean-token-mean": M("gspo/seq-mean-token-mean",
                                          dict(adv="grpo", loss_mode="gspo", agg="seq-mean-token-mean",
                                               clip_ratio_low=3e-4, clip_ratio_high=4e-4)),
            "gspo/token-mean": M("gspo/token-mean", dict(adv="grpo", loss_mode="gspo", agg="token-mean",
                                                        clip_ratio_low=3e-4, clip_ratio_high=4e-4)),
            "cispo": M("cispo", dict(adv="grpo", loss_mode="cispo", agg="token-mean")),
            "rloo": M("rloo", dict(adv="rloo", agg="token-mean")),
            "reinforce++": M("reinforce++", dict(adv="reinforce_plus_plus", agg="token-mean")),
            "grpo+kl": M("grpo+kl", dict(adv="grpo", agg="token-mean", kl=0.05)),
        }

    def load(self):
        self.ca = import_framework(self.root, "verl.trainer.ppo.core_algos", stubs=HEAVY, clear_prefix="verl")
        self.losses = import_framework(self.root, "verl.workers.utils.losses", stubs=HEAVY)
        self.cfg = import_framework(self.root, "verl.workers.config", stubs=HEAVY)
        self.tu = import_framework(self.root, "verl.utils.tensor.tensordict_utils", stubs=HEAVY)
        from tensordict import TensorDict

        self.TensorDict = TensorDict

    # --------------------------------------------------------------
    def _config(self, mode: Mode):
        c = mode.config
        policy_loss = {"loss_mode": c.get("loss_mode", "vanilla")}
        kw = dict(
            strategy="fsdp",
            rollout_n=4,
            ppo_mini_batch_size=1,
            ppo_micro_batch_size_per_gpu=1,
            loss_agg_mode=c.get("agg", "token-mean"),
            clip_ratio=0.2,
            entropy_coeff=0.0,
            use_kl_loss=bool(c.get("kl")),
            kl_loss_coef=c.get("kl", 0.0),
            kl_loss_type="low_var_kl",
            loss_scale_factor=c.get("loss_scale_factor"),
            policy_loss=self.cfg.PolicyLossConfig(**policy_loss) if hasattr(self.cfg, "PolicyLossConfig") else policy_loss,
        )
        if "clip_ratio_low" in c:
            kw["clip_ratio_low"] = c["clip_ratio_low"]
            kw["clip_ratio_high"] = c["clip_ratio_high"]
        cfg = self.cfg.FSDPActorConfig(**kw) if hasattr(self.cfg, "FSDPActorConfig") else self.cfg.ActorConfig(**kw)
        return cfg

    def advantages(self, mode: Mode, batch: Batch) -> list[torch.Tensor]:
        c = mode.config
        masks = [r.mask.float() for r in batch.rows]
        rm = pad_stack(masks)
        rew = torch.zeros_like(rm)
        for i, r in enumerate(batch.rows):
            nz = torch.nonzero(r.mask).flatten()
            last = int(nz[-1]) if len(nz) else r.T - 1
            rew[i, last] = float(r.reward)
        index = np.array([f"g{r.group}" for r in batch.rows], dtype=object)
        fn = self.ca.get_adv_estimator_fn(c["adv"])
        kwargs = dict(token_level_rewards=rew, response_mask=rm)
        if c["adv"] in ("grpo", "rloo", "reinforce_plus_plus_baseline", "opo", "gpg", "grpo_vectorized"):
            kwargs["index"] = index
        if c["adv"] == "grpo":
            kwargs["norm_adv_by_std_in_grpo"] = c.get("norm_std", True)
        if c["adv"] == "reinforce_plus_plus":
            kwargs["config"] = self.cfg_algo()
        adv, _ = fn(**kwargs)
        return [adv[i, : r.T].detach() for i, r in enumerate(batch.rows)]

    def cfg_algo(self):
        from omegaconf import OmegaConf

        return OmegaConf.create({"gamma": 1.0, "lam": 1.0})

    def _nested(self, seqs, dtype=None):
        seqs = [s if dtype is None else s.to(dtype) for s in seqs]
        return torch.nested.nested_tensor(seqs, layout=torch.jagged)

    def _mb_loss(self, cfg, rows, lps, advs, dp, batch_num_tokens, gbs):
        TD = self.TensorDict
        R = [r.T for r in rows]
        data = TD(
            {
                "prompts": self._nested([torch.full((P,), 7, dtype=torch.int64) for _ in rows]),
                "responses": self._nested([torch.full((t,), 5, dtype=torch.int64) for t in R]),
                "response_mask": self._nested([r.mask.to(torch.int64) for r in rows]),
                "old_log_probs": self._nested([r.logp_old for r in rows]),
                "advantages": self._nested(advs, torch.float64),
                "ref_log_prob": self._nested([r.logp_ref for r in rows]),
            },
            batch_size=[len(rows)],
        )
        self.tu.assign_non_tensor(data, dp_size=dp, batch_num_tokens=batch_num_tokens, global_batch_size=gbs)
        # model output: log-probs over every (prompt+response) position, left-shifted by one
        vals = []
        for lp in lps:
            vals += [torch.zeros(P - 1, dtype=lp.dtype), lp, torch.zeros(1, dtype=lp.dtype)]
        flat = torch.cat(vals)
        offsets = torch.tensor([0] + list(np.cumsum([P + t for t in R])), dtype=torch.int64)
        lp_nested = torch.nested.nested_tensor_from_jagged(flat, offsets)
        loss, _ = self.losses.ppo_loss(cfg, {"log_probs": lp_nested}, data)
        return loss

    def loss(self, mode: Mode, batch: Batch, lps, runtime: dict) -> torch.Tensor:
        cfg = self._config(mode)
        advs = self.advantages(mode, batch)
        dp = runtime.get("dp_size", 1)
        n = len(batch.rows)
        batch_num_tokens = int(sum(r.mask.sum() for r in batch.rows))
        gbs = n
        total = 0.0
        for shard in contiguous_shards(n, dp):
            for mb in chunks(shard, runtime.get("micro_batch_size")):
                if not mb:
                    continue
                L = self._mb_loss(cfg, [batch.rows[i] for i in mb], [lps[i] for i in mb],
                                  [advs[i] for i in mb], dp, batch_num_tokens, gbs)
                total = total + L / dp  # FSDP/DDP gradient all-reduce = average over ranks
        return total
