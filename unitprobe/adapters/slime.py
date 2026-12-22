"""slime adapter (THUDM/slime; also used for radixark/miles, a slime fork).

Real code path exercised (all imported from the pinned checkout, unmodified):
  * ``slime.data.batch_builder.BatchBuilder.convert`` and ``._post_process_rewards``
    — group reward normalisation over *unique rollouts*, ``rollout_ids``,
    ``rollout_mask_sums`` (per-rollout loss denominators).
  * ``slime.utils.dp_schedule.build_dp_schedule`` — DP partition + micro-batches.
  * ``slime.backends.megatron_utils.loss.compute_advantages_and_returns``.
  * ``slime.backends.megatron_utils.loss.loss_function`` -> ``policy_loss_function``
    -> ``slime.utils.ppo_utils.{compute_gspo_kl, compute_opsm_mask, compute_policy_loss,
    compute_cispo_loss, compute_approx_kl}`` and ``cp_utils.get_sum_of_sample_mean``.

STUBS (emulated, not imported):
  * ``get_log_probs_and_entropy``: returns the probe's leaf log-prob tensors instead of
    computing them from logits (this is the probe point itself); entropy = zeros
    (entropy_coef = 0 in every mode, so it does not enter the gradient).
  * ``get_rollout_top_p_logprob_kwargs`` -> {} ; ``_maybe_capture_log_probs`` -> no-op
    (top-p replay and debug capture are off).
  * ``megatron.core.mpu``: TP=PP=CP=1, ``is_pipeline_last_stage() -> True``,
    ``get_data_parallel_world_size() -> runtime dp_size``.
  * Megatron schedule + DDP scaling, emulated from Megatron-LM e3eeb84b
    ``megatron/core/pipeline_parallel/schedules.py:369-374`` (loss /= clamp(num_tokens,1);
    loss /= num_microbatches) and ``core/distributed/distributed_data_parallel.py:332``
    (gradient_scaling_factor = 1/dp, i.e. DP average).  With
    ``calculate_per_token_loss`` Megatron sums over DP and divides by the global token
    count (``finalize_model_grads``); emulated the same way.
  * torch.compile disabled (TORCHDYNAMO_DISABLE=1): semantics-preserving.
  * Heavy imports (ray, sglang, straw, httpx, transformers, ...) are loud stubs: any call
    into them raises.
"""

from __future__ import annotations

import math
import types
from argparse import Namespace

import torch

from ..batch import Batch
from ..loader import emulate_module, import_framework
from .base import Adapter, Mode, ensure_single_rank_pg

HEAVY = (
    "megatron", "ray", "sglang", "straw", "transformer_engine", "apex", "flash_attn", "wandb",
    "tensorboard", "httpx", "deep_ep", "aiohttp", "uvicorn", "fastapi", "requests", "pybase64",
    "pylatexenc", "omegaconf", "transformers",
)

# slime/utils/arguments.py defaults (line numbers at the pinned commit in comments)
BASE_ARGS = dict(
    eps_clip=0.2,  # :1022
    eps_clip_high=0.2,  # :1023 default None -> eps_clip (:2078)
    eps_clip_c=None,
    kl_coef=0.0,  # :1034
    use_kl_loss=False,  # :1104
    kl_loss_coef=0.0,
    kl_loss_type="k1",  # :1060
    entropy_coef=0.0,  # :1124
    calculate_per_token_loss=False,
    normalize_advantages=False,  # :1127
    use_opsm=False,
    opsm_delta=1e-4,  # :1244
    use_tis=False,
    tis_clip=2.0,
    tis_clip_low=0,
    use_rollout_logprobs=False,
    get_mismatch_metrics=False,
    pg_loss_type=None,
    use_unbiased_kl=False,
    use_score_centering=False,
    rewards_normalization=True,  # --disable-rewards-normalization is store_false
    grpo_std_normalization=True,
    custom_advantage_function_path=None,
    custom_tis_function_path=None,
    custom_pg_loss_reducer_function_path=None,
    custom_convert_samples_to_train_data_path=None,
    custom_reward_post_process_path=None,
    use_opd=False,
    reward_key=None,
    gamma=1.0,
    lambd=1.0,
    loss_type="policy_loss",
    recompute_loss_function=False,
    allgather_cp=False,
    use_dynamic_batch_size=False,
    max_tokens_per_gpu=None,
    balance_data=False,
    balance_by_flops=False,
    rollout_top_p=1.0,
    use_rollout_routing_replay=False,
)


class _LogitsCarrier:
    """Stands in for the logits tensor: carries this micro-batch's log-prob leaves."""

    device = torch.device("cpu")

    def __init__(self, lps):
        self.lps = lps

    def sum(self):
        return sum(lp.sum() for lp in self.lps) * 0.0


class SlimeAdapter(Adapter):
    name = "slime"
    repo_dir = "slime"
    package = "slime"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = True
    STUBS = (
        "get_log_probs_and_entropy -> probe leaves (entropy=0, entropy_coef=0)",
        "megatron.core.mpu: TP=PP=CP=1, dp=runtime",
        "Megatron schedule/DDP scaling emulated (schedules.py:369-374, DDP:332 @ e3eeb84b)",
        "torch.compile disabled",
        "torch.distributed: real gloo process group of world size 1 (all-reduce = identity)",
    )

    def __init__(self):
        super().__init__()
        self.modes = {
            "grpo": Mode("grpo", dict(advantage_estimator="grpo"), "GRPO, PPO-clip token ratio"),
            "grpo-tokenloss": Mode(
                "grpo-tokenloss", dict(advantage_estimator="grpo", calculate_per_token_loss=True),
                "GRPO with --calculate-per-token-loss",
            ),
            "dr-grpo": Mode(
                "dr-grpo", dict(advantage_estimator="grpo", grpo_std_normalization=False),
                "GRPO without std normalisation (--disable-grpo-std-normalization)",
            ),
            "gspo": Mode("gspo", dict(advantage_estimator="gspo", eps_clip=3e-4, eps_clip_high=4e-4),
                         "GSPO sequence-level ratio (paper clip range)"),
            "gspo-wideclip": Mode("gspo-wideclip", dict(advantage_estimator="gspo"),
                                  "GSPO with default eps_clip=0.2 (isolates ratio unit from clipping)"),
            "grpo+opsm": Mode("grpo+opsm", dict(advantage_estimator="grpo", use_opsm=True),
                              "GRPO + Off-Policy Sequence Masking (DeepSeek-V3.2)"),
            "cispo": Mode("cispo", dict(advantage_estimator="cispo", eps_clip=1.0, eps_clip_high=2.0),
                          "CISPO (MiniMax-M1), canonical: no lower bound"),
            "reinforce++": Mode("reinforce++", dict(advantage_estimator="reinforce_plus_plus", normalize_advantages=True),
                                "REINFORCE++ with batch whitening"),
            "grpo+kl": Mode("grpo+kl", dict(advantage_estimator="grpo", use_kl_loss=True, kl_loss_coef=0.05,
                                            kl_loss_type="low_var_kl"), "GRPO + k3 KL loss"),
        }

    def load(self):
        self.loss_mod = import_framework(self.root, "slime.backends.megatron_utils.loss", stubs=HEAVY,
                                         clear_prefix=self.package)
        self.bb_mod = import_framework(self.root, "slime.data.batch_builder", stubs=HEAVY)
        self.types_mod = import_framework(self.root, "slime.utils.types", stubs=HEAVY)
        self.dps_mod = import_framework(self.root, "slime.utils.dp_schedule", stubs=HEAVY)
        self.cp_mod = import_framework(self.root, "slime.backends.megatron_utils.cp_utils", stubs=HEAVY)
        self._dp = 1
        mpu = emulate_module(
            "megatron.core.mpu",
            get_context_parallel_world_size=lambda: 1,
            get_context_parallel_rank=lambda: 0,
            get_context_parallel_group=lambda: None,
            is_pipeline_last_stage=lambda *a, **k: True,
            get_data_parallel_world_size=lambda with_context_parallel=False: self._dp,
            get_data_parallel_group=lambda with_context_parallel=False: None,
        )
        for m in (self.loss_mod, self.cp_mod):
            m.mpu = mpu
        # probe point: log-probs come from the leaves carried in place of logits
        self.loss_mod.get_log_probs_and_entropy = lambda logits, **kw: (
            None,
            {"log_probs": list(logits.lps), "entropy": [torch.zeros_like(lp).detach() for lp in logits.lps]},
        )
        self.loss_mod.get_rollout_top_p_logprob_kwargs = lambda args, batch: {}
        self.loss_mod._maybe_capture_log_probs = lambda batch, lps: None

    # ------------------------------------------------------------------
    def _args(self, mode: Mode, batch: Batch, runtime: dict) -> Namespace:
        a = dict(BASE_ARGS)
        a.update(mode.config)
        a["n_samples_per_prompt"] = batch.meta.get("group_size", 4)
        a["rollout_batch_size"] = len(batch.groups())
        a["global_batch_size"] = len(batch.episodes())
        a["micro_batch_size"] = runtime.get("micro_batch_size")
        return Namespace(**a)

    def _samples(self, batch: Batch):
        Sample = self.types_mod.Sample
        out = []
        for i, r in enumerate(batch.rows):
            T = r.T
            s = Sample(
                group_index=r.group,
                index=r.episode,  # slime: one execution's index; siblings share rollout_id
                prompt="",
                tokens=[7] * 3 + [5] * T,
                response_length=T,
                reward=float(r.reward),
                loss_mask=[int(x) for x in r.mask.tolist()],
                status=Sample.Status.COMPLETED,
            )
            s.rollout_id = r.episode
            out.append(s)
        return out

    def train_data(self, mode: Mode, batch: Batch, runtime: dict):
        """Run slime's real BatchBuilder.convert on the batch (no tensors needing grad)."""
        args = self._args(mode, batch, runtime)
        fake = types.SimpleNamespace(
            args=args, custom_convert_samples_to_train_data_func=None, custom_reward_post_process_func=None
        )
        BB = self.bb_mod.BatchBuilder
        fake._post_process_rewards = types.MethodType(BB._post_process_rewards, fake)
        samples = self._samples(batch)
        td = BB.convert(fake, samples)
        return args, td

    def loss(self, mode: Mode, batch: Batch, lps: list[torch.Tensor], runtime: dict) -> torch.Tensor:
        args, td = self.train_data(mode, batch, runtime)
        dp = runtime.get("dp_size", 1)
        self._dp = dp
        n = len(batch.rows)
        mbs = runtime.get("micro_batch_size") or math.ceil(n / dp)
        args.micro_batch_size = mbs
        total_lengths = [len(t) for t in td["tokens"]]
        partitions, mb_idx, num_mbs, gbs = self.dps_mod.build_dp_schedule(
            args,
            {"dp_size": dp, "cp_size": 1, "vpp_size": 1, "microbatch_group_size_per_vp_stage": 1},
            total_lengths,
            global_batch_size=args.global_batch_size,
            rollout_indices=td["rollout_ids"],
        )
        kept = sorted(i for p in partitions for i in p)
        if kept != list(range(n)):
            raise RuntimeError(f"dp_schedule dropped samples: kept {len(kept)}/{n}")
        total = 0.0
        global_tokens = sum(max(1, int(r.mask.sum())) for r in batch.rows)
        # Advantages: slime computes them per DP rank (actor side); every estimator is
        # per-sample except --normalize-advantages, whose whitening all-reduces over the
        # DP group.  Computing once over the full step is therefore identical, and lets
        # the all-reduce run on a real single-rank gloo group.
        ensure_single_rank_pg()
        rd = {
            "rewards": list(td["rewards"]),
            "log_probs": [r.logp_old.float() for r in batch.rows],
            "ref_log_probs": [r.logp_ref.float() for r in batch.rows],
            "rollout_log_probs": [r.logp_rollout.float() for r in batch.rows],
            "response_lengths": list(td["response_lengths"]),
            "loss_masks": [torch.tensor(m, dtype=torch.float32) for m in td["loss_masks"]],
            "total_lengths": total_lengths,
            "values": None,
        }
        self.loss_mod.compute_advantages_and_returns(args, rd)
        for rank in range(dp):
            part = partitions[rank]
            M = num_mbs[0]
            for local in mb_idx[rank]:
                gi = [part[j] for j in local]
                mb = {
                    "advantages": [rd["advantages"][i] for i in gi],
                    "log_probs": [rd["log_probs"][i] for i in gi],
                    "ref_log_probs": [rd["ref_log_probs"][i] for i in gi],
                    "rollout_log_probs": [rd["rollout_log_probs"][i] for i in gi],
                    "loss_masks": [rd["loss_masks"][i] for i in gi],
                    "response_lengths": [rd["response_lengths"][i] for i in gi],
                    "total_lengths": [rd["total_lengths"][i] for i in gi],
                    "rollout_mask_sums": [torch.tensor(float(td["rollout_mask_sums"][i])) for i in gi],
                    "unconcat_tokens": [None for _ in gi],
                }
                carrier = _LogitsCarrier([lps[i] for i in gi])
                out, num_tokens, _ = self.loss_mod.loss_function(args, mb, M, gbs[0], carrier)
                if args.calculate_per_token_loss:
                    # Megatron: no per-mb division; DDP sums; finalize divides by global tokens
                    total = total + out / global_tokens
                else:
                    out = out / torch.clamp(num_tokens, min=1) / M  # schedules.py:373-374
                    total = total + out / dp  # DDP average (gradient_scaling_factor = 1/dp)
        return total
