"""NeMo RL adapter (NVIDIA-NeMo/RL), Automodel (FSDP2) policy-worker path.

One rollout = one row (multi-turn rollouts are a single message log with environment
tokens masked), so NeMo RL has no native multi-row episode: split relations (R15-R18)
are run but are *non-native* -- a row split there means "two independent samples".

Real code path exercised (pinned checkout, imported unmodified unless noted):
  * advantages: ``GRPOAdvantageEstimator(AdvEstimatorConfig, ClippedPGLossConfig)
    .compute_advantage`` (leave-one-out baseline + std normalisation by default), called
    with the arguments grpo.py:4563-4573 passes (prompt ids, rewards, token_mask x
    sample_mask, valid_mask = all ones).
  * global normalisers: ``process_global_batch`` statements ``local_valid_seqs = ...`` ..
    ``global_valid_seqs, global_valid_toks = to_reduce[0], to_reduce[1]``
    (models/automodel/data.py; AST-extracted).
  * loss: ``ClippedPGLossFn(ClippedPGLossConfig(...))`` called per micro-batch with
    ``next_token_logprobs`` and a ``BatchedDataDict``; reduction (global token mean,
    sequence mean) and KL inside the loss.
  * DP correction: ``backward_loss_scale`` (models/automodel/train.py; AST-extracted):
    loss x dp_size*cp_size before backward to cancel FSDP's gradient average.

STUBS / emulations:
  * ``ray``: loud stub with ``remote`` = pass-through decorator, ``is_initialized`` = False.
  * ``transformers``: loud stub with ``__version__`` = "5.5.4" (the version in NeMo RL's
    uv.lock; the venv has 5.27.1, which trips an import-time version assert in
    nemo_rl/models/policy/__init__.py).  No transformers code runs in this path.
  * telemetry/servers (prometheus_client, zmq, pynvml, uvicorn, fastapi,
    multistorageclient, requests, tensorboard, torch.utils.tensorboard): loud stubs.
    ``nemo-lens`` installed at the pinned git rev.
  * sequence layout: position 0 is one prompt token (mask 0), response at 1..T; the loss
    reads ``[:, 1:]`` slices.  ``next_token_logprobs`` = probe leaves (right-padded).
  * global all-reduce: the extracted statements run on the *whole* global batch with
    ``torch.distributed.all_reduce`` = identity (a SUM of per-rank sums); ``.cuda()`` ->
    identity.  DP shards contiguous, micro-batches fixed row count; CP = 1.
"""

from __future__ import annotations

from types import SimpleNamespace as NS

import torch

from ..batch import Batch
from ..loader import extract_functions, extract_statements, import_framework, provide, stub_modules
from .base import Adapter, Mode, chunks, contiguous_shards, pad_stack

HEAVY = (
    "vllm", "megatron", "transformer_engine", "flash_attn", "nemo_automodel", "deep_ep", "wandb", "mlflow",
    "swanlab", "nemo_gym", "apex", "deepspeed", "sglang", "torchdata", "nvtx", "requests", "prometheus_client",
    "zmq", "pynvml", "uvicorn", "fastapi", "multistorageclient", "tensorboard", "torch.utils.tensorboard",
)


def _remote(*a, **k):
    if a and callable(a[0]) and not k:
        return a[0]
    return lambda f: f


class _TorchShim:
    """``torch`` for the extracted global-count statements: ``torch.tensor(...).cuda()`` stays
    on CPU and ``torch.distributed.all_reduce`` is the identity (statements see all ranks)."""

    def __getattr__(self, k):
        return getattr(torch, k)

    @staticmethod
    def tensor(*a, **kw):
        t = torch.tensor(*a, **kw)
        t.cuda = lambda *a_, **k_: t
        return t

    distributed = NS(all_reduce=lambda *a, **k: None)


class NemoRLAdapter(Adapter):
    name = "nemo-rl"
    repo_dir = "nemo-rl"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = False
    STUBS = (
        "ray -> loud stub with pass-through remote()",
        "transformers -> loud stub, __version__ = 5.5.4 (uv.lock)",
        "telemetry / server deps -> loud stubs; nemo-lens @ pinned rev",
        "layout: 1 prompt token + response; next_token_logprobs = probe leaves",
        "global counts: extracted statements over the whole batch, all_reduce = identity",
        "DP contiguous shards; FSDP average cancelled by backward_loss_scale (dp*cp)",
    )

    def __init__(self):
        super().__init__()
        M = Mode
        nokl = dict(reference_policy_kl_penalty=0.0)
        self.modes = {
            "grpo (default: loo+std, kl 0.01 k3)": M("grpo (default: loo+std, kl 0.01 k3)", dict(loss={})),
            "grpo-nokl": M("grpo-nokl", dict(loss=nokl)),
            "grpo-nokl/no-loo": M("grpo-nokl/no-loo", dict(loss=nokl, adv=dict(use_leave_one_out_baseline=False))),
            "grpo-nokl/sequence_mean": M("grpo-nokl/sequence_mean", dict(loss=dict(normalization="sequence_mean", **nokl))),
            "gspo": M("gspo", dict(loss=dict(sequence_level_importance_ratios=True, normalization="sequence_mean",
                                             ratio_clip_min=3e-4, ratio_clip_max=4e-4, **nokl))),
            "gspo-wideclip": M("gspo-wideclip", dict(loss=dict(sequence_level_importance_ratios=True,
                                                               normalization="sequence_mean", **nokl))),
            "cispo": M("cispo", dict(loss=dict(use_cispo=True, ratio_clip_max=5.0, **nokl))),
            "dr-grpo (no std)": M("dr-grpo (no std)", dict(loss=nokl, adv=dict(normalize_rewards=False))),
        }

    def load(self):
        stub_modules("ray")
        provide("ray", remote=_remote, is_initialized=lambda: False)
        stub_modules("transformers")
        provide("transformers", __version__="5.5.4")
        self.lf = import_framework(self.root, "nemo_rl.algorithms.loss.loss_functions", stubs=HEAVY,
                                   clear_prefix="nemo_rl")
        self.ae = import_framework(self.root, "nemo_rl.algorithms.advantage_estimator", stubs=HEAVY)
        self.bdd = import_framework(self.root, "nemo_rl.distributed.batched_data_dict", stubs=HEAVY)
        self.counts_code, *self.counts_lines = extract_statements(
            self.root / "nemo_rl/models/automodel/data.py", "process_global_batch",
            "local_valid_seqs = torch.sum(batch[", "global_valid_seqs, global_valid_toks = to_reduce[0], to_reduce[1]")
        ns = {}
        extract_functions(self.root / "nemo_rl/models/automodel/train.py", ["backward_loss_scale"], ns)
        self.backward_loss_scale = ns["backward_loss_scale"]

    def loss(self, mode: Mode, batch: Batch, lps, runtime: dict) -> torch.Tensor:
        c = mode.config
        rows = batch.rows
        B = len(rows)
        W = max(r.T for r in rows) + 1  # + one prompt position
        pad1 = lambda xs: pad_stack([torch.cat([torch.zeros(1, dtype=x.dtype), x]) for x in xs], width=W)
        token_mask = pad1([r.mask.to(torch.float64) for r in rows])
        sample_mask = torch.ones(B, dtype=torch.float64)
        prompt_ids = torch.tensor([[r.group] for r in rows])
        rewards = torch.tensor([float(r.reward) for r in rows], dtype=torch.float32)  # trainer dtype

        loss_cfg = self.lf.ClippedPGLossConfig(**c.get("loss", {}))
        est = self.ae.GRPOAdvantageEstimator(self.ae.AdvEstimatorConfig(**c.get("adv", {})), loss_cfg)
        mask = (token_mask * sample_mask.unsqueeze(-1)).float()
        valid = torch.ones(B, dtype=torch.float32)
        adv = est.compute_advantage(prompt_ids=prompt_ids, rewards=rewards, mask=mask, valid_mask=valid,
                                    normalization_mask=token_mask.float() * valid.unsqueeze(-1))
        data = {
            "input_ids": torch.zeros(B, W, dtype=torch.int64),
            "advantages": adv.to(torch.float64),
            "prev_logprobs": pad1([r.logp_old for r in rows]),
            "generation_logprobs": pad1([r.logp_rollout for r in rows]),
            "reference_policy_logprobs": pad1([r.logp_ref for r in rows]),
            "token_mask": token_mask,
            "sample_mask": sample_mask,
        }
        # global normalisers (data.py process_global_batch, extracted)
        ns = {"torch": _TorchShim(), "batch": data, "dp_group": None}
        exec(self.counts_code, ns)
        gseqs, gtoks = ns["global_valid_seqs"], ns["global_valid_toks"]

        loss_fn = self.lf.ClippedPGLossFn(loss_cfg)
        dp = runtime.get("dp_size", 1)
        scale = self.backward_loss_scale(NS(cp_gradient_fanout=1), dp_size=dp, cp_size=1)
        total = 0.0
        for shard in contiguous_shards(B, dp):
            for mb in chunks(shard, runtime.get("micro_batch_size")):
                if not mb:
                    continue
                idx = torch.tensor(mb)
                mbd = self.bdd.BatchedDataDict({k: v[idx] for k, v in data.items()})
                ntl = pad_stack([lps[i] for i in mb], width=W - 1)
                result, _ = loss_fn(ntl, mbd, global_valid_seqs=gseqs, global_valid_toks=gtoks)
                total = total + result * scale / dp  # backward(result * dp*cp); FSDP averages over dp
        return total
