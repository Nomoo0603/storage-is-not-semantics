"""prime-rl adapter (PrimeIntellect-ai/prime-rl).

prime-rl splits the path across two processes: the *orchestrator* scores a group of
episodes (one advantage per trace = rollout) and ships training samples (one per trainable
*branch* of a trace -- a trace whose context is not prefix-extending, e.g. after compaction,
has several branches, so one rollout natively spans several samples); the *trainer*
computes a per-token loss and divides by a global count.

Real code path exercised (pinned checkout, unchanged source, AST-extracted because the
package ``__init__`` chains import GPU kernels / provider SDKs):
  * group filter: ``TrainSink._process_group`` statements ``survivors = ...`` ..
    ``await env.algorithm.score_group(group)`` (train_sink.py) with ``iter_trainable_traces``,
    ``has_sampled_tokens``, ``is_solved_all``, ``is_solved_none`` (algo/base.py).
  * advantages / rl weights: ``GRPOAlgorithm.score_group`` (algo/grpo.py) with
    ``assign_advantage``, ``assign_reward_advantage``, ``assign_rl_weight`` (algo/routing.py)
    and the ``credit.py`` module (file-loaded).
  * per-token streams: ``build_sample`` statements ``def stream`` .. pruning block
    (transports/payload.py): advantage on sampled tokens, rl weight on the mask,
    zero-advantage tokens out of the rl component.
  * loss: ``compute_loss`` + ``IPOLoss`` / ``IcePopLoss`` (+ helpers) from
    trainer/rl/loss.py; configs ``IPOLossConfig`` / ``IcePopLossConfig`` from the configs
    package's ``components/trainer/loss.py`` (file-loaded).
  * global normaliser: ``forward_backward`` statements ``local_rl_scale = 0.0`` ..
    ``rl_scale, ce_scale, ref_kl_scale = (scale / max_scale ...)`` (trainer/rl/train.py).

STUBS / emulations:
  * traces/episodes: SimpleNamespace stand-ins for ``TraceHead`` / ``EpisodeHead`` with the
    attributes the extracted code reads (reward, trainable_tokens = the rollout's mask sum
    over all its branches, has_sampled_tokens, info, flags all "clean"); ``vf.Trace`` is a
    dummy class so ``has_sampled_tokens`` takes the TraceHead branch.
  * sample body: ``mask`` = ``sampled`` = the row's loss mask; no stored rl/ce/ref_kl streams.
  * model forward: ``trainer_logprobs`` = probe leaves; ``inference_logprobs`` = the row's
    behaviour log-probs; no ref model, no support (score centering off).
  * DP all-reduce of the normaliser = the same statements run over every rank's
    micro-batches with ``dist.all_reduce`` as identity (a SUM of per-rank sums);
    ``torch.tensor(..., device="cuda")`` -> CPU.  FSDP averages gradients over ranks and
    the trainer multiplies by ``grad_scale = fsdp_gradient_divide_factor / max_scale``
    (factor = dp).
  * DP shards contiguous, micro-batches = fixed number of samples (packing is a sum).
"""

from __future__ import annotations

import asyncio
import typing
from dataclasses import dataclass, field
from types import SimpleNamespace as NS

import numpy as np
import torch

from ..batch import Batch
from ..loader import add_path, extract_block, extract_functions, extract_method, extract_statements, load_module_file
from .base import Adapter, Mode, chunks, contiguous_shards


class _TorchCPU:
    """``torch`` for the extracted normaliser statements: identical except that
    ``torch.tensor(..., device=...)`` stays on CPU."""

    def __getattr__(self, k):
        return getattr(torch, k)

    @staticmethod
    def tensor(*a, **kw):
        kw.pop("device", None)
        return torch.tensor(*a, **kw)


class _VfTrace:  # isinstance(trace, vf.Trace) is False for TraceHead stand-ins
    pass


class PrimeRLAdapter(Adapter):
    name = "prime-rl"
    repo_dir = "prime-rl"
    capabilities = frozenset({"dp", "microbatch"})
    native_multirow = True
    STUBS = (
        "TraceHead/EpisodeHead -> SimpleNamespace stand-ins (clean, trainable)",
        "sample body: mask = sampled = loss mask; no stored weight streams",
        "model forward -> probe leaves; inference logprobs = behaviour logprobs",
        "normaliser all-reduce = statements over all ranks' micro-batches; cuda tensor -> cpu",
        "FSDP average + grad_scale (fsdp_gradient_divide_factor = dp)",
    )

    def __init__(self):
        super().__init__()
        M = Mode
        self.modes = {
            "grpo/ipo/token (default)": M("grpo/ipo/token (default)", dict(loss="ipo", agg="token")),
            "grpo/icepop/token": M("grpo/icepop/token", dict(loss="icepop", agg="token")),
            "grpo/ipo/prompt": M("grpo/ipo/prompt", dict(loss="ipo", agg="prompt")),
            "grpo/ipo/token+lwb": M("grpo/ipo/token+lwb", dict(loss="ipo", agg="token", lwb=True)),
        }

    # ------------------------------------------------------------------ loading
    def load(self):
        R = self.root
        add_path(R / "deps/pydantic-config/src")
        src, cfgsrc = R / "src/prime_rl", R / "packages/prime-rl-configs/src/prime_rl/configs"
        self.credit = load_module_file(src / "orchestrator/credit.py", "_unitprobe_prime_credit")
        import pydantic_config  # noqa: F401  (pinned submodule deps/pydantic-config)

        # configs: prime_rl/configs/base.py then components/trainer/loss.py (leaf files)
        base = load_module_file(cfgsrc / "base.py", "prime_rl.configs.base")
        self.lcfg = load_module_file(cfgsrc / "components/trainer/loss.py", "_unitprobe_prime_losscfg")
        assert base.__file__.startswith(str(R))

        # --- orchestrator
        ons = {"np": np, "vf": NS(Trace=_VfTrace), "Iterable": typing.Iterable, "TYPE_CHECKING": False,
               "ADVANTAGE_KEY": self.credit.ADVANTAGE_KEY, "RL_WEIGHT_KEY": self.credit.RL_WEIGHT_KEY,
               "SHAPED_REWARD_KEY": self.credit.SHAPED_REWARD_KEY, "advantage_values": self.credit.advantage_values}
        extract_functions(src / "orchestrator/algo/base.py",
                          ["has_sampled_tokens", "iter_trainable_traces", "is_solved_all", "is_solved_none"], ons)
        extract_functions(src / "orchestrator/algo/routing.py",
                          ["assign_advantage", "assign_reward_advantage", "assign_rl_weight"], ons)
        ons.update(CostLengthPenaltyConfig=type("CostLengthPenaltyConfig", (), {}),
                   LinearSubagentLengthPenaltyConfig=type("LinearSubagentLengthPenaltyConfig", (), {}))
        self.score_group, *self.sg_lines = extract_method(src / "orchestrator/algo/grpo.py",
                                                          "GRPOAlgorithm.score_group", ons)
        self.ons = ons
        self.filter_code, *self.filter_lines = extract_block(
            src / "orchestrator/train_sink.py", "TrainSink._process_group",
            "survivors = [trace for _, trace in iter_trainable_traces(group)]",
            "await env.algorithm.score_group(group)", allow_await=True)
        self.stream_code, *self.stream_lines = extract_block(
            src / "transports/payload.py", "build_sample", "def stream(values", "if advantages is not None:")

        # --- trainer
        tns = {"torch": torch, "Tensor": torch.Tensor, "dataclass": dataclass, "field": field,
               "Any": typing.Any, "Callable": typing.Callable, "Protocol": typing.Protocol}
        from beartype import beartype as typechecker
        from jaxtyping import Bool, Float, Int, jaxtyped

        tns.update(typechecker=typechecker, jaxtyped=jaxtyped, Bool=Bool, Float=Float, Int=Int,
                   IPOLossConfig=self.lcfg.IPOLossConfig, IcePopLossConfig=self.lcfg.IcePopLossConfig,
                   CustomLossConfig=self.lcfg.CustomLossConfig, LossConfig=self.lcfg.LossConfig,
                   TokenSupport=typing.Any)
        extract_functions(src / "trainer/rl/loss.py",
                          ["LossInputs", "LossOutputs", "Loss", "LossFn", "_safe_mean", "_mismatch_kl_from_log_ratio",
                           "_capped_importance_ratio", "_importance_ratio_metrics", "IPOLoss", "IcePopLoss",
                           "ref_kl_loss_fn", "ce_loss_fn", "setup_rl_loss_fn", "compute_loss"], tns)
        self.tns = tns
        self.scale_code, *self.scale_lines = extract_statements(
            src / "trainer/rl/train.py", "train.forward_backward", "local_rl_scale = 0.0",
            "rl_scale, ce_scale, ref_kl_scale = (scale / max_scale")

    # ------------------------------------------------------------------ main
    def _loss_cfg(self, mode):
        return self.lcfg.IPOLossConfig() if mode.config["loss"] == "ipo" else self.lcfg.IcePopLossConfig()

    def loss(self, mode: Mode, batch: Batch, lps, runtime: dict) -> torch.Tensor:
        c = mode.config
        rows = batch.rows
        # one trace per episode; branches = its rows
        ep_rows: dict[int, list[int]] = {}
        for i, r in enumerate(rows):
            ep_rows.setdefault(r.episode, []).append(i)
        traces = {}
        for ep, idx in ep_rows.items():
            tt = int(sum(int(rows[i].mask.sum()) for i in idx))
            traces[ep] = NS(id=f"t{ep}", reward=float(rows[idx[0]].reward), trainable_tokens=tt,
                            has_sampled_tokens=tt > 0, info={}, has_error=False, is_dropped=False,
                            agent=NS(trainable=True), num_turns=len(idx), branch_advantages={})
        groups: dict[int, list[int]] = {}
        for ep, idx in ep_rows.items():
            groups.setdefault(rows[idx[0]].group, []).append(ep)

        algo_cfg = NS(length_penalty=None, length_weighted_baseline=bool(c.get("lwb")),
                      loss_aggregation=c["agg"])
        algo = NS(length_penalty=None, length_weighted_baseline=algo_cfg.length_weighted_baseline,
                  loss_aggregation=algo_cfg.loss_aggregation, skip_solved_all_and_none=True)
        algo.score_group = lambda episodes: self.score_group(algo, episodes)
        kept_eps = set()
        for g, eps in groups.items():
            group = [NS(ok=True, traces=[traces[ep]]) for ep in eps]
            ns = dict(self.ons, group=group, env=NS(algorithm=algo))
            asyncio.run(eval(self.filter_code, ns))  # top-level-await code object -> coroutine
            if ns["survivors"] and ns["skipped_outcome"] is None:
                kept_eps.update(eps)

        # training samples (one per branch = row) of kept traces
        samples = []
        for ep in kept_eps:
            tr = traces[ep]
            advantage = self.credit.trace_advantage(tr)
            rl_weight = self.credit.trace_rl_weight(tr)
            for i in ep_rows[ep]:
                r = rows[i]
                n = r.T
                m = r.mask.bool().numpy().copy()
                sns = {"np": np, "n": n, "mask": m, "sampled": m.copy(),
                       "body": NS(rl_weights=None, ce_weights=None, ref_kl_weights=None, advantages=None),
                       "ref": NS(rl_weight=rl_weight, advantage=advantage)}
                exec(self.stream_code, sns)
                adv, rlw = sns["advantages"], sns["rl_weights"]
                if adv is None:  # trace credited with nothing -> sample has no rl tokens
                    continue
                samples.append(dict(i=i, adv=torch.from_numpy(adv).to(torch.float64), mask=torch.from_numpy(m),
                                    rlw=None if rlw is None else torch.from_numpy(rlw).to(torch.float64)))
        if not samples:
            return sum(lp.sum() * 0.0 for lp in lps)

        dp = runtime.get("dp_size", 1)
        mbs_all = []
        for shard in contiguous_shards(len(samples), dp):
            mbs_all.append([mb for mb in chunks(shard, runtime.get("micro_batch_size")) if mb])

        def mb_dict(mb):
            ss = [samples[k] for k in mb]
            mask = torch.cat([s["mask"] for s in ss])
            if all(s["rlw"] is None for s in ss):
                rlw = None
            else:
                rlw = torch.cat([s["rlw"] if s["rlw"] is not None else s["mask"].to(torch.float64) for s in ss])
            return {"loss_mask": mask, "rl_weights": rlw, "ce_weights": None, "ref_kl_weights": None}

        # global normaliser (all ranks' micro-batches == all-reduce SUM of per-rank sums)
        sc = {"torch": _TorchCPU(), "micro_batches": [mb_dict(mb) for rk in mbs_all for mb in rk],
              "dist": NS(all_reduce=lambda *a, **k: None, ReduceOp=NS(SUM=None)), "dp_cp_group": None,
              "parallel_dims": NS(fsdp_gradient_divide_factor=dp)}
        exec(self.scale_code, sc)
        rl_loss_fn = self.tns["setup_rl_loss_fn"](self._loss_cfg(mode))

        total = 0.0
        for rk in mbs_all:
            for mb in rk:
                ss = [samples[k] for k in mb]
                rlw = [s["rlw"] for s in ss]
                loss, _ = self.tns["compute_loss"](
                    trainer_logprobs=[lps[s["i"]] for s in ss],
                    inference_logprobs=[rows[s["i"]].logp_rollout for s in ss],
                    ref_logprobs=None,
                    advantages=[s["adv"] for s in ss],
                    loss_mask=[s["mask"] for s in ss],
                    rl_weights=None if all(w is None for w in rlw) else
                    [w if w is not None else s["mask"].to(torch.float64) for w, s in zip(rlw, ss)],
                    ce_weights=None, ref_kl_weights=None, rl_loss_fn=rl_loss_fn,
                    rl_scale=sc["rl_scale"], ce_scale=sc["ce_scale"], ref_kl_scale=sc["ref_kl_scale"],
                )
                total = total + loss / dp  # FSDP reduce-scatter averages over ranks
        return total * sc["grad_scale"]  # grads *= fsdp_gradient_divide_factor / max_scale
