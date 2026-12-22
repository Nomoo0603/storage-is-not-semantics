"""OpenRLHF df78645 "Fix model loading and align token loss aggregation" (2026-05-03).

HELD-OUT bug for rules v4 (benchmark/HELDOUT.md). Screened after v4 was frozen.

Sides:
- ``pre`` = df78645^
- ``post`` = df78645
- ``later`` = c5bebd1 (#1249, "Normalize token-level loss over the global
  gradient-accumulation batch"), the follow-up on the same code path. Used only under the
  kill rule's clause (a).

What changes on the actor path (static batch, ``--train.dynamic_batch_enable`` off, the
default at train_ppo_ray.py:359 @df78645):
- **pre:** ``PolicyLoss`` returns ``masked_mean(loss, action_mask)`` over the micro-batch
  (loss.py @df78645^).
- **post:** ``ppo_actor.py::training_step`` calls ``get_loss_batch_info`` per micro-batch:
  ``batch_num_tokens`` = the micro-batch's ``action_mask.sum()``, all-reduced over DP
  (utils/loss_utils.py:32-35 @df78645). ``PolicyLoss`` then returns
  ``aggregate_loss`` = sum / batch_num_tokens * dp_size (loss.py @df78645).
- **later:** ``iter_grad_accum_global_norm`` gives every micro-batch of an optimizer-step
  window the same normalizer: the window's tokens summed over the window and DP, divided by
  gas (utils/loss_utils.py @c5bebd1).

Intended objective: a token-weighted mean of the per-token PPO-clip loss over all response
tokens of one optimizer step, across DP ranks and GA micro-batches. Stated by the fix title
"align token loss aggregation", by aggregate_loss's docstring "verl-compatible
normalization", and explicitly by the #1249 message, which also states the 1/gas fact below.

DeepSpeed facts used by the glue, verified from source deepspeed==0.18.9 (OpenRLHF's pin,
requirements.txt @df78645; sdist sha256 ee4818dc...4c011):
- ``engine.backward(loss)`` defaults to ``scale_wrt_gas=True`` (runtime/engine.py:2590).
- Hooks registered on the engine's forward outputs (engine.py:2363-2365) divide the
  incoming gradient by ``gradient_accumulation_steps()`` (engine.py:2485-2488).
- DP all-reduce averages: multiplies by 1/dp_world_size (engine.py:3022-3026).
- OpenRLHF calls ``model.backward(loss)`` with no arguments
  (utils/deepspeed/deepspeed.py:177-181 @df78645).
- ZeRO-stage reduce paths were not read individually; they are assumed to average the same
  way.

SUT (hybrid):
- **Real code at each commit:**
  - ``PolicyLoss`` and ``masked_mean``, built as ppo_actor.py:76-88 builds them with the
    CLI defaults: eps 0.2/0.2, no dual clip, "ppo", no IS correction.
  - ``aggregate_loss`` (post, later); ``get_loss_batch_info`` (post);
    ``iter_grad_accum_global_norm`` and ``_optimizer_step_loss_norm`` (later).
- **DP collectives:** emulated in two passes over the ranks, so that the *real* functions
  decide what is counted.
  1. Record each rank's local value, by its per-rank call ordinal, which is how NCCL
     matches collectives.
  2. Replay the sum over ranks into the same call.
  If the ranks make different numbers of collective calls, a real run would hang. That is
  N/A.
- **Glue (same at every side):**
  - Reference GRPO advantages broadcast to tokens.
  - Contiguous DP shards; micro-batches of ``micro_batch_size`` rows, right-padded to the
    micro-batch's longest row.
  - DeepSpeed's 1/gas gradient scaling and the 1/dp gradient average.
- **Domain:** DeepSpeed's gas is one constant for all ranks. A layout whose DP shards hold
  different numbers of micro-batches cannot occur, so it is N/A (NotImplementedError).
"""

from __future__ import annotations

import typing
from types import SimpleNamespace

import torch

from benchmark.common import declare, export_commit
from unitprobe.adapters.base import chunks, contiguous_shards
from unitprobe.batch import DTYPE
from unitprobe.difftest import SUT
from unitprobe.loader import extract_functions
from unitprobe.spec import DEFAULT, _episodes, advantages as ref_adv

META = dict(
    id="openrlhf-df78645", repo="OpenRLHF", fix="df78645", pre="df78645^", post="df78645",
    later="c5bebd1",
    url="https://github.com/OpenRLHF/OpenRLHF/commit/df78645",
    what="actor token loss normalised per micro-batch (pre: masked_mean; post: micro-batch tokens "
         "all-reduced over DP only, not over the GA window)",
    objective_source="fix title; aggregate_loss docstring @df78645; #1249 (c5bebd1) message",
    class_known_at_design="yes (aggregation class: transformers GA, verl-5366)",
    test_added_by_fix="tests/test_loss_aggregation.py (145 lines) @df78645",
    held_out=True,
)
PATHS_PRE = ("openrlhf/models/loss.py", "openrlhf/models/utils.py")
PATHS = PATHS_PRE + ("openrlhf/utils/loss_utils.py",)
CLIP = 0.2
SPEC = dict(adv="grpo", std_unbiased=True, adv_eps=1e-6, pg="ppo_clip", clip_low=CLIP, clip_high=CLIP,
            agg="token_mean")


def resolve_root(side):
    sha = {"pre": META["pre"], "post": META["post"], "later": META["later"]}[side]
    root = export_commit(META["repo"], sha, PATHS_PRE if side == "pre" else PATHS)
    return root, (root / ".exported").read_text().strip()


class _Dist:
    """torch.distributed stand-in. Collectives are matched across ranks by per-rank call order."""

    class ReduceOp:
        SUM = "sum"

    def __init__(self, world):
        self.world, self.table, self.rec, self.rank, self.n = world, None, {}, 0, 0

    def is_available(self):
        return True

    def is_initialized(self):
        return True

    def get_world_size(self, group=None):
        return self.world

    def start(self, rank):
        self.rank, self.n = rank, 0

    def all_reduce(self, t, op=None, group=None):
        assert op in (None, self.ReduceOp.SUM)
        k = self.n
        self.n += 1
        if self.table is None:  # pass 1: record the local value
            self.rec.setdefault(self.rank, []).append(t.detach().clone())
        else:  # pass 2: replay the sum over ranks
            t.copy_(self.table[k])

    def finish_recording(self):
        counts = {len(v) for v in self.rec.values()}
        if len(counts) != 1 or len(self.rec) != self.world:
            raise NotImplementedError("N/A: ranks would make different numbers of collective calls")
        n = counts.pop()
        self.table = [sum(self.rec[r][k] for r in range(self.world)) for k in range(n)]


def make_sut(root, side):
    ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "Optional": typing.Optional,
          "Tuple": typing.Tuple, "List": typing.List, "Dict": typing.Dict, "Union": typing.Union}
    extract_functions(root / "openrlhf/models/utils.py", ["masked_mean"], ns)
    loss_names = ["PolicyLoss"] if side == "pre" else ["aggregate_loss", "PolicyLoss"]
    extract_functions(root / "openrlhf/models/loss.py", loss_names, ns)
    if side != "pre":
        lu_names = ["_get_dp_group", "get_loss_batch_info"]
        if side == "later":
            lu_names += ["_optimizer_step_loss_norm", "iter_grad_accum_global_norm"]
        extract_functions(root / "openrlhf/utils/loss_utils.py", lu_names, ns)
    policy_loss = ns["PolicyLoss"](clip_eps_low=CLIP, clip_eps_high=CLIP, dual_clip=None,
                                   policy_loss_type="ppo", enable_vllm_is_correction=False,
                                   vllm_is_truncated_threshold=None, vllm_is_correction_type="tis")
    strategy = SimpleNamespace()  # no ds_device_mesh -> _get_dp_group returns None (default group)

    def micro_tensors(batch, lps, A, mb):
        Tm = max(batch.rows[i].T for i in mb)
        lp, old, adv, m = [], [], [], []
        for i in mb:
            r = batch.rows[i]
            pad = Tm - r.T
            z = torch.zeros(pad, dtype=DTYPE)
            lp.append(torch.cat([lps[i], z]))
            old.append(torch.cat([r.logp_old, z]))
            mk = torch.cat([r.mask.to(DTYPE), z])
            m.append(mk)
            adv.append(float(A[r.episode]) * mk)
        return torch.stack(lp), torch.stack(old), torch.stack(adv), torch.stack(m)

    def loss(batch, lps, runtime):
        A = ref_adv(_episodes(batch, lps), dict(DEFAULT, **SPEC))
        dp = runtime.get("dp_size", 1)
        shards = contiguous_shards(len(batch.rows), dp)
        per_rank = [chunks(s, runtime.get("micro_batch_size")) if s else [] for s in shards]
        gas = {len(p) for p in per_rank}
        if len(gas) != 1 or 0 in gas:
            raise NotImplementedError("N/A: DP shards with unequal micro-batch counts (DeepSpeed gas is global)")
        gas = gas.pop()
        dist = _Dist(dp)
        ns["dist"] = dist

        def rank_infos(rank):
            """Per micro-batch normaliser kwargs for this rank, from the real code at the commit."""
            dist.start(rank)
            mbs = per_rank[rank]
            if side == "pre":
                return [{} for _ in mbs]
            masks = [micro_tensors(batch, lps, A, mb)[3] for mb in mbs]
            if side == "post":
                return [ns["get_loss_batch_info"](strategy, m) for m in masks]
            it = ns["iter_grad_accum_global_norm"](iter(masks), strategy, gas, lambda m: m)
            return [info for _, info in it]

        if side != "pre":
            for r in range(dp):  # pass 1: record
                rank_infos(r)
            dist.finish_recording()
        total = torch.zeros((), dtype=DTYPE)
        for r in range(dp):  # pass 2: replay, then compute the per-micro-batch losses
            infos = rank_infos(r)
            for mb, info in zip(per_rank[r], infos):
                lp, old, adv, m = micro_tensors(batch, lps, A, mb)
                out, _, _, _ = policy_loss(lp, old, adv, action_mask=m, rollout_log_probs=None, **info)
                total = total + out / gas  # DeepSpeed: grad / gas (engine.py:2485-2488)
        return total / dp  # DeepSpeed: DP gradient average (engine.py:3022-3026)

    return SUT(f"openrlhf-df78645@{side}", loss, SPEC,
               declare(SPEC, multirow=False, contiguous_groups=False), multirow=False)
