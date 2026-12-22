"""verl V1 multi-trajectory GRPO + sequence-level rollout rejection: does rejecting a
session's *final* output change the advantage of that session's *other* outputs?

Runs verl's real functions from the pinned checkout (CPU, float32 as verl uses):
  - verl/trainer/ppo/rollout_corr_helper.py::compute_rollout_correction_and_add_to_batch
  - verl/trainer/ppo/v1/utils.py::compute_advantage_for_multi_trajectories
in the order verl/trainer/ppo/v1/trainer_base.py calls them (step 2, then step 3).

Batch: one prompt uid, 4 sessions, 2 outputs per session (index 0 = earlier output,
index 1 = final output). Task reward sits on the last response token of the final output,
as GRPO in this path reads only final outputs. One output per case gets a large
rollout/old log-prob mismatch, so `seq_mean_k3` rejects exactly that output:
  case "final_rejected":   session 0's final output (index 1) is rejected
  case "earlier_rejected": session 0's earlier output (index 0) is rejected
  case "none_rejected":    no mismatch (control)

Usage: .venv/bin/python experiments/verl_multitraj_rs/repro.py [verl_root]
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unitprobe.loader import import_framework  # noqa: E402

import os  # noqa: E402
_FW = Path(os.environ.get("FW_DIR", Path(__file__).resolve().parents[3] / "fw"))  # same default as scripts/setup.sh
ROOT = sys.argv[1] if len(sys.argv) > 1 else str(_FW / "verl")
STUBS = ("transfer_queue",)  # imported by the package, never called here (loud stub)
utils = import_framework(ROOT, "verl.trainer.ppo.v1.utils", stubs=STUBS)
rch = import_framework(ROOT, "verl.trainer.ppo.rollout_corr_helper", stubs=STUBS)
proto = import_framework(ROOT, "verl.protocol", stubs=STUBS)
core = import_framework(ROOT, "verl.trainer.ppo.core_algos", stubs=STUBS)

L = 6  # response length (padded)
SESSIONS = 4
REWARDS = [1.0, 0.0, 1.0, 0.0]  # final-output task reward per session
LENS = {0: 4, 1: 5}  # live response tokens of output index 0 / 1


def build(reject: tuple[int, int] | None):
    keys, mask, rew, old, roll, uid = [], [], [], [], [], []
    g = torch.Generator().manual_seed(0)
    for s in range(SESSIONS):
        for idx in (0, 1):
            n = LENS[idx]
            m = torch.zeros(L)
            m[:n] = 1
            r = torch.zeros(L)
            if idx == 1:
                r[n - 1] = REWARDS[s]
            lp_old = -torch.rand(L, generator=g) - 0.5
            lp_roll = lp_old.clone()
            if reject == (s, idx):
                lp_roll = lp_old - 2.0  # large mismatch on this output only
            keys.append(f"p0_{s}_{idx}")
            mask.append(m)
            rew.append(r)
            old.append(lp_old)
            roll.append(lp_roll)
            uid.append("p0")
    data = proto.DataProto.from_dict(
        tensors={
            "response_mask": torch.stack(mask),
            "token_level_rewards": torch.stack(rew),
            "old_log_probs": torch.stack(old),
            "rollout_log_probs": torch.stack(roll),
        },
        non_tensors={"uid": np.array(uid, dtype=object)},
    )
    return keys, data


def run(case, reject):
    keys, data = build(reject)
    cfg = {"rollout_is": None, "rollout_rs": "seq_mean_k3", "rollout_rs_threshold": 0.1}
    data, _ = rch.compute_rollout_correction_and_add_to_batch(data, cfg)
    data = utils.compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=core.AdvantageEstimator.GRPO, num_repeat=1,
        norm_adv_by_std_in_grpo=True, config=None,
    )
    mask = data.batch["response_mask"]
    adv = data.batch["advantages"]
    print(f"== {case}  (rejected output: {reject})")
    print("   key      live_tokens_after_RS  advantage_on_live_tokens")
    for i, k in enumerate(keys):
        live = int(mask[i].sum())
        a = adv[i][mask[i] > 0]
        a_str = f"{a[0].item():+.6f}" if live else "(no live tokens)"
        same = "" if live == 0 or torch.allclose(a, a[0]) else "  NONCONSTANT"
        print(f"   {k:8s} {live:>20d}  {a_str}{same}")
    return {k: (int(mask[i].sum()), adv[i][mask[i] > 0].tolist()) for i, k in enumerate(keys)}


if __name__ == "__main__":
    import subprocess

    sha = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"# verl {sha}  torch {torch.__version__}")
    base = run("none_rejected", None)
    fin = run("final_rejected", (0, 1))
    ear = run("earlier_rejected", (0, 0))
    print("\n# session 0, the output that was NOT rejected:")
    print(f"   control           p0_0_0 adv = {base['p0_0_0'][1][0]:+.6f}, p0_0_1 adv = {base['p0_0_1'][1][0]:+.6f}")
    print(f"   final rejected    p0_0_0 adv = {fin['p0_0_0'][1][0]:+.6f}   (earlier output, still live)")
    print(f"   earlier rejected  p0_0_1 adv = {ear['p0_0_1'][1][0]:+.6f}   (final output, still live)")


def credit(case, reject):
    """Per-token dL/dlogpi from verl's real vanilla PPO loss (token-mean, on-policy point
    log_prob == old_log_prob), after verl's RS + multi-trajectory advantage, as the V1
    trainer feeds the actor (response_mask = RS-modified mask)."""
    from types import SimpleNamespace

    keys, data = build(reject)
    cfg = {"rollout_is": None, "rollout_rs": "seq_mean_k3", "rollout_rs_threshold": 0.1}
    data, _ = rch.compute_rollout_correction_and_add_to_batch(data, cfg)
    data = utils.compute_advantage_for_multi_trajectories(
        data, batch_keys=keys, adv_estimator=core.AdvantageEstimator.GRPO, num_repeat=1,
        norm_adv_by_std_in_grpo=True, config=None,
    )
    mask = data.batch["response_mask"]
    old = data.batch["old_log_probs"].double()
    lp = old.clone().requires_grad_(True)
    class _Cfg(SimpleNamespace):  # verl's ActorConfig supports both attribute and .get access
        def get(self, k, d=None):
            return getattr(self, k, d)

    acfg = _Cfg(
        clip_ratio=0.2, clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=3.0,
        global_batch_info={"dp_size": 1, "batch_num_tokens": int(mask.sum()), "global_batch_size": len(keys)},
    )
    loss, _ = core.compute_policy_loss_vanilla(
        old_log_prob=old, log_prob=lp, advantages=data.batch["advantages"].double(),
        response_mask=mask.double(), loss_agg_mode="token-mean", config=acfg,
    )
    loss.backward()
    g = lp.grad
    print(f"== credit {case}: sum of dL/dlogpi over live tokens per output")
    for i, k in enumerate(keys):
        print(f"   {k:8s} live={int(mask[i].sum())}  sum_credit={g[i][mask[i] > 0].sum().item():+.6e}")
    return {k: g[i][mask[i] > 0].sum().item() for i, k in enumerate(keys)}


if __name__ == "__main__":
    print()
    c0 = credit("none_rejected", None)
    c1 = credit("final_rejected", (0, 1))
    c2 = credit("earlier_rejected", (0, 0))
