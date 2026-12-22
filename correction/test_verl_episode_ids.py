"""The episode-id producer added to the local verl patch (verl/trainer/ppo/v1/utils.py,
episode_ids_from_trajectory_keys), end to end on CPU up to the loss:

  TransferQueue trajectory keys {uid}_{session_id}_{index}  (one row per session output)
    -> episode_index / episode_num_rows per row             (the producer)
    -> verl's compute_episode_log_ratio over turn rows      (the patched statistic)
    == the mean log-ratio of the joined episode             (what GSPO intends)

  .venv/bin/python -m pytest -q correction/test_verl_episode_ids.py

It does not run verl's distributed trainer: TransferQueue, the actor worker's mini-batch and
micro-batch split, and Ray are not exercised (see correction/README.md, "remaining limitation").
"""
from __future__ import annotations

import ast
import importlib.util
import os
import random
import types
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
PATCHED = Path(os.environ.get("VERL_PATCHED", REPO.parent / "fw_hist" / "verl-correction"))
HEAVY = ("ray", "vllm", "sglang", "megatron", "transformer_engine", "flash_attn", "liger_kernel", "peft",
         "wandb", "swanlab", "mlflow", "deepspeed", "apex", "torchdata", "datasets", "transformers",
         "accelerate", "qwen_vl_utils", "pylatexenc", "math_verify", "transfer_queue")


@pytest.fixture(scope="module")
def verl():
    if not PATCHED.exists():
        pytest.skip("patched verl worktree not present")
    from unitprobe.loader import import_framework
    ca = import_framework(PATCHED, "verl.trainer.ppo.core_algos", stubs=HEAVY, clear_prefix="verl")
    # The verl.trainer.ppo.v1 package calls ray.remote at import time. tq_schema has no imports, so it is
    # loaded from its file; the producer is compiled from its exact source in utils.py (AST extraction).
    spec = importlib.util.spec_from_file_location("tq_schema", PATCHED / "verl/trainer/ppo/v1/tq_schema.py")
    tq_schema = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tq_schema)
    src = (PATCHED / "verl/trainer/ppo/v1/utils.py").read_text()
    node = next(n for n in ast.parse(src).body
                if isinstance(n, ast.FunctionDef) and n.name == "episode_ids_from_trajectory_keys")
    ns = {"torch": torch, "tq_schema": tq_schema}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "verl/trainer/ppo/v1/utils.py", "exec"), ns)
    return ca, types.SimpleNamespace(episode_ids_from_trajectory_keys=ns["episode_ids_from_trajectory_keys"])


def test_producer_ids_and_counts(verl):
    _, v1u = verl
    keys = ["a_0_0", "a_0_1", "a_1_0", "b_0_0", "a_0_2", "b_0_1", "a_1_1"]
    idx, n = v1u.episode_ids_from_trajectory_keys(keys)
    assert idx.dtype == torch.int64 and n.dtype == torch.int64
    assert idx.tolist() == [0, 0, 1, 2, 0, 2, 1]
    assert n.tolist() == [3, 3, 2, 2, 3, 2, 2]


@pytest.mark.parametrize("seed", range(5))
def test_rows_to_episode_statistic(verl, seed):
    """Random sessions with 1-5 outputs each, rows shuffled: the patched statistic over rows that
    carry the produced ids equals each joined episode's mean log-ratio (fp64, to 1e-12)."""
    ca, v1u = verl
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    rows = []  # (key, logp, old)
    joined = {}
    for uid in ["p0", "p1", "p2"]:
        for sid in range(rng.randint(1, 4)):
            lp_all, old_all = [], []
            for j in range(rng.randint(1, 5)):
                L = rng.randint(1, 12)
                lp = -torch.rand(L, generator=g, dtype=torch.float64) * 3
                old = lp + torch.randn(L, generator=g, dtype=torch.float64) * 1e-3
                rows.append((f"{uid}_{sid}_{j}", lp, old))
                lp_all.append(lp)
                old_all.append(old)
            joined[f"{uid}_{sid}"] = float((torch.cat(lp_all) - torch.cat(old_all)).mean())
    rng.shuffle(rows)
    keys = [k for k, _, _ in rows]
    idx, n = v1u.episode_ids_from_trajectory_keys(keys)
    T = max(len(lp) for _, lp, _ in rows)
    LP = torch.zeros(len(rows), T, dtype=torch.float64)
    OLD = torch.zeros(len(rows), T, dtype=torch.float64)
    M = torch.zeros(len(rows), T, dtype=torch.float64)
    for r, (_, lp, old) in enumerate(rows):
        LP[r, : len(lp)] = lp
        OLD[r, : len(lp)] = old
        M[r, : len(lp)] = 1
    got = ca.compute_episode_log_ratio(LP, OLD, M, idx, num_episodes=int(idx.max()) + 1, expected_num_rows=n)
    for r, k in enumerate(keys):
        sess = "_".join(k.split("_")[:2])
        assert abs(float(got[r]) - joined[sess]) < 1e-12
    # a row missing from the call (an episode with >= 2 rows split across micro-batches) is detected;
    # dropping the only row of a 1-row episode removes the episode, which is not a split
    multi = [r for r in range(len(rows)) if int(n[r]) >= 2]
    if multi:
        keep = torch.tensor([r for r in range(len(rows)) if r != multi[0]])
        with pytest.raises(ValueError):
            ca.compute_episode_log_ratio(LP[keep], OLD[keep], M[keep], idx[keep], num_episodes=int(idx.max()) + 1,
                                         expected_num_rows=n[keep])
