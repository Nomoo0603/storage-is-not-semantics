"""Collect E6 rollouts: Qwen2.5-0.5B-Instruct plays E4's secret-number game ("full" context).

  E6_SAMPLER_DTYPE=bf16 .venv/bin/python experiments/e6_qwen_replay/collect.py full [procs]

GROUPS x PER_GROUP episodes; group g has secret 1 + g % 10 (as in E4). Seeds are per episode,
so the number of worker processes does not change any episode. Output: data/<mode>.jsonl,
one episode per line, resumable.
"""
from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qgame  # noqa: E402

GROUPS, PER_GROUP = int(os.environ.get("E6_GROUPS", "16")), 8
DT = {"bf16": torch.bfloat16, "fp32": torch.float32}[os.environ.get("E6_SAMPLER_DTYPE", "bf16")]
_M = _T = None


def _init():
    global _M, _T
    torch.set_num_threads(1)
    _T, _M = qgame.load(DT)


def _one(args):
    mode, g, i = args
    seed = {"full": 11, "compact": 12}[mode] * 1_000_000 + g * 100 + i
    gen = torch.Generator().manual_seed(seed)
    t = time.time()
    ep = qgame.rollout(_M, _T, 1 + g % 10, g, mode, gen)
    return {"mode": mode, "group": g, "idx": i, "seed": seed, "secret": ep.secret, "reward": ep.reward,
            "turns": [t_.__dict__ for t_ in ep.turns], "secs": time.time() - t,
            "sampler": f"qwen2.5-0.5b-instruct {str(DT).split('.')[-1]}, temperature {qgame.TEMPERATURE:.2f}"}


if __name__ == "__main__":
    mode = sys.argv[1]
    out = HERE / "data" / f"{mode}.jsonl"
    out.parent.mkdir(exist_ok=True)
    done = set()
    if out.exists():
        for l in out.read_text().splitlines():
            r = json.loads(l)
            done.add((r["group"], r["idx"]))
    todo = [(mode, g, i) for g in range(GROUPS) for i in range(PER_GROUP) if (g, i) not in done]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2, initializer=_init) as pool, out.open("a") as f:
        for n, r in enumerate(pool.imap_unordered(_one, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 8 == 0:
                print(f"{n + 1}/{len(todo)} at {time.strftime('%H:%M:%S')}", flush=True)
