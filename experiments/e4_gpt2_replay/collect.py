"""Collect E4 rollouts: GPT-2 (124M) in bf16 (inference-engine-like) plays the secret-number game.

  .venv/bin/python experiments/e4_gpt2_replay/collect.py full
  .venv/bin/python experiments/e4_gpt2_replay/collect.py compact

32 groups x 8 episodes per dataset; group g has secret 1 + g % 10. One process per worker,
one thread each. Output: data/<mode>.jsonl (one episode per line), resumable.
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import game  # noqa: E402

GROUPS, PER_GROUP = 32, 8
_M = _T = None


def _init():
    global _M, _T
    torch.set_num_threads(1)
    _T, m = game.load()
    _M = m.to(torch.bfloat16)


def _one(args):
    mode, g, i = args
    seed = {"full": 1, "compact": 2}[mode] * 1_000_000 + g * 100 + i
    gen = torch.Generator().manual_seed(seed)
    t = time.time()
    ep = game.rollout(_M, _T, 1 + g % 10, g, mode, gen)
    return {"mode": mode, "group": g, "idx": i, "seed": seed, "secret": ep.secret, "reward": ep.reward,
            "turns": [t_.__dict__ for t_ in ep.turns], "secs": time.time() - t,
            "sampler": "gpt2 bf16, temperature %.2f" % game.TEMPERATURE}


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
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4, initializer=_init) as pool, out.open("a") as f:
        for n, r in enumerate(pool.imap_unordered(_one, todo)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 16 == 0:
                print(f"{n + 1}/{len(todo)}", flush=True)
