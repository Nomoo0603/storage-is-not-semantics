"""E7 rollouts: GPT-2 (124M, bf16 sampler) plays E4's secret-number game. Complete GRPO groups.

  .venv/bin/python experiments/e7_batch_scaling/collect.py <pool> <n_groups> [mode] [workers]

Pools are independent: each has its own seed base, and every group draws its secret i.i.d.
uniform on 1..10 from a per-group seed, so groups are i.i.d. draws from one task distribution
(E4 cycled secrets deterministically instead). Output: data/<pool>.jsonl, one episode per line,
resumable. The game, sampler and temperature are E4's (experiments/e4_gpt2_replay/game.py).
"""
from __future__ import annotations

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "e4_gpt2_replay"))
import game  # noqa: E402

PER_GROUP = 8
SEED_BASE = {"pilot": 31, "drift": 37, "confA": 41, "confB": 43, "confC": 47, "online": 53}
_M = _T = None


def secret_of(pool, g):
    return 1 + int(torch.randint(0, 10, (1,), generator=torch.Generator().manual_seed(SEED_BASE[pool] * 10_000_019 + g)))


def _init():
    global _M, _T
    torch.set_num_threads(1)
    _T, m = game.load()
    _M = m.to(torch.bfloat16)


def _one(args):
    pool, mode, g, i = args
    seed = SEED_BASE[pool] * 100_000_000 + g * 100 + i
    gen = torch.Generator().manual_seed(seed)
    t = time.time()
    s = secret_of(pool, g)
    ep = game.rollout(_M, _T, s, g, mode, gen)
    return {"pool": pool, "mode": mode, "group": g, "idx": i, "seed": seed, "secret": ep.secret, "reward": ep.reward,
            "turns": [t_.__dict__ for t_ in ep.turns], "secs": time.time() - t,
            "sampler": "gpt2 bf16, temperature %.2f" % game.TEMPERATURE}


if __name__ == "__main__":
    pool, n_groups = sys.argv[1], int(sys.argv[2])
    mode = sys.argv[3] if len(sys.argv) > 3 else "full"
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    out = HERE / "data" / f"{pool}.jsonl"
    done = set()
    if out.exists():
        good = []
        for l in out.read_text().splitlines():
            try:
                r = json.loads(l)
            except json.JSONDecodeError:  # half-written line from a machine restart: dropped, redone
                continue
            assert r["mode"] == mode and r["pool"] == pool
            done.add((r["group"], r["idx"]))
            good.append(l)
        out.write_text("".join(x + "\n" for x in good))
    todo = [(pool, mode, g, i) for g in range(n_groups) for i in range(PER_GROUP) if (g, i) not in done]
    t0 = time.time()
    with Pool(workers, initializer=_init) as p, out.open("a") as f:
        for n, r in enumerate(p.imap(_one, todo, chunksize=1)):
            f.write(json.dumps(r) + "\n")
            f.flush()
            if n % 64 == 0:
                print(f"{pool}: {n + 1}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"{pool}: done {len(todo)} episodes in {time.time() - t0:.0f}s", flush=True)
