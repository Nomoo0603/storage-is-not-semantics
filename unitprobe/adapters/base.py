"""Framework adapter interface.

An adapter turns a framework-neutral ``Batch`` into the framework's *own* data structures,
runs the framework's real code path

    rewards -> advantages -> per-token loss -> reduction -> micro-batch / DP scaling

and returns one scalar ``L_eff`` whose gradient w.r.t. the per-row log-prob leaves equals
the gradient the optimizer would see for one optimizer step (sum over every micro-batch
and DP rank of what that rank back-propagates, divided the way the framework's
DDP/FSDP/Megatron all-reduce divides).

Everything an adapter emulates rather than imports must be listed in ``STUBS``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from ..batch import Batch
from ..loader import FW_DIR, git_head


@dataclass
class Mode:
    name: str
    config: dict
    description: str = ""


class Adapter:
    name: str = "?"
    repo_dir: str = "?"
    STUBS: tuple[str, ...] = ()
    # which execution-layout features the adapter can emulate faithfully from real code
    capabilities: frozenset = frozenset()
    # True if the framework has a native notion of one rollout spanning several rows
    native_multirow: bool = False

    def __init__(self):
        self.root = FW_DIR / self.repo_dir
        self.commit = git_head(self.root)
        self.modes: dict[str, Mode] = {}
        self._loaded = False

    def ensure_loaded(self):
        if not self._loaded:
            self.load()
            self._loaded = True

    # --- to implement
    def load(self):  # import the real code
        raise NotImplementedError

    def loss(self, mode: Mode, batch: Batch, lps: list[torch.Tensor], runtime: dict) -> torch.Tensor:
        raise NotImplementedError

    def supports(self, runtime: dict) -> str | None:
        """Return None if ``runtime`` can be emulated, else a reason string (-> N/A cell)."""
        if runtime.get("dp_size", 1) != 1 and "dp" not in self.capabilities:
            return "DP sharding not emulated for this adapter"
        if runtime.get("micro_batch_size") is not None and "microbatch" not in self.capabilities:
            return "micro-batching not emulated for this adapter"
        return None


# ---------------------------------------------------------------- helpers shared by adapters


def ensure_single_rank_pg():
    """A *real* torch.distributed gloo group of world size 1 (all-reduce is the identity),
    for framework code that unconditionally calls collectives."""
    import os
    import torch.distributed as dist

    if dist.is_available() and not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
        dist.init_process_group("gloo", rank=0, world_size=1)


def pad_stack(seqs: list[torch.Tensor], value=0.0, width: int | None = None) -> torch.Tensor:
    """Right-pad a list of 1-D tensors into [B, W] (keeps autograd)."""
    W = width or max((s.numel() for s in seqs), default=0)
    out = []
    for s in seqs:
        n = W - s.numel()
        if n:
            s = torch.cat([s, torch.full((n,), value, dtype=s.dtype)])
        out.append(s)
    return torch.stack(out) if out else torch.zeros(0, W)


def contiguous_shards(n: int, k: int) -> list[list[int]]:
    """Split range(n) into k contiguous, nearly equal shards (DistributedSampler-like
    chunking used by most trainers after the batch is built)."""
    base, extra = divmod(n, k)
    out, s = [], 0
    for i in range(k):
        e = s + base + (1 if i < extra else 0)
        out.append(list(range(s, e)))
        s = e
    return out


def chunks(idx: list[int], size: int | None) -> list[list[int]]:
    if size is None:
        return [idx]
    return [idx[i : i + size] for i in range(0, len(idx), size)]
