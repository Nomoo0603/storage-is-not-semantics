"""Matrix runner: adapters × modes × relations × probe points -> results JSON."""

from __future__ import annotations

import json
import math
import time
import traceback
from dataclasses import asdict, dataclass

import torch

from .batch import DEFAULT_POINTS, Batch, ProbePoint, credit, make_batch
from .relations import DEFAULT_RUNTIME, REGISTRY, Relation

RTOL = 1e-5  # relative to max |c|; framework paths cast to float32 (≈6e-8 ulp)


def base_batches() -> list[Batch]:
    """Three base batches: binary rewards, continuous rewards, and one with interior
    masked (tool) tokens.  A relation passes only if it holds on all three."""
    return [
        make_batch(n_groups=3, group_size=4, len_range=(3, 9), seed=0, reward_kind="binary"),
        make_batch(n_groups=2, group_size=5, len_range=(2, 12), seed=1, reward_kind="continuous"),
        make_batch(n_groups=3, group_size=4, len_range=(4, 10), seed=2, reward_kind="binary", tool_frac=0.25),
    ]


def compare(c1: dict, c2: dict, expect: str, compare_on: str = "union") -> dict:
    k1 = {k for k in c1 if isinstance(k, int) and k >= 0}
    k2 = {k for k in c2 if isinstance(k, int) and k >= 0}
    keys = sorted(k1 | k2) if compare_on == "union" else sorted(k1)
    v1 = torch.tensor([c1.get(k, 0.0) for k in keys], dtype=torch.float64)
    v2 = torch.tensor([c2.get(k, 0.0) for k in keys], dtype=torch.float64)
    leak = float(c2.get(-1, 0.0))
    if not (torch.isfinite(v1).all() and torch.isfinite(v2).all()):
        return {"ok": False, "err": float("nan"), "k": None, "nonfinite": True, "leak": leak}
    scale = float(v1.abs().max()) if len(v1) else 0.0
    if scale == 0.0:
        err = float(v2.abs().max()) if len(v2) else 0.0
        return {"ok": err == 0.0 and leak == 0.0, "err": err, "k": None, "zero_base": True, "leak": leak}
    if expect == "equal":
        err = float((v2 - v1).abs().max()) / scale
        k = float(v1 @ v2 / (v1 @ v1))
        ok = err <= RTOL and leak == 0.0
        if not ok and leak == 0.0:
            perr = float((v2 - k * v1).abs().max()) / scale
            if k > 0 and perr <= RTOL:
                return {"ok": False, "scale_only": True, "err": err, "k": k, "leak": leak}
    elif expect == "proportional":
        k = float(v1 @ v2 / (v1 @ v1))
        err = float((v2 - k * v1).abs().max()) / scale
        ok = k > 0 and err <= RTOL and leak == 0.0
    else:
        raise ValueError(expect)
    return {"ok": ok, "err": err, "k": k, "leak": leak}


@dataclass
class Cell:
    adapter: str
    commit: str
    mode: str
    relation: str
    point: str
    status: str  # pass | fail | na | error
    err: float | None = None
    k: float | None = None
    detail: str = ""


def run_cell(adapter, mode, rel: Relation, point: ProbePoint, batches=None) -> Cell:
    batches = batches or base_batches()
    worst = {"ok": True, "err": 0.0, "k": None}
    try:
        for b in batches:
            b2, rt2 = rel.transform(b, dict(DEFAULT_RUNTIME))
            reason = adapter.supports(rt2) if hasattr(adapter, "supports") else None
            if reason:
                return Cell(adapter.name, adapter.commit[:10], mode.name, rel.id, point.name, "na", detail=reason)
            f1 = lambda bb, lps: adapter.loss(mode, bb, lps, dict(DEFAULT_RUNTIME))
            f2 = lambda bb, lps: adapter.loss(mode, bb, lps, rt2)
            c1 = credit(f1, b, point)
            c2 = credit(f2, b2, point)
            r = compare(c1, c2, rel.expect, rel.compare_on)
            if not r["ok"] or (r["err"] or 0) > (worst["err"] or 0) or math.isnan(r["err"] or 0):
                if worst["ok"] or not r["ok"]:
                    worst = r
            if not r["ok"]:
                break
        status = "pass" if worst["ok"] else ("scale" if worst.get("scale_only") else "fail")
        detail = "non-finite gradient" if worst.get("nonfinite") else ("credit on padding" if worst.get("leak") else "")
        return Cell(adapter.name, adapter.commit[:10], mode.name, rel.id, point.name, status,
                    worst.get("err"), worst.get("k"), detail)
    except NotImplementedError as e:
        if str(e).startswith("N/A"):
            return Cell(adapter.name, adapter.commit[:10], mode.name, rel.id, point.name, "na", detail=str(e)[5:])
        return Cell(adapter.name, adapter.commit[:10], mode.name, rel.id, point.name, "error",
                    detail=f"NotImplementedError: {e}")
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc(limit=3)
        return Cell(adapter.name, adapter.commit[:10], mode.name, rel.id, point.name, "error",
                    detail=f"{type(e).__name__}: {str(e)[:200]}")


def run_matrix(adapters, relations=None, points=DEFAULT_POINTS, modes=None, out=None, verbose=True):
    relations = relations or list(REGISTRY.values())
    cells = []
    t0 = time.time()
    sym = {"pass": ".", "scale": "s", "fail": "X", "na": "-", "error": "E"}
    for ad in adapters:
        ad.ensure_loaded()
        for mname, mode in ad.modes.items():
            if modes and mname not in modes:
                continue
            line = []
            for rel in relations:
                row = []
                for p in points:
                    c = run_cell(ad, mode, rel, p)
                    cells.append(c)
                    row.append(c)
                line.append(rel.id[1:] + "".join(sym[c.status] for c in row))
                bad = [c for c in row if c.status in ("fail", "error")]
                if verbose and bad:
                    c = bad[0]
                    print(f"    {ad.name} {mname} {rel.id} {c.point}: {c.status} "
                          f"err={c.err if c.err is None else f'{c.err:.2e}'} k={c.k} {c.detail}")
            if verbose:
                print(f"  {ad.name:8s} {mname:16s} " + " ".join(line))
        if verbose:
            print(f"[{ad.name}] done in {time.time()-t0:.1f}s")
    if out:
        with open(out, "w") as f:
            json.dump([asdict(c) for c in cells], f, indent=1)
    return cells
