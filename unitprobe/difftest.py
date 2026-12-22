"""Randomised differential + metamorphic search with shrinking (frozen before the benchmark).

A *system under test* (SUT) is one training-step loss path, e.g. a framework function at one
git commit, exposed as ``loss(batch, lps, runtime) -> L_eff`` exactly like an Adapter mode.
The SUT *declares* its intended objective; nothing here knows any specific bug:

  * ``reference``: a spec for unitprobe.spec.reference_loss (the differential oracle), or None
  * ``applies``:   the relation ids that are invariances of the declared objective
  * ``multirow``:  whether the SUT accepts one episode spread over several rows

Arms differ only in which axes the search may vary (see BET.md):

  A0   on-policy, canonical layout, reference only        ("status-quo unit test")
  A1   off-policy, canonical layout, reference only       ("polgrad-style")
  A2   A1 + on-policy points + layout relations
  A3   A2 + accounting-unit relations + group/reward relations
  A3on A3 restricted to the on-policy point

Detection = some oracle returns ``fail`` (credit mismatch > RTOL that is not a pure positive
rescaling).  ``scale`` results are recorded separately.  After the first detection the
counterexample is shrunk greedily; the same oracle must keep failing.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import torch

from .batch import DTYPE, Batch, ProbePoint, credit, make_batch
from .relations import REGISTRY
from .runner import compare
from .spec import reference_loss

LAYOUT = ("R01", "R02", "R03", "R04", "R05", "R12", "R13", "R14")
ACCOUNTING = ("R15", "R16", "R17", "R18")
GROUP_REWARD = ("R06", "R07", "R08", "R09", "R10", "R11")

ARMS = {
    "A0": dict(sigmas=(0.0,), relations=(), ref=True),
    "A1": dict(sigmas=(0.05, 0.3), relations=(), ref=True),
    "A2": dict(sigmas=(0.0, 0.05, 0.3), relations=LAYOUT, ref=True),
    "A3": dict(sigmas=(0.0, 0.05, 0.3), relations=LAYOUT + ACCOUNTING + GROUP_REWARD, ref=True),
    "A3on": dict(sigmas=(0.0,), relations=LAYOUT + ACCOUNTING + GROUP_REWARD, ref=True),
}
CANONICAL = {"dp_size": 1, "micro_batch_size": None}
N_TRIALS = 60


@dataclass
class SUT:
    name: str
    loss: Callable  # (batch, lps, runtime) -> scalar tensor
    reference: dict | None
    applies: tuple
    multirow: bool = False
    supports: Callable = lambda rt: None  # runtime -> None | reason
    domain: dict = field(default_factory=dict)  # generator constraints, e.g. {"min_group": 2}


# ---------------------------------------------------------------- generator


def random_trial(t: int, arm: dict, sut: SUT, seed: int = 0):
    rng = random.Random(1_000_003 * seed + t)
    d = sut.domain
    n_groups = rng.randint(1, d.get("max_groups", 3))
    gs = rng.randint(d.get("min_group", 2), d.get("max_group", 4))
    lo = rng.randint(1, 3)
    hi = rng.randint(lo, d.get("max_len", 6))
    kind = rng.choice(d.get("reward_kinds", ("binary", "continuous")))
    tool = rng.choice(d.get("tool_fracs", (0.0, 0.3)))
    b = make_batch(n_groups=n_groups, group_size=gs, len_range=(lo, hi), seed=rng.randrange(1 << 30),
                   reward_kind=kind, tool_frac=tool)
    sigma = rng.choice(arm["sigmas"])
    point = ProbePoint(f"s{sigma}", sigma=sigma, seed=rng.randrange(1 << 20))
    return b, point


# ---------------------------------------------------------------- oracles


def _status(r):
    return "pass" if r["ok"] else ("scale" if r.get("scale_only") else "fail")


def oracle_ids(arm: dict, sut: SUT) -> list[str]:
    ids = ["ref"] if (arm["ref"] and sut.reference is not None) else []
    for rid in arm["relations"]:
        if rid not in sut.applies:
            continue
        if rid in ACCOUNTING and not sut.multirow:
            continue
        ids.append(rid)
    return ids


def check(oid: str, sut: SUT, b: Batch, point: ProbePoint) -> dict:
    """Run one oracle on one source batch; returns {status, err, k} or {status:'na'}."""
    f0 = lambda bb, lps: sut.loss(bb, lps, dict(CANONICAL))
    try:
        if oid == "ref":
            c1 = credit(reference_loss(sut.reference), b, point)
            c2 = credit(f0, b, point)
            r = compare(c1, c2, "equal")
        else:
            rel = REGISTRY[oid]
            b2, rt2 = rel.transform(b, dict(CANONICAL))
            why = sut.supports(rt2)
            if why:
                return {"status": "na", "detail": why}
            f2 = lambda bb, lps: sut.loss(bb, lps, rt2)
            c1 = credit(f0, b, point)
            c2 = credit(f2, b2, point)
            r = compare(c1, c2, rel.expect, rel.compare_on)
    except NotImplementedError as e:
        if str(e).startswith("N/A"):
            return {"status": "na", "detail": str(e)}
        return {"status": "error", "detail": f"NotImplementedError: {e}"}
    except Exception as e:  # noqa: BLE001
        return {"status": "error", "detail": f"{type(e).__name__}: {str(e)[:160]}"}
    return {"status": _status(r), "err": r.get("err"), "k": r.get("k"),
            "nonfinite": bool(r.get("nonfinite")), "leak": r.get("leak", 0.0)}


# ---------------------------------------------------------------- shrinker


def _rebuild(b: Batch, rows) -> Batch:
    nb = b.clone()
    nb.rows = [r for r in rows]
    groups = {}
    for r in nb.rows:
        groups.setdefault(r.group, set()).add(r.episode)
    nb.meta = dict(b.meta, n_groups=len(groups))
    sizes = {len(v) for v in groups.values()}
    if len(sizes) == 1:
        nb.meta["group_size"] = sizes.pop()
    return nb


def _candidates(b: Batch, point: ProbePoint, sut: SUT):
    """Smaller (batch, point) candidates, most aggressive first."""
    d = sut.domain
    min_group = d.get("min_group", 2)
    uniform = d.get("uniform_groups", True)
    groups = b.groups()
    if len(groups) > 1:
        for g in groups:
            yield _rebuild(b, [r for r in b.rows if r.group != g]), point
    by_group = {g: [] for g in groups}
    for r in b.rows:
        if r.episode not in by_group[r.group]:
            by_group[r.group].append(r.episode)
    if uniform:
        if all(len(v) > min_group for v in by_group.values()):
            drop = {v[-1] for v in by_group.values()}
            yield _rebuild(b, [r for r in b.rows if r.episode not in drop]), point
    else:
        for g, eps in by_group.items():
            if len(eps) > min_group:
                for e in eps:
                    yield _rebuild(b, [r for r in b.rows if r.episode != e]), point
    if point.sigma > 0:
        yield b, ProbePoint(point.name + "->0", sigma=0.0, seed=point.seed)
        if point.sigma > 0.05:
            yield b, ProbePoint(point.name + "->.05", sigma=0.05, seed=point.seed)
    for i, r in enumerate(b.rows):
        if (r.mask == 0).any() and r.T > 0:
            nb = b.clone()
            nb.rows[i].mask = torch.ones_like(nb.rows[i].mask)
            yield nb, point
    for i, r in enumerate(b.rows):
        if r.T > 1:
            nb = b.clone()
            q = nb.rows[i]
            for name in ("tok", "mask", "logp_old", "logp_ref", "logp_rollout"):
                setattr(q, name, getattr(q, name)[:-1].clone())
            if float(q.mask.sum()) > 0:
                yield nb, point
    if any(r.reward not in (0.0, 1.0) for r in b.rows):
        nb = b.clone()
        for q in nb.rows:
            q.reward = 1.0 if q.reward > 0.5 else 0.0
        yield nb, point


def shrink(oid: str, sut: SUT, b: Batch, point: ProbePoint, want: str, max_steps: int = 400):
    steps = 0
    improved = True
    while improved and steps < max_steps:
        improved = False
        for nb, np_ in _candidates(b, point, sut):
            steps += 1
            if check(oid, sut, nb, np_)["status"] == want:
                b, point = nb, np_
                improved = True
                break
            if steps >= max_steps:
                break
    return b, point, steps


def describe(b: Batch, point: ProbePoint) -> dict:
    return {
        "groups": len(b.groups()), "episodes": len(b.episodes()), "rows": len(b.rows),
        "tokens": int(sum(float(r.mask.sum()) for r in b.rows)),
        "positions": int(sum(r.T for r in b.rows)), "sigma": point.sigma,
        "rewards": [r.reward for r in b.rows], "row_lens": [r.T for r in b.rows],
        "masks": [r.mask.tolist() for r in b.rows],
    }


# ---------------------------------------------------------------- driver


def run_arm(sut: SUT, arm_name: str, n_trials: int = N_TRIALS, seed: int = 0, do_shrink=True) -> dict:
    arm = ARMS[arm_name]
    oids = oracle_ids(arm, sut)
    res = {"arm": arm_name, "oracles": oids, "trials": n_trials, "detections": 0, "scales": 0,
           "errors": 0, "first": None, "by_oracle": {o: {"fail": 0, "scale": 0, "na": 0, "error": 0}
                                                    for o in oids}, "shrunk": None, "error_examples": []}
    if not oids:
        res["note"] = "no applicable oracle"
        return res
    t0 = time.time()
    for t in range(n_trials):
        b, point = random_trial(t, arm, sut, seed)
        hit = None
        any_scale = False
        for oid in oids:
            r = check(oid, sut, b, point)
            st = r["status"]
            if st in res["by_oracle"][oid]:
                res["by_oracle"][oid][st] += 1
            if st == "error":
                res["errors"] += 1
                if len(res["error_examples"]) < 3:
                    res["error_examples"].append({"trial": t, "oracle": oid, "detail": r.get("detail")})
            if st == "scale":
                any_scale = True
            if st == "fail" and hit is None:
                hit = (oid, r)
        if hit:
            res["detections"] += 1
            if res["first"] is None:
                oid, r = hit
                res["first"] = {"trial": t, "oracle": oid, "sigma": point.sigma, "err": r.get("err"),
                                "k": r.get("k"), "nonfinite": r.get("nonfinite"), "before": describe(b, point)}
                if do_shrink:
                    sb, sp, steps = shrink(oid, sut, b, point, "fail")
                    final = check(oid, sut, sb, sp)
                    res["shrunk"] = dict(describe(sb, sp), oracle=oid, steps=steps, err=final.get("err"),
                                         k=final.get("k"))
        elif any_scale:
            res["scales"] += 1
    res["p_detect"] = res["detections"] / n_trials
    res["seconds"] = round(time.time() - t0, 2)
    return res


def run_sut(sut: SUT, arms=("A0", "A1", "A2", "A3", "A3on"), n_trials: int = N_TRIALS, seed: int = 0) -> dict:
    return {"sut": sut.name, "arms": {a: run_arm(sut, a, n_trials, seed) for a in arms}}


def summary_line(r: dict) -> str:
    parts = []
    for a, x in r["arms"].items():
        if x.get("note"):
            parts.append(f"{a}:-")
            continue
        s = f"{a}:{x['detections']}/{x['trials']}"
        if x["first"]:
            sh = x["shrunk"] or {}
            s += f"(t{x['first']['trial']},{x['first']['oracle']}"
            if sh:
                s += f"->{sh['tokens']}tok/{sh['episodes']}ep,σ{sh['sigma']}"
            s += ")"
        if x["errors"]:
            s += f"[E{x['errors']}]"
        parts.append(s)
    return f"{r['sut']:40s} " + "  ".join(parts)


def dump(results, path):
    with open(path, "w") as f:
        json.dump(results, f, indent=1, default=float)
