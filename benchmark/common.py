"""Shared machinery for the historical-bug benchmark.

Each bug module defines ``META`` (repo, pre/post commits, fix, intended objective with its
source) and ``make_sut(root: Path, side: str) -> SUT``. The SAME ``make_sut`` code runs at the
pre-fix and the post-fix commit (``root`` is a ``git archive`` export of that commit), so an
adapter cannot encode the bug without also flagging the fixed code.

Where only part of the training step changed in the fix, the SUT is a *hybrid*: the real code
of the changed function(s) at that commit, embedded in fixed glue (``glue_*`` below) that
supplies the rest of the step from the reference objective. The glue is identical at both
commits and is documented in each bug module.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import torch

from unitprobe.adapters.base import chunks, contiguous_shards
from unitprobe.batch import DTYPE, Batch
from unitprobe.loader import FW_DIR

HIST = Path(__file__).resolve().parents[2] / "fw_hist"


def export_commit(repo: str, sha: str, paths=()) -> Path:
    """``git archive`` of ``repo`` at ``sha`` into fw_hist/<repo>@<sha12> (cached)."""
    full = subprocess.check_output(["git", "-C", str(FW_DIR / repo), "rev-parse", sha], text=True).strip()
    out = HIST / f"{repo}@{full[:12]}"
    if not (out / ".exported").exists():
        out.mkdir(parents=True, exist_ok=True)
        arch = subprocess.run(["git", "-C", str(FW_DIR / repo), "archive", full, *paths],
                              check=True, capture_output=True).stdout
        subprocess.run(["tar", "-x", "-C", str(out)], input=arch, check=True)
        (out / ".exported").write_text(full + "\n")
    return out


# ------------------------------------------------------------------ declaration rules
# Written after reading exactly one fix diff (slime #2457), before any other; generic.


import os  # noqa: E402

RULES_VERSION = int(os.environ.get("UNITPROBE_RULES", "3"))
# 1 = as first written (before any run); 2 = R07 fix after false positive #1; 3 = R09/R11 fix
# after false positive #2; 4 = the v1 rules *unpatched*, then filtered mechanically by
# ``calibrate`` (drop every claimed relation that the declared reference objective itself
# violates on calibration trials). v4 was written after false positive #3 (LOG.md entry 11).


def declare(spec: dict, *, multirow: bool, contiguous_groups: bool, layout_invariant: bool = True,
            uniform_groups: bool = True) -> tuple:
    """Relations that are invariances of the declared objective ``spec`` (see relations.py)."""
    rv = 1 if RULES_VERSION >= 4 else RULES_VERSION  # v4 starts from the unpatched v1 rules
    adv = spec.get("adv", "grpo")
    eps = spec.get("adv_eps", 1e-6)
    agg = spec.get("agg", "token_mean")
    kl = bool(spec.get("kl")) and bool(spec.get("kl_coef"))
    pg = spec.get("pg", "ppo_clip")
    out = []
    if not contiguous_groups:
        out.append("R01")
    out.append("R02")
    if agg in ("token_mean", "token_sum") and pg != "gspo_seq":
        out.append("R03")
    out += ["R04", "R05", "R06"]
    # v2 (post hoc, after the SkyRL #1353 post-fix false positive, see benchmark/LOG.md):
    # duplicating rollouts rescales std-normalised advantages but not a KL-loss term, so R07
    # is only an invariance without a KL loss.
    if adv in ("grpo", "dr_grpo", "raw") and uniform_groups and (rv == 1 or not kl):
        out.append("R07")
    # v1-v3: nll (SFT) trains on every row, so a zero-advantage group is not inert (rule added
    # with spec "nll", before transformers-ga ran). v4 drops the hand exception: calibration decides.
    if not kl and (RULES_VERSION >= 4 or pg != "nll"):
        out.append("R08")
    # v3 (post hoc, after the prime-rl #2562 post-fix false positive): reward rescaling
    # rescales the advantage term only, so R09/R11 hold only without a KL loss.
    nokl3 = rv < 3 or not kl
    if adv == "grpo" and eps == 0 and nokl3:
        out.append("R09")
    if adv in ("grpo", "dr_grpo", "rloo", "batch_whiten"):
        out.append("R10")
    if (adv in ("dr_grpo", "rloo", "raw") or (adv == "grpo" and eps == 0)) and nokl3:
        out.append("R11")
    if layout_invariant:
        out += ["R12", "R13", "R14"]
    if multirow:
        out += ["R15", "R16", "R17"]
        if not contiguous_groups:
            out.append("R18")
    return tuple(out)


# ------------------------------------------------------------------ glue


def glue_token_loss(batch: Batch, lps, adv_per_row, runtime: dict, clip=(0.2, 0.2)):
    """PPO-clip per token with the *given* per-row advantages, global token-mean, summed
    over the runtime's DP shards and micro-batches with the global denominator (so the glue
    itself is layout-invariant). Used when only the advantage path is under test."""
    n_tok = sum(float(r.mask.sum()) for r in batch.rows) or 1.0
    total = torch.zeros((), dtype=DTYPE)
    for shard in contiguous_shards(len(batch.rows), runtime.get("dp_size", 1)):
        for mb in chunks(shard, runtime.get("micro_batch_size")):
            for i in mb:
                r = batch.rows[i]
                ratio = (lps[i] - r.logp_old).exp()
                a = float(adv_per_row[i])
                l = torch.maximum(-a * ratio, -a * ratio.clamp(1 - clip[0], 1 + clip[1]))
                total = total + (l * r.mask).sum() / n_tok
    return total


def glue_token_loss_pt(batch: Batch, lps, adv_rows, runtime: dict, clip=(0.2, 0.2), extra=None):
    """As ``glue_token_loss`` but with per-token advantages ``adv_rows[i]`` ([T_i] tensors).
    ``extra(i, lp_i)`` may return an additional per-token loss term (e.g. a KL loss) that is
    token-mean aggregated with the same global denominator."""
    n_tok = sum(float(r.mask.sum()) for r in batch.rows) or 1.0
    total = torch.zeros((), dtype=DTYPE)
    for shard in contiguous_shards(len(batch.rows), runtime.get("dp_size", 1)):
        for mb in chunks(shard, runtime.get("micro_batch_size")):
            for i in mb:
                r = batch.rows[i]
                ratio = (lps[i] - r.logp_old).exp()
                a = adv_rows[i].to(DTYPE)
                l = torch.maximum(-a * ratio, -a * ratio.clamp(1 - clip[0], 1 + clip[1]))
                if extra is not None:
                    l = l + extra(i, lps[i])
                total = total + (l * r.mask).sum() / n_tok
    return total


def ref_adv_rows(batch: Batch, lps, spec: dict):
    """Reference per-row advantage tensors (episode advantage broadcast to its rows)."""
    from unitprobe.spec import DEFAULT, _episodes, advantages
    A = advantages(_episodes(batch, lps), dict(DEFAULT, **spec))
    return [torch.full((r.T,), A[r.episode], dtype=DTYPE) for r in batch.rows]


# ------------------------------------------------------------------ v4 calibration

N_CAL = 300
CAL_SEED = 1  # the benchmark trials use seed 0; calibration never sees them


def calibrate(sut, n: int = N_CAL, seed: int = CAL_SEED, spec: dict | None = None):
    """Drop every claimed relation that the SUT's *declared reference objective* violates.

    A relation is an oracle only if it is an invariance of the declared objective. Instead
    of trusting a hand-written rule, run each claimed relation against
    ``spec.reference_loss(sut.reference)`` on ``n`` calibration trials, drawn with A3's
    generator and the SUT's own domain at a seed the benchmark never uses. Any ``fail`` or
    ``error`` drops the relation. Returns (kept, report). The SUT code is never called."""
    from unitprobe.difftest import ARMS, SUT, check, random_trial
    from unitprobe.spec import reference_loss
    spec = spec if spec is not None else sut.reference
    if spec is None:
        return tuple(sut.applies), {"note": "no reference: nothing to calibrate against"}
    rl = reference_loss(spec)
    ref = SUT("reference", lambda b, l, rt: rl(b, l), spec, tuple(sut.applies),
              multirow=sut.multirow, domain=sut.domain)
    dropped = {}
    for t in range(n):
        b, point = random_trial(t, ARMS["A3"], ref, seed)
        for oid in ref.applies:
            if oid in dropped:
                continue
            r = check(oid, ref, b, point)
            if r["status"] in ("fail", "error"):
                dropped[oid] = {"trial": t, "sigma": point.sigma, "status": r["status"],
                                "err": r.get("err"), "detail": r.get("detail")}
    kept = tuple(o for o in sut.applies if o not in dropped)
    return kept, {"n": n, "seed": seed, "claimed": list(sut.applies), "kept": list(kept), "dropped": dropped}
