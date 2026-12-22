"""E4: fixed-data gradient replay on GPT-2 (see PROTOCOL.md).

  .venv/bin/python experiments/e4_gpt2_replay/replay.py full 1e-5
  .venv/bin/python experiments/e4_gpt2_replay/replay.py compact 1e-6
  .venv/bin/python experiments/e4_gpt2_replay/replay.py numerics full
  .venv/bin/python experiments/e4_gpt2_replay/replay.py baseline full 1e-5   # amendment 1

Writes results/<dataset>_lr<lr>.json (metrics) and results/arrays/<dataset>_lr<lr>_k<k>.pt
(per-token arrays for the offline credit-space analyses).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import game  # noqa: E402

TEMP = game.TEMPERATURE
EPS_GSPO = (3e-4, 4e-4)
EPS_PPO = (0.2, 0.28)
N_MB = 4  # minibatches per rollout batch
MB_EPS = 4  # episodes per micro-batch (forward/backward granularity)
REPS = ["episode", "turn", "random", "fixed16", "token", "recon", "ppo_token"]
MODES = ["recompute", "rollout"]
# Deviation 3 (PROTOCOL.md, compute only): parameter-space gradients only for these old-modes;
# credit-space metrics are always computed for every mode. Default = both (the original design).
PARAM_MODES = [m for m in os.environ.get("E4_PARAM_MODES", "recompute,rollout").split(",") if m]
assert "recompute" in PARAM_MODES, "the trainer update uses the recompute-mode gradient"
CHUNK = int(os.environ.get("E4_CHUNK", "4"))
RES = HERE / "results"


# ----------------------------------------------------------------------------- data
def load_episodes(dataset):
    eps = [json.loads(l) for l in (HERE / "data" / f"{dataset}.jsonl").read_text().splitlines()]
    eps.sort(key=lambda e: (e["group"], e["idx"]))
    assert len(eps) == 256, len(eps)
    return eps


def pieces(ep, dataset):
    """Forward rows for one episode: list of (ids, positions, turn_of_each_position).
    full: one joined row; compact: one row per turn (its own conditioning history)."""
    T = ep["turns"]
    if dataset == "full":
        seq = list(T[0]["context"])
        pos, tid = [], []
        for i, t in enumerate(T):
            assert t["context"] == seq, "turn context must equal the running history"
            pos += list(range(len(seq), len(seq) + len(t["response"])))
            tid += [i] * len(t["response"])
            seq = seq + t["response"]
            if i + 1 < len(T):
                seq = list(T[i + 1]["context"])
        return [(seq, pos, tid)]
    out = []
    for i, t in enumerate(T):
        ids = t["context"] + t["response"]
        out.append((ids, list(range(len(t["context"]), len(ids))), [i] * len(t["response"])))
    return out


def advantages(eps):
    by = {}
    for e in eps:
        by.setdefault(e["group"], []).append(e["reward"])
    adv = []
    for e in eps:
        r = torch.tensor(by[e["group"]], dtype=torch.float64)
        adv.append(float((e["reward"] - r.mean()) / (r.std() + 1e-6)))
    return adv


def random_cuts(n_tok, n_turns, seed):
    """n_turns - 1 cut points at distinct uniform token gaps; returns a segment id per token."""
    k = min(n_turns - 1, n_tok - 1)
    g = torch.Generator().manual_seed(seed)
    cuts = sorted(torch.randperm(n_tok - 1, generator=g)[:k].add(1).tolist()) if k > 0 else []
    seg, s, j = [], 0, 0
    for p in range(n_tok):
        while j < len(cuts) and p >= cuts[j]:
            s += 1
            j += 1
        seg.append(s)
    return seg


class MB:
    """One minibatch's flat per-token metadata, in episode/turn/position order."""

    def __init__(self, eps, idx, adv, dataset):
        self.idx = idx
        self.eps = [eps[i] for i in idx]
        self.rows, ep_l, turn_l, pos_l, roll_l, self.mb_of_row = [], [], [], [], [], []
        for j, e in enumerate(self.eps):
            p = 0
            for ids, pos, tid in pieces(e, dataset):
                self.rows.append((ids, pos))
                self.mb_of_row.append(j // MB_EPS)
                ep_l += [j] * len(pos)
                turn_l += tid
                pos_l += list(range(p, p + len(pos)))
                p += len(pos)
            roll_l += [lp for t in e["turns"] for lp in t["logp_rollout"]]
        self.ep = torch.tensor(ep_l)
        self.turn = torch.tensor(turn_l)
        self.pos = torch.tensor(pos_l)
        self.logp_rollout = torch.tensor(roll_l, dtype=torch.float32)
        B = len(self.eps)
        self.B = B
        self.n_ep = torch.bincount(self.ep, minlength=B).float()
        self.n_turns = torch.tensor([len(e["turns"]) for e in self.eps])
        self.A = torch.tensor([adv[i] for i in idx], dtype=torch.float32)
        self.reward = torch.tensor([e["reward"] for e in self.eps])
        rnd = []
        for j, e in enumerate(self.eps):
            rnd += random_cuts(int(self.n_ep[j]), len(e["turns"]), 7919 * e["group"] + e["idx"])
        self.units = {
            "episode": self.ep,
            "turn": self.ep * 16 + self.turn,
            "random": self.ep * 1024 + torch.tensor(rnd),
            "fixed16": self.ep * 1024 + self.pos // 16,
            "token": torch.arange(len(ep_l)),
        }
        self.n_mb = math.ceil(B / MB_EPS)
        # token slices per micro-batch (rows are contiguous per episode, episodes contiguous per mb)
        self.tok_mb = self.ep // MB_EPS


# ----------------------------------------------------------------------------- model
PREFIX = []  # shared prompt prefix (set by set_prefix); see the deviation log, 2026-12-17


def set_prefix(eps):
    """Longest token prefix shared by every row of the dataset, minus its last token (so every
    predicting position lies in the suffix)."""
    rows = [t["context"] for e in eps for t in e["turns"]]
    n = min(len(r) for r in rows)
    for r in rows:
        k = 0
        while k < n and r[k] == rows[0][k]:
            k += 1
        n = k
    PREFIX[:] = rows[0][: n - 1]
    return len(PREFIX)


def forward_logp(model, rows, grad):
    """Right-padded batch of rows -> flat log pi(token) at each row's positions (temperature TEMP).
    The shared PREFIX is encoded once (batch 1, with grad) and its key/value cache is repeated
    over the rows; each row's suffix attends to it. Same function as forward_logp_full up to
    fp32 summation order (checked by check_prefix_equivalence)."""
    if not PREFIX:
        return forward_logp_full(model, rows, grad)
    P = len(PREFIX)
    for r, _ in rows:
        assert r[:P] == PREFIX
    S = max(len(ids) for ids, _ in rows) - P
    ids = torch.full((len(rows), S), 50256, dtype=torch.long)
    att = torch.zeros((len(rows), P + S), dtype=torch.long)
    att[:, :P] = 1
    for i, (r, _) in enumerate(rows):
        ids[i, : len(r) - P] = torch.tensor(r[P:])
        att[i, P: len(r)] = 1
    with torch.set_grad_enabled(grad):
        cache = model.transformer(input_ids=torch.tensor([PREFIX]), use_cache=True).past_key_values
        cache.batch_repeat_interleave(len(rows))
        h = model.transformer(input_ids=ids, attention_mask=att, past_key_values=cache, use_cache=False).last_hidden_state
        bi = torch.cat([torch.full((len(p),), i) for i, (_, p) in enumerate(rows)])
        pi = torch.cat([torch.tensor(p) for _, p in rows]) - P
        assert int(pi.min()) >= 1
        logits = model.lm_head(h[bi, pi - 1]).float() / TEMP
        lp = torch.log_softmax(logits, -1).gather(1, ids[bi, pi][:, None]).squeeze(1)
    return lp


def forward_logp_full(model, rows, grad):
    """Reference implementation (no prefix sharing), as committed in defcae4."""
    L = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), L), 50256, dtype=torch.long)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (r, _) in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        att[i, : len(r)] = 1
    with torch.set_grad_enabled(grad):
        h = model.transformer(input_ids=ids, attention_mask=att).last_hidden_state
        bi = torch.cat([torch.full((len(p),), i) for i, (_, p) in enumerate(rows)])
        pi = torch.cat([torch.tensor(p) for _, p in rows])
        logits = model.lm_head(h[bi, pi - 1]).float() / TEMP
        lp = torch.log_softmax(logits, -1).gather(1, ids[bi, pi][:, None]).squeeze(1)
    return lp


def check_prefix_equivalence(dataset, n_eps=4):
    """Log-probs and a parameter gradient, prefix-shared vs full rows, on the first n_eps
    episodes of minibatch 0 at theta_0. Writes results/prefix_equivalence_<dataset>.json."""
    torch.set_num_threads(4)
    eps = load_episodes(dataset)
    set_prefix(eps)
    adv = advantages(eps)
    perm = torch.randperm(256, generator=torch.Generator().manual_seed(0)).tolist()
    mb = MB(eps, perm[:n_eps], adv, dataset)
    _, model = game.load()
    params = flat_params(model)
    out = {"dataset": dataset, "episodes": n_eps, "prefix_len": len(PREFIX)}
    g = torch.Generator().manual_seed(1)
    res = {}
    for name, fn in (("shared", forward_logp), ("full", forward_logp_full)):
        lps = [fn(model, mb_rows(mb, m), True) for m in range(mb.n_mb)]
        lp = torch.cat(lps)
        v = torch.randn(lp.shape, generator=torch.Generator().manual_seed(1))
        grads = torch.autograd.grad((lp * v).sum(), params)
        res[name] = (lp.detach(), torch.cat([x.reshape(-1) for x in grads]))
    d = (res["shared"][0] - res["full"][0]).abs()
    ga, gb = res["shared"][1], res["full"][1]
    out.update(tokens=int(d.numel()), logp_max_abs_diff=float(d.max()), logp_mean_abs_diff=float(d.mean()),
               grad_rel_diff=rel(ga, gb), grad_cos=cos(ga, gb))
    (RES / f"prefix_equivalence_{dataset}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return out


def mb_rows(mb, m):
    return [r for r, k in zip(mb.rows, mb.mb_of_row) if k == m]


def all_logp(model, mb, grad=False):
    return torch.cat([forward_logp(model, mb_rows(mb, m), grad) for m in range(mb.n_mb)])


# ----------------------------------------------------------------------------- losses
def gspo_unit_loss(x, old, mb, unit, eps):
    """Sequence-form GSPO over `unit`, per-episode token mean, mean over episodes."""
    u = mb.units[unit]
    uid, inv = torch.unique(u, return_inverse=True)
    d = x - old
    S = torch.zeros(len(uid), dtype=x.dtype).index_add(0, inv, d)
    C = torch.zeros(len(uid), dtype=x.dtype).index_add(0, inv, torch.ones_like(d))
    s = torch.exp(S / C)[inv]
    return _surrogate(s, mb, eps)


def recon_loss(x, old, mb, eps):
    """The correction, as a separate code path: turn-row storage; each row contributes its
    detached (sum delta, count) to its episode (scatter-add = the DP all-reduce); each row's
    ratio is exp(x - sg[x] + sg[episode mean log-ratio]) (GSPO-token form)."""
    rows = mb.units["turn"]
    rid, rinv = torch.unique(rows, return_inverse=True)
    d = (x - old).detach()
    row_sum = torch.zeros(len(rid), dtype=x.dtype).index_add(0, rinv, d)
    row_n = torch.zeros(len(rid), dtype=x.dtype).index_add(0, rinv, torch.ones_like(d))
    row_ep = torch.zeros(len(rid), dtype=torch.long).index_copy(0, rinv, mb.ep)
    ep_sum = torch.zeros(mb.B, dtype=x.dtype).index_add(0, row_ep, row_sum)
    ep_n = torch.zeros(mb.B, dtype=x.dtype).index_add(0, row_ep, row_n)
    log_s = (ep_sum / ep_n)[mb.ep]
    s = torch.exp(x - x.detach() + log_s)
    return _surrogate(s, mb, eps)


def _surrogate(s, mb, eps):
    A = mb.A[mb.ep]
    l1 = -s * A
    l2 = -s.clamp(1 - eps[0], 1 + eps[1]) * A
    tok = torch.maximum(l1, l2)
    zeroed = (l2 > l1) & (A != 0)
    loss = (tok / mb.n_ep[mb.ep]).sum() / mb.B
    return loss, zeroed


def loss_for(rep, x, old, mb):
    if rep == "recon":
        return recon_loss(x, old, mb, EPS_GSPO)
    if rep == "ppo_token":
        return gspo_unit_loss(x, old, mb, "token", EPS_PPO)
    return gspo_unit_loss(x, old, mb, rep, EPS_GSPO)


def credit(rep, cur, old, mb):
    x = cur.detach().clone().requires_grad_(True)
    loss, zeroed = loss_for(rep, x, old, mb)
    (c,) = torch.autograd.grad(loss, x)
    return c.detach(), zeroed.detach(), float(loss)


# ----------------------------------------------------------------------------- gradients
def flat_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def param_grads(model, mb, credits, halves=False):
    """credits: dict name -> flat credit tensor. Returns dict name -> flat parameter gradient
    (and name+'@h1', name+'@h2' halves if requested). One forward per micro-batch, one
    backward per credit vector."""
    params = flat_params(model)
    n = sum(p.numel() for p in params)
    out = {}
    for k in credits:
        if halves:
            out[k + "@h1"] = torch.zeros(n)
            out[k + "@h2"] = torch.zeros(n)
        else:
            out[k] = torch.zeros(n)
    for m in range(mb.n_mb):
        lp = forward_logp(model, mb_rows(mb, m), grad=True)
        sel = mb.tok_mb == m
        for i, (k, c) in enumerate(credits.items()):
            gs = torch.autograd.grad(lp, params, grad_outputs=c[sel], retain_graph=i < len(credits) - 1)
            g = torch.cat([x.reshape(-1) for x in gs])
            if halves:
                out[k + ("@h1" if m < mb.n_mb // 2 else "@h2")] += g
            else:
                out[k] += g
    return out


def cos(a, b):
    """float64: float32 dot products over 1.2e8 entries are off by >1% (deviation log)."""
    a, b = a.double(), b.double()
    return float(a @ b / (a.norm() * b.norm() + 1e-300))


def rel(a, b):
    """||a - b|| / ||b|| in float64."""
    a, b = a.double(), b.double()
    return float((a - b).norm() / (b.norm() + 1e-300))


def nrm(a):
    return float(a.double().norm())


def icc_within(delta, groups):
    """One-way ANOVA ICC with unequal group sizes."""
    gid, inv = torch.unique(groups, return_inverse=True)
    k = len(gid)
    nj = torch.bincount(inv).double()
    d = delta.double()
    mj = torch.zeros(k, dtype=torch.float64).index_add(0, inv, d) / nj
    N = d.numel()
    grand = d.mean()
    ssb = (nj * (mj - grand) ** 2).sum()
    ssw = ((d - mj[inv]) ** 2).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (nj ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))



# ----------------------------------------------------------------------------- checkpoints
# Deviation 4 (PROTOCOL.md): a container reboot killed the runs; every run now checkpoints
# after each point's optimizer step and resumes from the last one. Computation is unchanged
# (eval mode, no dropout, no global RNG use); scratchpad test: resumed == uninterrupted JSON.
def _ckpt(kind, tag):
    return RES / "ckpt" / f"{kind}_{tag}.pt"


def save_ckpt(kind, tag, k, model, opt, state):
    p = _ckpt(kind, tag)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    torch.save({"k": k, "model": model.state_dict(), "opt": opt.state_dict(), "state": state,
                "param_modes": PARAM_MODES, "chunk": CHUNK, "n_mb": N_MB}, tmp)
    os.replace(tmp, p)


def load_ckpt(kind, tag, model, opt, olds):
    """Returns (next_k, state) or (0, None). Checks that the theta_0 log-probs recomputed now
    equal the ones the checkpointed run used (bitwise)."""
    p = _ckpt(kind, tag)
    if os.environ.get("E4_RESUME", "1") != "1" or not p.exists():
        return 0, None
    ck = torch.load(p, map_location="cpu", weights_only=False)
    assert ck["param_modes"] == PARAM_MODES and ck["n_mb"] == N_MB, "checkpoint from another configuration"
    for a, b in zip(ck["state"]["olds"], olds):
        assert torch.equal(a, b), "theta_0 log-probs differ from the checkpointed run's"
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    print(f"[{kind} {tag}] resumed after k={ck['k']}", flush=True)
    return ck["k"] + 1, ck["state"]


def done_ckpt(kind, tag):
    p = _ckpt(kind, tag)
    if p.exists():
        p.unlink()

# ----------------------------------------------------------------------------- main
def run(dataset, lr):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tag = f"{dataset}_lr{lr:g}"
    (RES / "arrays").mkdir(parents=True, exist_ok=True)
    eps = load_episodes(dataset)
    report_prefix = set_prefix(eps)
    adv = advantages(eps)
    perm = torch.randperm(256, generator=torch.Generator().manual_seed(0)).tolist()
    mbs = [MB(eps, perm[i * 64:(i + 1) * 64], adv, dataset) for i in range(N_MB)]
    _, model = game.load()
    for p in model.parameters():
        p.requires_grad_(True)
    t0 = time.time()
    with torch.no_grad():
        olds = [all_logp(model, mb, grad=False) for mb in mbs]  # recomputed at theta_0, fp32
    opt = torch.optim.Adam(flat_params(model), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    report = {"dataset": dataset, "lr": lr, "points": [], "meta": {
        "episodes": 256, "success_rate": sum(e["reward"] for e in eps) / 256,
        "zero_adv_episodes": sum(1 for a in adv if a == 0.0),
        "model_tokens": int(sum(len(mb.ep) for mb in mbs)), "shared_prefix_len": report_prefix,
        "micro_batch_episodes": MB_EPS}}
    deltas_turn = {m: [] for m in PARAM_MODES}
    report["meta"]["param_modes"] = PARAM_MODES
    k0, st = load_ckpt("run", tag, model, opt, olds)
    secs_before = 0.0
    if st is not None:
        report, deltas_turn, secs_before = st["report"], st["deltas_turn"], st["secs"]
        report.setdefault("resumed_at_k", []).append(k0)
    for k, mb in enumerate(mbs):
        if k < k0:
            continue
        with torch.no_grad():
            cur = all_logp(model, mb, grad=False)
        olds_k = {"recompute": olds[k], "rollout": mb.logp_rollout}
        cred, zer, point = {}, {}, {"k": k, "per": {}}
        for mode in MODES:
            for rep in REPS:
                c, z, lv = credit(rep, cur, olds_k[mode], mb)
                cred[(rep, mode)], zer[(rep, mode)] = c, z
            d = cur - olds_k[mode]
            point["per"][mode] = {"drift": {
                "tok_mean": float(d.mean()), "tok_std": float(d.std()),
                "tok_absmax": float(d.abs().max()),
                "icc_turn": icc_within(d, mb.units["turn"]),
                "std_unit_mean": {u: float(torch.zeros(int(mb.units[u].max()) + 1).index_add(0, mb.units[u], d)
                                           .div(torch.bincount(mb.units[u]).clamp(min=1).float())
                                           [torch.unique(mb.units[u])].std()) for u in ("turn", "episode", "fixed16")},
            }}
        # reference gradient (episode) in halves, both modes
        ref = param_grads(model, mb, {f"episode|{m}": cred[("episode", m)] for m in PARAM_MODES}, halves=True)
        g0 = {}
        for m in PARAM_MODES:
            h1, h2 = ref.pop(f"episode|{m}@h1"), ref.pop(f"episode|{m}@h2")
            g0[m] = h1 + h2
            point["per"][m]["noise_N"] = float((h1.double() - h2.double()).norm() / g0[m].double().norm())
            point["per"][m]["g0_norm"] = nrm(g0[m])
            del h1, h2
        for m in MODES:  # credit-space metrics for every mode (parameter-space ones added below)
            for r in REPS:
                if r == "episode":
                    continue
                c0, cR = cred[("episode", m)], cred[(r, m)]
                mism = zer[(r, m)] != zer[("episode", m)]
                dc2 = ((cR - c0) ** 2)
                point["per"][m][r] = {
                    "D_c": float(dc2.sum().sqrt() / (c0.norm() + 1e-30)),
                    "clip_mismatch": float(mism.float().mean()),
                    "mismatch_share": float(dc2[mism].sum() / (dc2.sum() + 1e-30)),
                    "zeroed": float(zer[(r, m)].float().mean()),
                }
        others = [(r, m) for m in PARAM_MODES for r in REPS if r != "episode"]
        for i in range(0, len(others), CHUNK):
            chunk = others[i:i + CHUNK]
            gs = param_grads(model, mb, {f"{r}|{m}": cred[(r, m)] for r, m in chunk})
            for (r, m) in chunk:
                g = gs.pop(f"{r}|{m}")
                point["per"][m][r].update({"D": rel(g, g0[m]), "C": cos(g, g0[m]), "g_norm": nrm(g)})
                if r == "turn" and k >= 1:
                    deltas_turn[m].append((g - g0[m]).clone())
                del g
            del gs
        for m in MODES:
            point["per"][m]["episode"] = {"zeroed": float(zer[("episode", m)].float().mean())}
        torch.save({"cur": cur, "old_recompute": olds[k], "old_rollout": mb.logp_rollout, "ep": mb.ep,
                    "turn": mb.turn, "pos": mb.pos, "A": mb.A, "reward": mb.reward, "n_turns": mb.n_turns,
                    "idx": torch.tensor(mb.idx), "units": mb.units,
                    "credits": {f"{r}|{m}": v for (r, m), v in cred.items()}},
                   RES / "arrays" / f"{tag}_k{k}.pt")
        report["points"].append(point)
        print(f"[{tag}] k={k} done at {time.time() - t0:.0f}s: " + ", ".join(
            f"{m}:D(turn)={point['per'][m]['turn']['D']:.4g},N={point['per'][m]['noise_N']:.3g}" for m in PARAM_MODES),
            flush=True)
        # the trainer's actual update: episode-unit GSPO, old = recompute
        if k < N_MB - 1:
            params = flat_params(model)
            g = g0["recompute"]
            off = 0
            for p in params:
                p.grad = g[off:off + p.numel()].view_as(p).clone()
                off += p.numel()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            point["update_grad_norm"] = float(gn)
            save_ckpt("run", tag, k, model, opt, {"report": report, "deltas_turn": deltas_turn, "olds": olds,
                                                    "secs": secs_before + time.time() - t0})
        del g0
    coh = {}
    for m in PARAM_MODES:
        ds = deltas_turn[m]
        coh[m] = [[cos(ds[i], ds[j]) for j in range(len(ds))] for i in range(len(ds))]
    report["bias_coherence_turn"] = coh
    report["secs"] = secs_before + time.time() - t0
    (RES / f"{tag}.json").write_text(json.dumps(report, indent=1))
    done_ckpt("run", tag)
    return report


def baseline(dataset, lr):
    """Amendment 1 (PROTOCOL.md): re-run the same optimizer trajectory as run() and record, per
    k and mode, (a) a jackknife-type noise reference from the 16 per-micro-batch gradients,
    (b) the halves noise N (must reproduce run()'s value: replication check), (c) the g0 norm
    (replication check), and (d) the coherence baseline cos(g0_k, g0_k') for the bias-coherence
    matrix. Only the episode reference gradient is computed, so this is ~1/4 of run()'s cost.
    N_mb = sqrt((M*sum_i |g_i|^2 - |g|^2)/(M-1)) / |g|: the standard error of g = sum_i g_i
    estimated from its M micro-batch parts (each M*g_i is an unbiased estimate of g if the
    micro-batches are exchangeable)."""
    torch.manual_seed(0)
    torch.set_num_threads(4)
    tag = f"{dataset}_lr{lr:g}"
    eps = load_episodes(dataset)
    set_prefix(eps)
    adv = advantages(eps)
    perm = torch.randperm(256, generator=torch.Generator().manual_seed(0)).tolist()
    mbs = [MB(eps, perm[i * 64:(i + 1) * 64], adv, dataset) for i in range(N_MB)]
    _, model = game.load()
    for p in model.parameters():
        p.requires_grad_(True)
    t0 = time.time()
    with torch.no_grad():
        olds = [all_logp(model, mb, grad=False) for mb in mbs]
    opt = torch.optim.Adam(flat_params(model), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    params = flat_params(model)
    n = sum(p.numel() for p in params)
    out = {"dataset": dataset, "lr": lr, "points": []}
    keep = {m: [] for m in PARAM_MODES}
    k0, st = load_ckpt("baseline", tag, model, opt, olds)
    secs_before = 0.0
    if st is not None:
        out, keep, secs_before = st["out"], st["keep"], st["secs"]
        out.setdefault("resumed_at_k", []).append(k0)
    for k, mb in enumerate(mbs):
        if k < k0:
            continue
        with torch.no_grad():
            cur = all_logp(model, mb, grad=False)
        olds_k = {"recompute": olds[k], "rollout": mb.logp_rollout}
        cred = {m: credit("episode", cur, olds_k[m], mb)[0] for m in PARAM_MODES}
        h = {(m, i): torch.zeros(n) for m in PARAM_MODES for i in (1, 2)}
        sq = {m: 0.0 for m in PARAM_MODES}
        nz = 0
        for j in range(mb.n_mb):
            lp = forward_logp(model, mb_rows(mb, j), grad=True)
            sel = mb.tok_mb == j
            for i, m in enumerate(PARAM_MODES):
                gs = torch.autograd.grad(lp, params, grad_outputs=cred[m][sel], retain_graph=i < len(PARAM_MODES) - 1)
                g = torch.cat([x.reshape(-1) for x in gs])
                h[(m, 1 if j < mb.n_mb // 2 else 2)] += g
                sq[m] += float(g.double().pow(2).sum())
        point = {"k": k, "per": {}, "A_nonzero_episodes": int((mb.A != 0).sum()), "episodes": int(mb.B)}
        g0 = {}
        for m in PARAM_MODES:
            g0[m] = h[(m, 1)] + h[(m, 2)]
            M = mb.n_mb
            gn2 = float(g0[m].double().pow(2).sum())
            point["per"][m] = {
                "g0_norm": nrm(g0[m]),
                "noise_N_halves": float((h[(m, 1)].double() - h[(m, 2)].double()).norm() / g0[m].double().norm()),
                "noise_N_mb": math.sqrt(max(M * sq[m] - gn2, 0.0) / (M - 1)) / math.sqrt(gn2),
                "micro_batches": M}
            if k >= 1:
                keep[m].append(g0[m].clone())
        del h
        out["points"].append(point)
        print(f"[baseline {tag}] k={k} at {time.time() - t0:.0f}s", flush=True)
        if k < N_MB - 1:
            g = g0["recompute"]
            off = 0
            for p in params:
                p.grad = g[off:off + p.numel()].view_as(p).clone()
                off += p.numel()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            save_ckpt("baseline", tag, k, model, opt, {"out": out, "keep": keep, "olds": olds,
                                                         "secs": secs_before + time.time() - t0})
        del g0
    out["g0_coherence_k_ge_1"] = {m: [[cos(a, b) for b in keep[m]] for a in keep[m]] for m in PARAM_MODES}
    out["param_modes"] = PARAM_MODES
    out["secs"] = secs_before + time.time() - t0
    (RES / f"baseline_{tag}.json").write_text(json.dumps(out, indent=1))
    done_ckpt("baseline", tag)
    return out


def numerics(dataset, n_bf16=8):
    """Storage numerics on minibatch 0 at theta_0: joined row vs one row per turn.
    fp32 on all 64 episodes; bf16 on the first n_bf16 (CPU bf16 is emulated and slow; deviation log)."""
    assert dataset == "full"
    torch.set_num_threads(4)
    eps = load_episodes(dataset)
    set_prefix(eps)
    adv = advantages(eps)
    perm = torch.randperm(256, generator=torch.Generator().manual_seed(0)).tolist()
    out = {}
    _, model = game.load()
    for name, idx, m in (("fp32", perm[:64], model), ("bf16", perm[:n_bf16], game.load()[1].to(torch.bfloat16)),
                         ("fp32_sub", perm[:n_bf16], model)):
        mb = MB(eps, idx, adv, dataset)
        with torch.no_grad():
            joined = all_logp(m, mb).float()
            turn_rows = []
            for e in mb.eps:
                for t in e["turns"]:
                    ids = t["context"] + t["response"]
                    turn_rows.append((ids, list(range(len(t["context"]), len(ids)))))
            per_turn = torch.cat([forward_logp(m, turn_rows[i:i + 8], False) for i in range(0, len(turn_rows), 8)]).float()
        d = (per_turn - joined).abs()
        out[name] = {"episodes": len(idx), "tokens": int(d.numel()), "joined_vs_turnrows_max_abs": float(d.max()),
                     "joined_vs_turnrows_mean_abs": float(d.mean()), "_joined": joined, "_roll": mb.logp_rollout}
    b, f = out["bf16"]["_joined"], out["fp32_sub"]["_joined"]
    out["bf16_vs_fp32_trainer_joined"] = {"episodes": n_bf16, "max_abs": float((b - f).abs().max()),
                                          "std": float((b - f).std()), "mean": float((b - f).mean())}
    r = out["fp32"]["_roll"] - out["fp32"]["_joined"]
    out["sampler_bf16_kvcache_vs_trainer_fp32"] = {"episodes": 64, "max_abs": float(r.abs().max()),
                                                   "std": float(r.std()), "mean": float(r.mean())}
    for k in ("fp32", "bf16", "fp32_sub"):
        out[k].pop("_joined"); out[k].pop("_roll")
    (RES / "numerics_full.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    if sys.argv[1] == "numerics":
        numerics(sys.argv[2])
    elif sys.argv[1] == "baseline":
        baseline(sys.argv[2], float(sys.argv[3]))
    elif sys.argv[1] == "check_prefix":
        check_prefix_equivalence(sys.argv[2])
    else:
        run(sys.argv[1], float(sys.argv[2]))
