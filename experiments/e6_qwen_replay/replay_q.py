"""E6: storage-unit replay on Qwen2.5-0.5B-Instruct (see PROTOCOL.md).

  .venv/bin/python experiments/e6_qwen_replay/replay_q.py equiv            # gate G1
  .venv/bin/python experiments/e6_qwen_replay/replay_q.py traj 1e-6        # pass 1: Adam trajectory
  .venv/bin/python experiments/e6_qwen_replay/replay_q.py measure 1e-6     # pass 2: measurements

Reuses E4's replay machinery (micro-batch layout, unit definitions, GSPO credits, recon):
experiments/e4_gpt2_replay/replay.py, with the forward pass replaced by a Qwen one.
Two passes, so that Adam state and the measured gradient vectors are never in memory together:
- pass 1 runs the trainer's updates (episode-unit GSPO, old = theta_0 recompute, Adam, clip 1.0)
  and saves theta_1..theta_3;
- pass 2 measures at each theta_k. Every k is checkpointed, so a reboot loses at most one k.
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
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "experiments" / "e4_gpt2_replay"))
import qgame  # noqa: E402
import replay as R  # noqa: E402

R.game = qgame
R.TEMP = qgame.TEMPERATURE
RES = HERE / "results"
R.RES = RES
N_EPS = int(os.environ.get("E6_EPISODES", "128"))
R.N_MB = 4
MBS = N_EPS // R.N_MB
CRED_REPS = ["episode", "turn", "random", "fixed16", "token", "recon", "ppo_token"]
MODES = ["recompute", "rollout"]
THREADS = int(os.environ.get("E6_THREADS", "4"))
PAD = 151643  # <|endoftext|>; padded positions are never read


def forward_logp_q(model, rows, grad):
    """Qwen version of E4's forward_logp: the shared PREFIX is encoded once and its KV cache is
    repeated over the rows; logits only at the response positions."""
    P = len(R.PREFIX)
    for r, _ in rows:
        assert r[:P] == R.PREFIX
    S = max(len(ids) for ids, _ in rows) - P
    ids = torch.full((len(rows), S), PAD, dtype=torch.long)
    att = torch.zeros((len(rows), P + S), dtype=torch.long)
    att[:, :P] = 1
    for i, (r, _) in enumerate(rows):
        ids[i, : len(r) - P] = torch.tensor(r[P:])
        att[i, P: len(r)] = 1
    with torch.set_grad_enabled(grad):
        cache = model.model(input_ids=torch.tensor([R.PREFIX]), use_cache=True).past_key_values
        cache.batch_repeat_interleave(len(rows))
        h = model.model(input_ids=ids, attention_mask=att, past_key_values=cache, use_cache=False).last_hidden_state
        bi = torch.cat([torch.full((len(p),), i) for i, (_, p) in enumerate(rows)])
        pi = torch.cat([torch.tensor(p) for _, p in rows]) - P
        assert int(pi.min()) >= 1
        logits = model.lm_head(h[bi, pi - 1]).float() / R.TEMP
        lp = torch.log_softmax(logits, -1).gather(1, ids[bi, pi][:, None]).squeeze(1)
    return lp


def forward_logp_q_full(model, rows, grad):
    """Reference: no prefix sharing, right padding, one forward per batch of rows."""
    L = max(len(ids) for ids, _ in rows)
    ids = torch.full((len(rows), L), PAD, dtype=torch.long)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for i, (r, _) in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        att[i, : len(r)] = 1
    with torch.set_grad_enabled(grad):
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
        bi = torch.cat([torch.full((len(p),), i) for i, (_, p) in enumerate(rows)])
        pi = torch.cat([torch.tensor(p) for _, p in rows])
        logits = model.lm_head(h[bi, pi - 1]).float() / R.TEMP
        lp = torch.log_softmax(logits, -1).gather(1, ids[bi, pi][:, None]).squeeze(1)
    return lp


R.forward_logp = forward_logp_q


def atomic_save(obj, path):
    """torch.save via a temporary file, so a stopped run never leaves a half-written file."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_text(path, text):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)



def peak_rss_gb():
    """This process's peak resident set (VmHWM), GB."""
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return round(int(line.split()[1]) / 1e6, 2)


def load_episodes():
    eps = [json.loads(l) for l in (HERE / "data" / "full.jsonl").read_text().splitlines()]
    eps.sort(key=lambda e: (e["group"], e["idx"]))
    assert len(eps) == N_EPS, len(eps)
    return eps


def setup():
    torch.manual_seed(0)
    torch.set_num_threads(THREADS)
    eps = load_episodes()
    R.set_prefix(eps)
    adv = R.advantages(eps)
    perm = torch.randperm(N_EPS, generator=torch.Generator().manual_seed(0)).tolist()
    mbs = [R.MB(eps, perm[i * MBS:(i + 1) * MBS], adv, "full") for i in range(R.N_MB)]
    _, model = qgame.load(torch.float32)
    for p in model.parameters():
        p.requires_grad_(True)
    return eps, mbs, model


def flat(gs):
    return torch.cat([x.reshape(-1) for x in gs])


# float64 metrics in chunks: a 0.5B-parameter vector in float64 is 4 GB.
CH = 1 << 24


def dot64(a, b):
    return float(sum(torch.dot(a[i:i + CH].double(), b[i:i + CH].double()) for i in range(0, a.numel(), CH)))


def norm64(a):
    return math.sqrt(dot64(a, a))


def dist64(a, b):
    return math.sqrt(float(sum((a[i:i + CH].double() - b[i:i + CH].double()).pow(2).sum() for i in range(0, a.numel(), CH))))


def cos64(a, b):
    na, nb = norm64(a), norm64(b)
    return dot64(a, b) / (na * nb) if na > 0 and nb > 0 else None


# Episodes per forward inside a micro-batch (memory only; deviation 2026-12-17 ~18:30): consecutive
# episodes of a micro-batch share one forward while (episodes x longest response suffix) <= TOK.
# An episode longer than TOK runs alone. Replaces the fixed 2-episode sub-batches of ~18:20.
TOK = int(os.environ.get("E6_TOK", "300"))


def sub_batches(rows):
    """Consecutive groups of row indices with len(group) * max suffix length <= TOK (>= 1 row)."""
    P = len(R.PREFIX)
    groups, cur, mx = [], [], 0
    for i, (ids, _) in enumerate(rows):
        L = len(ids) - P
        if cur and max(mx, L) * (len(cur) + 1) > TOK:
            groups.append(cur)
            cur, mx = [], 0
        cur.append(i)
        mx = max(mx, L)
    if cur:
        groups.append(cur)
    return groups


class _Acc:
    """Post-accumulate-grad hooks: each parameter's gradient is added into a flat float32 target as
    soon as backward produces it, and then freed. No full-size gradient copy is materialised."""

    def __init__(self, params):
        self.target = None
        self.handles = []
        off = 0
        for p in params:
            self.handles.append(p.register_post_accumulate_grad_hook(self._hook(off)))
            off += p.numel()

    def _hook(self, off):
        def h(p):
            self.target[off:off + p.numel()].add_(p.grad.reshape(-1))
            p.grad = None
        return h

    def remove(self):
        for h in self.handles:
            h.remove()
        self.target = None


def grads_over_mbs(model, mb, credits, per_mb_sq=None):
    """Sum over micro-batches of the parameter gradient of sum_t c_t * logp_t, for each named
    credit vector, accumulated in place into flat float32 vectors.
    per_mb_sq: names whose per-micro-batch squared norms are also returned (float64); those
    names use one extra flat buffer for the current micro-batch.
    Memory (deviations 2026-12-17 ~18:20 and ~18:30): gradients are accumulated by hooks, and each
    4-episode micro-batch is run as forwards of the groups given by sub_batches(). The micro-batch gradient is the same sum;
    only the fp32 summation order differs from grads_over_mbs_ref."""
    params = R.flat_params(model)
    assert all(p.grad is None for p in params), "stale .grad would be accumulated into"
    n = sum(p.numel() for p in params)
    out = {k: torch.zeros(n) for k in credits}
    sq = {k: 0.0 for k in (per_mb_sq or [])}
    buf = {k: torch.zeros(n) for k in sq}
    names = list(credits)
    acc = _Acc(params)
    try:
        for m in range(mb.n_mb):
            rows = R.mb_rows(mb, m)
            sel = mb.tok_mb == m
            cm = {k: credits[k][sel] for k in names}
            counts = [len(pos) for _, pos in rows]
            start = 0
            for grp in sub_batches(rows):
                assert start == sum(counts[:grp[0]])
                nt = sum(counts[i] for i in grp)
                lp = forward_logp_q(model, [rows[i] for i in grp], grad=True)
                assert lp.numel() == nt
                for j, k in enumerate(names):
                    acc.target = buf[k] if k in buf else out[k]
                    torch.autograd.backward(lp, grad_tensors=cm[k][start:start + nt].to(lp.dtype),
                                            retain_graph=j < len(names) - 1)
                start += nt
                del lp
            assert start == int(sel.sum())
            for k in buf:
                sq[k] += sum(float(torch.sum(c.double() ** 2)) for c in buf[k].split(CH))
                out[k].add_(buf[k])
                buf[k].zero_()
    finally:
        acc.remove()
    return out, sq


def grads_over_mbs_ref(model, mb, credits, per_mb_sq=None):
    """Reference implementation (used until 2026-12-17 18:10; kept to validate the current one).
    Sum over micro-batches of the parameter gradient of sum_t c_t * logp_t, for each named
    credit vector, accumulated in place into flat float32 vectors (no flattened copies).
    per_mb_sq: names whose per-micro-batch squared norms are also returned (float64)."""
    params = R.flat_params(model)
    n = sum(p.numel() for p in params)
    out = {k: torch.zeros(n) for k in credits}
    sq = {k: 0.0 for k in (per_mb_sq or [])}
    names = list(credits)
    for m in range(mb.n_mb):
        lp = forward_logp_q(model, R.mb_rows(mb, m), grad=True)
        sel = mb.tok_mb == m
        for i, k in enumerate(names):
            gs = torch.autograd.grad(lp, params, grad_outputs=credits[k][sel].to(lp.dtype),
                                     retain_graph=i < len(names) - 1)
            off = 0
            for x in gs:
                out[k][off:off + x.numel()].add_(x.reshape(-1))
                if k in sq:
                    sq[k] += float(torch.sum(x.double() ** 2)) if x.numel() < CH else \
                        sum(float(torch.sum(c.double() ** 2)) for c in x.reshape(-1).split(CH))
                off += x.numel()
            del gs
        del lp
    return out, sq


def _ck(name):
    return RES / "ckpt" / name


def equiv(n_eps=2):
    """Gate G1: prefix-shared vs full forward on the first n_eps episodes of minibatch 0."""
    eps, mbs, model = setup()
    mb = R.MB(eps, mbs[0].idx[:n_eps], R.advantages(eps), "full")
    params = R.flat_params(model)
    res = {}
    for name, fn in (("shared", forward_logp_q), ("full", forward_logp_q_full)):
        lp = torch.cat([fn(model, R.mb_rows(mb, m), True) for m in range(mb.n_mb)])
        v = torch.randn(lp.shape, generator=torch.Generator().manual_seed(1))
        res[name] = (lp.detach(), flat(torch.autograd.grad((lp * v).sum(), params)))
    d = (res["shared"][0] - res["full"][0]).abs()
    out = {"episodes": n_eps, "tokens": int(d.numel()), "prefix_len": len(R.PREFIX),
           "logp_max_abs_diff": float(d.max()),
           "grad_rel_diff": dist64(res["shared"][1], res["full"][1]) / norm64(res["full"][1]),
           "grad_cos": cos64(res["shared"][1], res["full"][1])}
    out["pass"] = bool(out["logp_max_abs_diff"] <= 1e-4 and out["grad_rel_diff"] <= 1e-4)
    RES.mkdir(exist_ok=True)
    atomic_text(RES / "equiv.json", json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def traj(lr):
    """Pass 1: theta_0 log-probs for every minibatch, then the trainer's 3 updates.
    Memory (deviation 2026-12-17 ~18:30): Adam's two moment vectors (4 GB) are not in memory while
    a gradient is computed. After step k they are saved to traj_<tag>_opt_k<k>.pt and freed; step
    k+1 loads them after its gradient is complete. torch.save/torch.load round-trip exactly, so
    the update is the same as with the state kept in memory (checked by smoke/resume_test.py)."""
    eps, mbs, model = setup()
    tag = f"lr{lr:g}"
    (RES / "ckpt").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p_olds = _ck("olds.pt")
    if p_olds.exists():
        olds = torch.load(p_olds)
    else:
        with torch.no_grad():
            olds = [R.all_logp(model, mb) for mb in mbs]
        atomic_save(olds, p_olds)
    params = R.flat_params(model)
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999), eps=1e-8)
    log = {"lr": lr, "steps": []}
    k0 = 0
    p_state = _ck(f"traj_{tag}_state.pt")
    p_opt = lambda k: _ck(f"traj_{tag}_opt_k{k}.pt")  # Adam state after step k
    if p_state.exists():
        st = torch.load(p_state, weights_only=False)
        log, k0 = st["log"], st["k"] + 1
        sd = torch.load(_ck(f"theta_{tag}_k{k0}.pt"))
        model.load_state_dict(sd)
        del sd
        print(f"[traj {tag}] resumed after k={st['k']}", flush=True)
    for k in range(k0, R.N_MB - 1):
        mb = mbs[k]
        with torch.no_grad():
            cur = R.all_logp(model, mb)
        c, z, lv = R.credit("episode", cur, olds[k], mb)
        assert not opt.state, "Adam state must not be in memory during the gradient"
        g, _ = grads_over_mbs(model, mb, {"ep": c})
        g = g["ep"]
        g_norm = norm64(g)
        off = 0
        for p in params:
            p.grad = g[off:off + p.numel()].view_as(p)  # a view: no 2 GB copy
            off += p.numel()
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        if k > 0:
            ost = torch.load(p_opt(k - 1), weights_only=False)
            assert ost["k"] == k - 1
            opt.load_state_dict(ost["opt"])
            del ost
        opt.step()
        opt.zero_grad(set_to_none=True)
        del g
        atomic_save({"opt": opt.state_dict(), "k": k}, p_opt(k))
        opt.state.clear()
        log["steps"].append({"k": k, "g_ep_norm": g_norm, "clip_grad_norm_pre": gn, "loss": lv,
                             "episode_zeroed": float(z.float().mean()), "secs": time.time() - t0,
                             "peak_rss_GB": peak_rss_gb()})
        print(f"[traj {tag}] step k={k} at {time.time() - t0:.0f}s peak RSS {peak_rss_gb():.2f} GB", flush=True)
        atomic_save({k_: v.detach().clone() for k_, v in model.state_dict().items()}, _ck(f"theta_{tag}_k{k + 1}.pt"))
        atomic_save({"log": log, "k": k}, p_state)
        if k > 0:
            p_opt(k - 1).unlink()
    atomic_text(RES / f"traj_{tag}.json", json.dumps(log, indent=1))
    p_state.unlink(missing_ok=True)  # state and Adam files are only needed to resume pass 1
    for f in (RES / "ckpt").glob(f"traj_{tag}_opt_k*.pt"):
        f.unlink()


def behaviour_credits(mb):
    """Score-function directions (credits per token, flat in mb order):
    succ:  (r - mean r) / B             -> first-order gradient of the success rate;
    short: -(n - mean n | success) / B  on successful episodes, 0 otherwise -> fewer turns among
           successes. Both are unbiased REINFORCE estimates on this minibatch."""
    B = mb.B
    r = mb.reward.double()
    n = mb.n_turns.double()
    succ = (r - r.mean()) / B
    s = r > 0
    short = torch.zeros(B, dtype=torch.float64)
    if int(s.sum()) > 1:
        short[s] = -(n[s] - n[s].mean()) / B
    return {"u_succ": succ[mb.ep].float(), "u_short": short[mb.ep].float()}


def measure(lr):
    """Pass 2: at theta_k (k = 0..3) on minibatch k: credit-space metrics for every
    representation and old-mode; parameter-space g_ep, g_turn and the two behaviour directions."""
    eps, mbs, model = setup()
    tag = f"lr{lr:g}"
    olds = torch.load(_ck("olds.pt"))
    traj_log = json.loads((RES / f"traj_{tag}.json").read_text())
    p_rep = RES / f"measure_{tag}.partial.json"
    report = json.loads(p_rep.read_text()) if p_rep.exists() else {"lr": lr, "points": [], "meta": {
        "episodes": N_EPS, "minibatch": MBS, "micro_batch_episodes": R.MB_EPS,
        "success_rate": sum(e["reward"] for e in eps) / N_EPS, "shared_prefix_len": len(R.PREFIX),
        "model_tokens": int(sum(len(mb.ep) for mb in mbs))}}
    done = {p["k"] for p in report["points"]}
    t0 = time.time()
    for k in range(R.N_MB):
        if k in done:
            continue
        if k > 0:
            sd = torch.load(_ck(f"theta_{tag}_k{k}.pt"))
            model.load_state_dict(sd)
            del sd
        mb = mbs[k]
        with torch.no_grad():
            cur = R.all_logp(model, mb)
        olds_k = {"recompute": olds[k], "rollout": mb.logp_rollout}
        cred, zer, point = {}, {}, {"k": k, "per": {}}
        for mode in MODES:
            for rep in CRED_REPS:
                c, z, _ = R.credit(rep, cur, olds_k[mode], mb)
                cred[(rep, mode)], zer[(rep, mode)] = c, z
            d = cur - olds_k[mode]
            A_tok = mb.A[mb.ep]
            nz = A_tok != 0
            per = {"drift": {"tok_mean": float(d.mean()), "tok_std": float(d.std()), "tok_absmax": float(d.abs().max()),
                             "icc_turn": R.icc_within(d, mb.units["turn"]) if float(d.abs().max()) > 0 else None},
                   "episode": {"zeroed": float(zer[("episode", mode)].float().mean()),
                               "zeroed_A_nonzero": float(zer[("episode", mode)][nz].float().mean())}}
            c0 = cred[("episode", mode)]
            for r in CRED_REPS[1:]:
                cR = cred[(r, mode)]
                mism = zer[(r, mode)] != zer[("episode", mode)]
                dc2 = (cR - c0) ** 2
                per[r] = {"D_c": float(dc2.sum().sqrt() / (c0.norm() + 1e-30)),
                          "clip_mismatch": float(mism.float().mean()),
                          "clip_mismatch_A_nonzero": float(mism[nz].float().mean()),
                          "mismatch_share": float(dc2[mism].sum() / (dc2.sum() + 1e-30)),
                          "zeroed": float(zer[(r, mode)].float().mean())}
            point["per"][mode] = per
        # Memory (deviation 2026-12-17 ~18:30): at most two 2 GB vectors are in memory during a
        # backward sweep. Sweep 1a: g_ep with its per-micro-batch norms; it goes to disk. Sweep 1b:
        # g_turn, which becomes delta = g_turn - g_ep in place; delta goes to disk too. Sweeps 2
        # and 3: one behaviour direction u each; delta and g_ep are read back one at a time for
        # the dot products. Same quantities as before; one extra forward per micro-batch.
        p_gep, p_delta = _ck(f"measure_{tag}_g_ep.tmp.pt"), _ck(f"measure_{tag}_delta.tmp.pt")
        g, sq = grads_over_mbs(model, mb, {"ep": cred[("episode", "recompute")]}, per_mb_sq=["ep"])
        g_ep = g.pop("ep")
        M = mb.n_mb
        gn = norm64(g_ep)
        n_mb = math.sqrt(max(M * sq["ep"] - gn ** 2, 0.0) / (M - 1)) / gn if gn > 0 and M > 1 else None
        torch.save(g_ep, p_gep)
        del g_ep
        g_turn = grads_over_mbs(model, mb, {"turn": cred[("turn", "recompute")]})[0]["turn"]
        g_ep = torch.load(p_gep)
        pp = {"D_turn": dist64(g_turn, g_ep) / gn if gn > 0 else None, "C_turn": cos64(g_turn, g_ep),
              "g_ep_norm": gn, "g_turn_norm": norm64(g_turn), "noise_N_mb": n_mb, "micro_batches": M}
        delta = g_turn.sub_(g_ep)
        del g_turn, g_ep
        dn = norm64(delta)
        torch.save(delta, p_delta)
        del delta
        for name, cu in behaviour_credits(mb).items():
            if float(cu.abs().max()) == 0:
                pp[name] = None
                continue
            u = grads_over_mbs(model, mb, {name: cu})[0][name]
            delta = torch.load(p_delta)
            du, cd = dot64(delta, u), (cos64(delta, u) if dn > 0 else None)
            del delta
            g_ep = torch.load(p_gep)
            eu, ce = dot64(g_ep, u), cos64(g_ep, u)
            del g_ep
            pp[name] = {"norm": norm64(u), "cos_delta": cd, "cos_g_ep": ce, "delta_dot_u": du,
                        "g_ep_dot_u": eu, "ratio": du / eu if eu != 0 else None}
            del u
        pp["peak_rss_GB"] = peak_rss_gb()
        if k >= 1:
            st = traj_log["steps"][k - 1]
            assert st["k"] == k - 1
        if k < R.N_MB - 1:
            pp["replication_g_ep_norm_rel"] = abs(gn - traj_log["steps"][k]["g_ep_norm"]) / traj_log["steps"][k]["g_ep_norm"]
        point["param_recompute"] = pp
        point["A_nonzero_episodes"] = int((mb.A != 0).sum())
        point["successes"] = int((mb.reward > 0).sum())
        point["secs"] = time.time() - t0
        (RES / "arrays").mkdir(exist_ok=True)
        atomic_save({"cur": cur, "old_recompute": olds[k], "old_rollout": mb.logp_rollout, "ep": mb.ep,
                    "turn": mb.turn, "pos": mb.pos, "A": mb.A, "reward": mb.reward, "n_turns": mb.n_turns,
                    "idx": torch.tensor(mb.idx), "units": mb.units,
                    "credits": {f"{r}|{m}": v for (r, m), v in cred.items()}}, RES / "arrays" / f"{tag}_k{k}.pt")
        report["points"].append(point)
        atomic_text(p_rep, json.dumps(report, indent=1))
        print(f"[measure {tag}] k={k} done at {time.time() - t0:.0f}s peak RSS {peak_rss_gb():.2f} GB", flush=True)
        p_gep.unlink()
        p_delta.unlink()
    atomic_text(RES / f"measure_{tag}.json", json.dumps(report, indent=1))
    p_rep.unlink()


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    cmd = sys.argv[1]
    if cmd == "equiv":
        equiv()
    elif cmd == "traj":
        traj(float(sys.argv[2]))
    elif cmd == "measure":
        measure(float(sys.argv[2]))
