"""Validate grads_over_mbs (hooks + token-budget sub-batches) against grads_over_mbs_ref
(autograd.grad, one forward per whole micro-batch). Usage:
  validate_accum.py tiny <smoke_run_dir>   # tiny random Qwen2 on the smoke data, credits ep and turn
  validate_accum.py real <minibatch>       # real Qwen2.5-0.5B-Instruct: the micro-batch of <minibatch>
                                           # that holds its longest episode, plus the next one
The real check uses one credit vector (episode-unit GSPO, with per-micro-batch squared norms, as
in measure's sweep 1a) and keeps one implementation's result on disk while the other runs, so
that it fits in memory. Prints relative differences, the sub-batch groups and peak RSS (VmHWM)
after each implementation; the peak after the new one is sweep 1a's memory on these episodes."""
import os, sys, json
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
mode = sys.argv[1]
if mode == "tiny":
    os.environ["E6_EPISODES"] = "32"
os.environ.setdefault("E6_THREADS", "4")
import qgame
if mode == "tiny":
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    TOK = qgame.Tok(AutoTokenizer.from_pretrained(qgame.MODEL_DIR))
    def tiny(dtype=torch.float32):
        torch.manual_seed(1)
        cfg = Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                          num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096, tie_word_embeddings=True)
        m = Qwen2ForCausalLM(cfg).to(dtype); m.eval(); return TOK, m
    qgame.load = tiny
import replay_q as Q
if mode == "tiny":
    Q.HERE = Path(sys.argv[2])
    def _le():
        eps = [json.loads(l) for l in (Q.HERE / "data" / "full.jsonl").read_text().splitlines()]
        eps.sort(key=lambda e: (e["group"], e["idx"])); return eps
    Q.load_episodes = _le
eps, mbs, model = Q.setup()
P = len(Q.R.PREFIX)
if mode == "tiny":
    mb = mbs[0]
else:
    src = mbs[int(sys.argv[2])]
    L = [len(r[0]) - P for r in src.rows]
    m0 = src.mb_of_row[max(range(len(L)), key=lambda i: L[i])]
    m0 = min(m0, src.n_mb - 2)
    sel = [i for i, m in enumerate(src.mb_of_row) if m in (m0, m0 + 1)]
    mb = Q.R.MB(eps, [src.idx[i] for i in sel], Q.R.advantages(eps), "full")
with torch.no_grad():
    cur = Q.R.all_logp(model, mb)
old = cur + 1e-3 * torch.randn(cur.shape, generator=torch.Generator().manual_seed(2))
cred = {"ep": Q.R.credit("episode", cur, old, mb)[0]}
if mode == "tiny":
    cred["turn"] = Q.R.credit("turn", cur, old, mb)[0]
groups = [[[len(Q.R.mb_rows(mb, m)[i][0]) - P for i in g] for g in Q.sub_batches(Q.R.mb_rows(mb, m))] for m in range(mb.n_mb)]
a, sa = Q.grads_over_mbs(model, mb, cred, ["ep"]); h1 = Q.peak_rss_gb()
tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"validate_accum_{os.getpid()}.pt"
torch.save(a, tmp); del a
b, sb = Q.grads_over_mbs_ref(model, mb, cred, ["ep"]); h2 = Q.peak_rss_gb()
out = {"mode": mode, "episodes": len(mb.idx), "micro_batches": mb.n_mb, "TOK": Q.TOK, "threads": Q.THREADS,
       "suffix_lens_by_sub_batch": groups, "sq_rel": abs(sa["ep"] - sb["ep"]) / sb["ep"],
       "peak_rss_after_new_GB": h1, "peak_rss_after_ref_GB": h2}
for k in cred:
    a = torch.load(tmp)[k]
    out[f"rel_{k}"] = Q.dist64(a, b[k]) / Q.norm64(b[k]); out[f"cos_{k}"] = Q.cos64(a, b[k])
    del a
tmp.unlink()
print(json.dumps(out, indent=1))
