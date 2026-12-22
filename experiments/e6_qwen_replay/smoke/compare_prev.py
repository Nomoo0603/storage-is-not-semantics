"""Check the ~18:30 memory deviation against the code it replaces (commit 365bdee), on the tiny
random Qwen2 and the smoke data. The previous code's smoke run is given as <prev_run_dir>
(made with that commit's smoke.py, E6_SUB=2). Here the current code runs traj and measure with
its sub-batching forced to the same fixed pairs, so the only differences left are the ones the
deviation makes: Adam state saved to disk and reloaded between steps; separate ep and turn
sweeps; g_ep and delta kept on disk during sweeps 2 and 3.
Usage: compare_prev.py <prev_run_dir> <out_dir>"""
import sys, json, os, shutil, torch
from pathlib import Path
os.environ["E6_EPISODES"] = "32"; os.environ["E6_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qgame
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
TOK = qgame.Tok(AutoTokenizer.from_pretrained(qgame.MODEL_DIR))
def tiny(dtype=torch.float32):
    torch.manual_seed(1)
    cfg = Qwen2Config(vocab_size=151936, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=4096, tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg).to(dtype); m.eval(); return TOK, m
qgame.load = tiny
PREV, S = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(S, ignore_errors=True); (S / "results").mkdir(parents=True); shutil.copytree(PREV / "data", S / "data")
import replay_q as Q
Q.HERE = S; Q.RES = S / "results"; Q.R.RES = Q.RES
Q.sub_batches = lambda rows: [list(range(i, min(i + 2, len(rows)))) for i in range(0, len(rows), 2)]
Q.traj(1e-2)
Q.measure(1e-2)

def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k not in ("secs", "peak_rss_GB")}
    if isinstance(o, list): return [strip(v) for v in o]
    return o
ok = True
for f in ("traj_lr0.01.json", "measure_lr0.01.json"):
    a, b = strip(json.loads((PREV / "results" / f).read_text())), strip(json.loads((S / "results" / f).read_text()))
    same = a == b; ok &= same; print(f, "identical (ignoring secs, peak_rss_GB)" if same else "DIFFERENT")
    if not same and f.startswith("measure"):
        for pa, pb in zip(a["points"], b["points"]):
            for key in pa["param_recompute"]:
                if pa["param_recompute"][key] != pb["param_recompute"].get(key):
                    print("  k", pa["k"], key, pa["param_recompute"][key], pb["param_recompute"].get(key))
for k in (1, 2, 3):
    a = torch.load(PREV / "results" / "ckpt" / f"theta_lr0.01_k{k}.pt"); b = torch.load(S / "results" / "ckpt" / f"theta_lr0.01_k{k}.pt")
    same = all(torch.equal(a[n], b[n]) for n in a); ok &= same; print(f"theta k{k}", "bitwise equal" if same else "DIFFERENT")
for k in range(4):
    a = torch.load(PREV / "results" / "arrays" / f"lr0.01_k{k}.pt"); b = torch.load(S / "results" / "arrays" / f"lr0.01_k{k}.pt")
    same = all(torch.equal(a["credits"][n], b["credits"][n]) for n in a["credits"]) and torch.equal(a["cur"], b["cur"])
    ok &= same; print(f"arrays k{k}", "bitwise equal" if same else "DIFFERENT")
left = sorted(p.name for p in (S / "results").rglob("*") if p.is_file() and ("tmp" in p.name or "opt_k" in p.name or "state" in p.name))
print("leftover scratch files:", left); ok &= not left
print("COMPARE WITH PREVIOUS CODE", "PASS" if ok else "FAIL")
