"""Interrupt-and-resume test for replay_q traj and measure (tiny random Qwen2, smoke data)."""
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
REF, S = Path(sys.argv[1]), Path(sys.argv[2])
shutil.rmtree(S, ignore_errors=True); (S / "results").mkdir(parents=True); shutil.copytree(REF / "data", S / "data")
import replay_q as Q
Q.HERE = S; Q.RES = S / "results"; Q.R.RES = Q.RES

class Crash(Exception): pass
def crash_on(name, n):
    orig = getattr(Q, name); c = {"n": 0}
    def f(*a, **k):
        c["n"] += 1
        if c["n"] == n: raise Crash(name)
        return orig(*a, **k)
    setattr(Q, name, f); return orig

orig = crash_on("grads_over_mbs", 2)          # traj dies during k=1, after k=0 was checkpointed
try: Q.traj(1e-2)
except Crash: print("traj interrupted at k=1")
Q.grads_over_mbs = orig
Q.traj(1e-2)                                  # resumes
orig = crash_on("behaviour_credits", 3)       # measure dies during k=2, after k=0,1 were saved
try: Q.measure(1e-2)
except Crash: print("measure interrupted at k=2")
Q.behaviour_credits = orig
Q.measure(1e-2)

def strip(o):
    if isinstance(o, dict): return {k: strip(v) for k, v in o.items() if k not in ("secs", "resumed_at_k", "t", "peak_rss_GB")}
    if isinstance(o, list): return [strip(v) for v in o]
    return o
ok = True
for f in ("traj_lr0.01.json", "measure_lr0.01.json"):
    a, b = strip(json.loads((REF / "results" / f).read_text())), strip(json.loads((S / "results" / f).read_text()))
    same = a == b; ok &= same; print(f, "identical" if same else "DIFFERENT")
for k in (1, 2, 3):
    a = torch.load(REF / "results" / "ckpt" / f"theta_lr0.01_k{k}.pt"); b = torch.load(S / "results" / "ckpt" / f"theta_lr0.01_k{k}.pt")
    same = all(torch.equal(a[n], b[n]) for n in a); ok &= same; print(f"theta k{k}", "bitwise equal" if same else "DIFFERENT")
for k in range(4):
    a = torch.load(REF / "results" / "arrays" / f"lr0.01_k{k}.pt"); b = torch.load(S / "results" / "arrays" / f"lr0.01_k{k}.pt")
    same = all(torch.equal(a["credits"][n], b["credits"][n]) for n in a["credits"]) and torch.equal(a["cur"], b["cur"])
    ok &= same; print(f"arrays k{k}", "bitwise equal" if same else "DIFFERENT")
left = [p.name for p in (S / "results").rglob("*") if p.is_file() and (".tmp" in p.name or "opt_k" in p.name or "_state" in p.name)] + [p.name for p in (S / "results").glob("*.partial.json")]
print("leftover tmp/partial files:", left); ok &= not left
print("RESUME TEST", "PASS" if ok else "FAIL")
