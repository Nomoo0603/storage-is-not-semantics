"""Deviation 4 check: a run killed after a checkpoint and resumed equals an uninterrupted run.
Tiny random GPT-2 (numbers are not results). Usage:
  E4_PARAM_MODES=recompute E4_CHUNK=6 .venv/bin/python experiments/e4_gpt2_replay/test_resume.py <scratch_dir> run|baseline
"""
import sys, json, torch, os, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import game, replay
from transformers import GPT2Config, GPT2LMHeadModel
from pathlib import Path
def tiny():
    torch.manual_seed(1)
    m = GPT2LMHeadModel(GPT2Config(n_layer=1, n_head=2, n_embd=16, n_positions=2048)); m.eval(); return None, m
game.load = tiny
replay.N_MB = 3
torch.set_num_threads(1)
base = Path(sys.argv[1]); kind = sys.argv[2]
fn = (lambda: replay.run("full", 1e-3)) if kind == "run" else (lambda: replay.baseline("full", 1e-3))
name = "full_lr0.001.json" if kind == "run" else "baseline_full_lr0.001.json"
# uninterrupted
replay.RES = base / "A"; shutil.rmtree(replay.RES, ignore_errors=True); replay.RES.mkdir(parents=True)
os.environ["E4_RESUME"] = "0"; fn()
# interrupted after the k=1 checkpoint, then resumed
replay.RES = base / "B"; shutil.rmtree(replay.RES, ignore_errors=True); replay.RES.mkdir(parents=True)
os.environ["E4_RESUME"] = "1"
orig = replay.save_ckpt
def killing(kind_, tag, k, *a, **kw):
    orig(kind_, tag, k, *a, **kw)
    if k == 1: raise KeyboardInterrupt("simulated kill")
replay.save_ckpt = killing
try: fn()
except KeyboardInterrupt: print("killed after k=1; checkpoint exists:", (replay.RES / "ckpt").exists())
replay.save_ckpt = orig
fn()
a = json.loads((base / "A" / name).read_text()); b = json.loads((base / "B" / name).read_text())
for d in (a, b): d.pop("secs", None)
print("resumed_at_k:", b.pop("resumed_at_k", None))
print("JSON identical:", a == b)
if kind == "run":
    for k in range(3):
        x = torch.load(base / "A" / "arrays" / f"full_lr0.001_k{k}.pt", weights_only=False)
        y = torch.load(base / "B" / "arrays" / f"full_lr0.001_k{k}.pt", weights_only=False)
        print(k, "arrays identical:", all(torch.equal(x["credits"][c], y["credits"][c]) for c in x["credits"]) and torch.equal(x["cur"], y["cur"]))
print("ckpt left behind:", list((base / "B" / "ckpt").glob("*")))
