import sys, json, os, torch, shutil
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
S = Path(sys.argv[1]); shutil.rmtree(S, ignore_errors=True); (S / "data").mkdir(parents=True)
qgame.MAX_TURN_TOKENS = 12
_, m = tiny()
with open(S / "data" / "full.jsonl", "w") as f:
    for g in range(4):
        for i in range(8):
            ep = qgame.rollout(m, TOK, 1 + g % 10, g, "full", torch.Generator().manual_seed(g * 100 + i))
            ep.reward = float((g + i) % 3 == 0)  # random-model rewards are all 0; force variety for the smoke test only
            f.write(json.dumps({"mode": "full", "group": g, "idx": i, "seed": 0, "secret": ep.secret, "reward": ep.reward,
                                "turns": [t.__dict__ for t in ep.turns]}) + "\n")
import replay_q as Q
Q.HERE = S; Q.RES = S / "results"; Q.R.RES = Q.RES; Q.RES.mkdir()
Q.equiv()
Q.traj(1e-2)
# simulate a reboot during measure: run k=0,1 then crash, then resume
orig = Q.R.credit
calls = {"n": 0}
Q.measure(1e-2)
r = json.loads((Q.RES / "measure_lr0.01.json").read_text())
for p in r["points"]:
    pp = p["param_recompute"]
    print(p["k"], "D_turn", pp["D_turn"], "N_mb", pp["noise_N_mb"], "rep", pp.get("replication_g_ep_norm_rel"),
          "succ", pp["u_succ"] and round(pp["u_succ"]["ratio"] or 0, 4), "short", pp["u_short"] and pp["u_short"]["ratio"],
          "recon D_c", p["per"]["recompute"]["recon"]["D_c"], "mism(turn)", p["per"]["recompute"]["turn"]["clip_mismatch"])
