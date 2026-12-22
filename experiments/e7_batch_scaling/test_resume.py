"""Restart safety of e7.run: resume_state rolls back to the last sums checkpoint and keeps the files aligned.

  .venv/bin/python experiments/e7_batch_scaling/test_resume.py
"""
import json, sys, tempfile
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e7 import resume_state, save_atomic
RB = 12
with tempfile.TemporaryDirectory() as d:
    d = Path(d); m, s, k = d / "groups.jsonl", d / "sums.pt", d / "sketch.f32"
    # fresh
    assert resume_state(m, s, k, RB) == ([], None)
    # checkpoint at 8, then 3 more groups written + half line + half sketch row
    save_atomic({"n": 8, "x": torch.ones(3)}, s)
    m.write_text("".join(json.dumps({"g": i}) + "\n" for i in range(11)) + '{"g": 11, "hal')
    k.write_bytes(b"\0" * (11 * RB + 5))
    done, S = resume_state(m, s, k, RB)
    assert len(done) == 8 and S["n"] == 8 and k.stat().st_size == 8 * RB and len(m.read_text().splitlines()) == 8
    # checkpoint exactly at the end, partial sketch row after it
    k.write_bytes(b"\0" * (8 * RB + 7))
    done, S = resume_state(m, s, k, RB)
    assert len(done) == 8 and k.stat().st_size == 8 * RB
    # completed run resumes to nothing new
    done, S = resume_state(m, s, k, RB)
    assert len(done) == 8
    # no stray temp file from save_atomic
    assert not (d / "sums.pt.tmp").exists()
print("resume_state tests PASS")
