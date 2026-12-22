"""Each repro script runs on the pinned framework code and prints its key line."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FW = Path(os.environ.get("FW_DIR", ROOT.parent / "fw"))

CASES = [
    ("repro.py", "slime", ["two segments [3,3]  GSPO ratio [1.0, 1.0, 1.0, 0.6703, 0.6703, 0.6703]",
                           "gspo  R15  on   status=pass", "gspo  R15  off  status=fail"]),
    ("repro/miles_gspo_opsm_siblings.py", "miles",
     ["two siblings [3,3]  GSPO ratio per token [1.0, 1.0, 1.0, 0.6703, 0.6703, 0.6703]",
      "OPSM keep (delta=0.3, A<0) [1, 1, 1, 0, 0, 0]"]),
    ("repro/skyrl_kl_loss_stepwise.py", "SkyRL",
     ["B step 1  [4.0]", "total KL weight: episode A 4.000, episode B 8.000"]),
    ("repro/slime_dp_schedule_drop.py", "slime",
     ["dropped rollouts: [8, 9]", "log records emitted while scheduling: 0"]),
]


@pytest.mark.parametrize("script,repo,expected", CASES, ids=[c[0] for c in CASES])
def test_repro(script, repo, expected):
    if not (FW / repo).exists():
        pytest.skip(f"{FW / repo} missing (run scripts/setup.sh)")
    p = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr[-3000:]
    for line in expected:
        assert line in p.stdout, f"missing: {line!r}\n{p.stdout}"
